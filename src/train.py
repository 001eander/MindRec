"""Unified training entrypoint with offline full-news cache eval, early stopping, and guardrails."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.config import ExperimentConfig, load_experiment_config
from src.data.dataset import (
    FittedNewsPreprocessor,
    ImpressionDataset,
    NewsFeatureStore,
    UniqueNewsCollator,
)
from src.data.kg_features import build_relation_matrix
from src.data.loaders import (
    ImpressionRecord,
    load_behaviors,
    load_news,
    load_news_embeddings,
    load_vec_embeddings,
)
from src.data.splits import build_development_splits, history_bucket, nested_impression_subsets
from src.eval.metrics import aggregate_impression_metrics, impression_metrics
from src.eval.stats import compute_stratified_metrics
from src.models.ranker import NewsRanker, compute_ranking_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_precision(precision: str) -> tuple[torch.device, torch.dtype, str]:
    """Resolve torch device and autocast dtype (`bf16` on L20/A100, `fp16` on V100S, `fp32` on CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        return device, torch.float32, "fp32"
    if precision == "auto":
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16, "bf16"
        return device, torch.float16, "fp16"
    if precision == "bf16":
        return device, torch.bfloat16, "bf16"
    if precision == "fp16":
        return device, torch.float16, "fp16"
    if precision == "fp32":
        return device, torch.float32, "fp32"
    raise ValueError(f"Unsupported precision: {precision!r}")


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def build_store_and_relations(
    data_dir: Path | str,
    *,
    source: str,
    use_entity: bool,
    use_relation: bool,
    relation_top_m: int,
    train_news_ids: set[str] | None = None,
    fitted_preprocessor: FittedNewsPreprocessor | None = None,
    allow_final_holdout: bool = False,
    text_format: str = "plain",
    embeddings_dir: Path | str | None = None,
) -> tuple[NewsFeatureStore, torch.Tensor | None, pd.DataFrame]:
    """Load news metadata, embeddings, optional KG `.vec` files, and build NewsFeatureStore."""
    data_path = Path(data_dir)
    allow_dev = source == "dev" and allow_final_holdout
    news_df = load_news(data_path, source=source, allow_final_holdout=allow_dev)
    news_to_row, news_embs = load_news_embeddings(data_path, embeddings_dir=embeddings_dir)

    entity_vecs = None
    if use_entity or use_relation:
        entity_vecs = load_vec_embeddings(
            data_path / "MINDsmall" / source / "entity_embedding.vec",
            allow_final_holdout=allow_dev,
        )

    relation_matrix: torch.Tensor | None = None
    if use_relation:
        rel_dict = load_vec_embeddings(
            data_path / "MINDsmall" / source / "relation_embedding.vec",
            allow_final_holdout=allow_dev,
        )
        _, rel_mat_np = build_relation_matrix(rel_dict)
        relation_matrix = torch.from_numpy(rel_mat_np)

    store = NewsFeatureStore.from_news_df(
        news_df=news_df,
        train_news_ids=train_news_ids,
        news_to_row=news_to_row,
        news_embeddings=news_embs,
        entity_vecs=entity_vecs,
        relation_top_m=relation_top_m,
        fitted_preprocessor=fitted_preprocessor,
        text_format=text_format,
    )
    return store, relation_matrix, news_df


def save_predictions_gz(path: Path, pred_rows: Sequence[dict[str, Any]]) -> None:
    """Write candidate-level predictions as gzip-compressed CSV."""
    df = pd.DataFrame(pred_rows)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)


@torch.no_grad()
def fit_linear_feature_scaler(
    model: NewsRanker,
    train_ds: ImpressionDataset,
    store: NewsFeatureStore,
    *,
    device: torch.device,
    batch_size: int = 128,
) -> None:
    """Fit per-column mean/std strictly on training candidate rows for `linear_interaction`."""
    if model.config.scorer_type != "linear_interaction":
        return
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=UniqueNewsCollator(store),
    )
    total_count = 0
    sum_vec: torch.Tensor | None = None
    sq_sum_vec: torch.Tensor | None = None

    for batch in loader:
        news_feats = store.gather_tensors(batch["unique_news_idx"], device)
        feats = model.build_linear_features(
            text_embs=news_feats["text_embs"],
            cat_ids=news_feats["cat_ids"],
            title_log_len_std=news_feats["title_log_len_std"],
            history_local_idx=batch["history_local_idx"].to(device, non_blocking=True),
            history_mask=batch["history_mask"].to(device, non_blocking=True),
            cand_local_idx=batch["cand_local_idx"].to(device, non_blocking=True),
        )
        cand_mask = batch["cand_mask"].to(device, non_blocking=True)
        valid_feats = feats[cand_mask].double()  # (N_valid, F)
        if valid_feats.numel() == 0:
            continue
        batch_sum = valid_feats.sum(dim=0)
        batch_sq = (valid_feats * valid_feats).sum(dim=0)
        if sum_vec is None or sq_sum_vec is None:
            sum_vec = batch_sum
            sq_sum_vec = batch_sq
        else:
            sum_vec = sum_vec + batch_sum
            sq_sum_vec = sq_sum_vec + batch_sq
        total_count += int(valid_feats.shape[0])

    if total_count > 0 and sum_vec is not None and sq_sum_vec is not None:
        mean = sum_vec / float(total_count)
        var = (sq_sum_vec / float(total_count) - mean * mean).clamp(min=0.0)
        std = torch.sqrt(var)
        model.set_linear_scaler(mean.float(), std.float())


@torch.no_grad()
def build_offline_text_cache(
    model: NewsRanker,
    store: NewsFeatureStore,
    news_indices: Sequence[int],
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    micro_batch_size: int = 128,
) -> torch.Tensor | None:
    """Encode all unique news once offline for fast full-split evaluation."""
    if not model.text_encoder.uses_raw_text:
        return None
    model.eval()
    n_total = len(store.news_ids)
    out_dim = model.text_encoder.output_dim
    cache = torch.zeros((n_total, out_dim), dtype=torch.float32, device="cpu")
    texts = [store.texts[i] for i in news_indices]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        embs = model.text_encoder.encode_texts(
            texts, device=device, micro_batch_size=micro_batch_size
        )
    idx_tensor = torch.tensor(news_indices, dtype=torch.long)
    cache[idx_tensor] = embs.detach().cpu().float()
    return cache


def _backward_grad_cache_batch(
    model: NewsRanker,
    batch: dict[str, Any],
    store: NewsFeatureStore,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    loss_type: str,
    grad_accum_steps: int,
    chunk_size: int,
    scaler: torch.amp.GradScaler,
) -> float:
    """Exact length-sorted GradCache step (with split-layer replay when Top-K LoRA is active)."""
    unique_idx: torch.Tensor = batch["unique_news_idx"]
    unique_texts = [store.texts[int(i)] for i in unique_idx.tolist()]
    n_unique = len(unique_texts)
    eff_chunk = max(1, int(chunk_size))
    use_split = model.text_encoder.supports_split_grad_cache

    order = (
        sorted(range(n_unique), key=lambda i: len(unique_texts[i]))
        if n_unique > eff_chunk
        else list(range(n_unique))
    )
    sorted_texts = [unique_texts[i] for i in order]
    inv_order = [0] * n_unique
    for pos, orig_idx in enumerate(order):
        inv_order[orig_idx] = pos

    # Stage 1: No-grad forward encoding of all length-sorted unique news chunks
    chunk_states: list[
        tuple[int, int, torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]
    ] = []
    cached_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n_unique, eff_chunk):
            end = min(start + eff_chunk, n_unique)
            if use_split:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    embs, split_state = model.text_encoder.encode_texts_chunk_capture_split(
                        sorted_texts[start:end], device=device
                    )
                chunk_states.append(
                    (start, end, split_state["cpu_rng"], split_state["cuda_rng"], split_state)
                )
            else:
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                chunk_states.append((start, end, cpu_rng, cuda_rng, None))
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    embs = model.text_encoder.encode_texts_chunk(
                        sorted_texts[start:end], device=device
                    )
            cached_chunks.append(embs)

    if cached_chunks:
        sorted_embs = torch.cat(cached_chunks, dim=0)
        inv_idx = torch.tensor(inv_order, dtype=torch.long, device=device)
        cached_embs = sorted_embs.index_select(0, inv_idx)
    else:
        cached_embs = torch.empty(
            (0, model.text_encoder.output_dim), dtype=torch.float32, device=device
        )

    # Stage 2: Interaction/head forward & backward on detached leaf embeddings
    emb_leaf = cached_embs.detach().requires_grad_(True)
    cand_mask = batch["cand_mask"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        news_feats = store.gather_tensors(unique_idx, device, override_text_embs=emb_leaf)
        scores = model.forward_from_unique_features(
            **news_feats,
            history_local_idx=batch["history_local_idx"].to(device, non_blocking=True),
            history_mask=batch["history_mask"].to(device, non_blocking=True),
            cand_local_idx=batch["cand_local_idx"].to(device, non_blocking=True),
            exact_qid_feats=batch["exact_qid_feats"].to(device, non_blocking=True),
        )
        loss = compute_ranking_loss(scores, labels, cand_mask, loss_type=loss_type)
        scaled_loss = loss / float(grad_accum_steps)

    if scaler.is_enabled():
        scaler.scale(scaled_loss).backward()
    else:
        scaled_loss.backward()

    loss_val = float(loss.detach().item())
    emb_grad = emb_leaf.grad

    # Stage 3: Chunked backbone backward (replays ONLY top-K layers when split-cache is active)
    if emb_grad is not None and model.text_encoder.lora_rank > 0 and n_unique > 0:
        order_idx = torch.tensor(order, dtype=torch.long, device=device)
        sorted_grad = emb_grad.index_select(0, order_idx)
        saved_cpu_rng = torch.get_rng_state()
        saved_cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        try:
            for c_start, c_end, c_cpu_rng, c_cuda_rng, c_split_state in chunk_states:
                if c_cpu_rng is not None:
                    torch.set_rng_state(c_cpu_rng)
                if c_cuda_rng is not None:
                    torch.cuda.set_rng_state(c_cuda_rng, device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if c_split_state is not None:
                        chunk_embs = model.text_encoder.encode_from_split_state(c_split_state)
                    else:
                        chunk_embs = model.text_encoder.encode_texts_chunk(
                            sorted_texts[c_start:c_end], device=device
                        )
                chunk_embs.backward(sorted_grad[c_start:c_end])
        finally:
            torch.set_rng_state(saved_cpu_rng)
            if saved_cuda_rng is not None:
                torch.cuda.set_rng_state(saved_cuda_rng, device)

    return loss_val


def _forward_batch(
    model: NewsRanker,
    batch: dict[str, Any],
    store: NewsFeatureStore,
    *,
    device: torch.device,
    encode_micro_batch_size: int = 128,
    text_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    unique_idx: torch.Tensor = batch["unique_news_idx"]
    if text_cache is not None:
        news_feats = store.gather_tensors(
            unique_idx, device, override_text_embs=text_cache[unique_idx]
        )
    elif model.text_encoder.uses_raw_text:
        unique_texts = [store.texts[int(i)] for i in unique_idx.tolist()]
        text_embs = model.text_encoder.encode_texts(
            unique_texts, device=device, micro_batch_size=encode_micro_batch_size
        )
        news_feats = store.gather_tensors(unique_idx, device, override_text_embs=text_embs)
    else:
        news_feats = store.gather_tensors(unique_idx, device)

    return model.forward_from_unique_features(
        **news_feats,
        history_local_idx=batch["history_local_idx"].to(device, non_blocking=True),
        history_mask=batch["history_mask"].to(device, non_blocking=True),
        cand_local_idx=batch["cand_local_idx"].to(device, non_blocking=True),
        exact_qid_feats=batch["exact_qid_feats"].to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate_dataset(
    model: NewsRanker,
    dataset: ImpressionDataset,
    store: NewsFeatureStore,
    *,
    seen_train_readers: set[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    eval_batch_size: int = 64,
    encode_micro_batch_size: int = 128,
    collect_predictions: bool = False,
    tie_seed: int = 20261208,
) -> tuple[
    dict[str, float], dict[str, dict[str, float | int]], list[dict[str, Any]], list[dict[str, Any]]
]:
    """Evaluate a dataset using offline full-news cache and return overall, stratified, per-impression, and optional predictions."""
    model.eval()
    text_cache = build_offline_text_cache(
        model,
        store,
        dataset.unique_news_indices(),
        device=device,
        amp_dtype=amp_dtype,
        micro_batch_size=encode_micro_batch_size,
    )

    loader = DataLoader(
        dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=UniqueNewsCollator(store),
    )
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    per_imp_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for batch in loader:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            scores = _forward_batch(
                model,
                batch,
                store,
                device=device,
                encode_micro_batch_size=encode_micro_batch_size,
                text_cache=text_cache,
            )

        scores_np = scores.detach().float().cpu().numpy()
        labels_np = batch["labels"].numpy()
        mask_np = batch["cand_mask"].numpy()

        for b in range(scores_np.shape[0]):
            valid_len = int(mask_np[b].sum())
            s_vec = scores_np[b, :valid_len]
            y_vec = labels_np[b, :valid_len].astype(int)
            cids = batch["candidate_ids_list"][b]
            imp_key = batch["impression_keys"][b]
            imp_id = batch["impression_ids"][b]
            uid = batch["user_ids"][b]
            raw_hist_len = int(batch["raw_history_lengths"][b])
            seen_flag = 1 if uid in seen_train_readers else 0
            bucket = history_bucket(raw_hist_len)

            m = impression_metrics(y_vec, s_vec, cids, imp_key, seed=tie_seed)
            src_name = imp_key.split(":", 1)[0]
            per_imp_rows.append(
                {
                    "source": src_name,
                    "impression_id": imp_id,
                    "user_id": uid,
                    "seen_user_train": seen_flag,
                    "history_bucket": bucket,
                    "raw_history_length": raw_hist_len,
                    "auc": m["auc"],
                    "mrr": m["mrr"],
                    "ndcg5": m["ndcg5"],
                    "ndcg10": m["ndcg10"],
                }
            )
            if collect_predictions:
                for cid, lbl, sc in zip(cids, y_vec.tolist(), s_vec.tolist(), strict=True):
                    pred_rows.append(
                        {
                            "source": src_name,
                            "impression_id": imp_id,
                            "user_id": uid,
                            "news_id": cid,
                            "label": int(lbl),
                            "score": float(sc),
                            "seen_user_train": seen_flag,
                            "history_bucket": bucket,
                        }
                    )

    overall = aggregate_impression_metrics(per_imp_rows)
    stratified = compute_stratified_metrics(per_imp_rows)
    return overall, stratified, per_imp_rows, pred_rows


def _collect_train_news_ids(records: Sequence[ImpressionRecord]) -> set[str]:
    news_ids: set[str] = set()
    for rec in records:
        news_ids.update(rec.history)
        news_ids.update(rec.candidate_ids)
    return news_ids


def run_training(
    cfg: ExperimentConfig,
    *,
    max_val_impressions: int | None = None,
) -> dict[str, Any]:
    """Train a NewsRanker strictly on `train` (or Problem 3 subset) and select best checkpoint on `val`."""
    t_start = time.perf_counter()
    seed_everything(cfg.train_seed)
    device, amp_dtype, precision_label = resolve_device_and_precision(cfg.precision)

    run_dir = Path(cfg.output_root) / cfg.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load ONLY `train` and `val` from `development` (NEVER touch `test` or `dev/E1/E2`)
    splits = build_development_splits(cfg.data_dir)
    all_train_ids = splits["train"]["impression_id"].tolist()
    if cfg.train_fraction < 1.0:
        retained_train_ids = nested_impression_subsets(
            all_train_ids, fractions=(cfg.train_fraction,), seed=cfg.subset_seed
        )[float(cfg.train_fraction)]
    else:
        retained_train_ids = set(all_train_ids)

    val_ids = set(splits["val"]["impression_id"].tolist())

    train_records = load_behaviors(cfg.data_dir, impression_ids=retained_train_ids, source="train")
    val_records = load_behaviors(cfg.data_dir, impression_ids=val_ids, source="train")
    # Preserve deterministic order identical to evaluate.py
    train_records.sort(key=lambda r: (r.impression_id,))
    val_records.sort(key=lambda r: (r.impression_id,))
    if max_val_impressions is not None:
        val_records = val_records[:max_val_impressions]

    seen_train_readers = {r.user_id for r in train_records}
    train_news_ids = _collect_train_news_ids(train_records)

    store, relation_matrix, _ = build_store_and_relations(
        cfg.data_dir,
        source="train",
        use_entity=cfg.model.use_entity,
        use_relation=cfg.model.use_relation,
        relation_top_m=cfg.model.relation_top_m,
        train_news_ids=train_news_ids,
        text_format=cfg.text_format,
        embeddings_dir=cfg.precomputed_embeddings_dir,
    )

    cfg.model.num_categories = store.num_categories
    cfg.model.num_subcategories = store.num_subcategories
    if cfg.model.backbone == "frozen_precomputed":
        cfg.model.precomputed_dim = int(store.precomputed_embs.shape[1])

    train_ds = ImpressionDataset(
        train_records,
        store,
        history_mode=cfg.history_mode,
        max_history_len=cfg.train_max_history_len,
        train_max_negatives=cfg.train_max_negatives,
        hard_negative_ratio=cfg.hard_negative_ratio,
        seed=cfg.train_seed,
    )
    val_ds = ImpressionDataset(
        val_records,
        store,
        history_mode=cfg.history_mode,
        max_history_len=None,  # Evaluation never truncates `full` history
        train_max_negatives=None,
        seed=cfg.train_seed,
    )

    model = NewsRanker(cfg.model, relation_matrix=relation_matrix).to(device)
    if cfg.init_head_from is not None:
        init_ckpt = torch.load(cfg.init_head_from, map_location="cpu", weights_only=False)
        if init_ckpt.get("preprocessor") != store.preprocessor.to_dict():
            raise ValueError(
                f"Preprocessor mismatch when warm-starting head from {cfg.init_head_from}"
            )
        head_state = {
            k: v
            for k, v in init_ckpt["model_state_dict"].items()
            if not k.startswith("text_encoder.")
        }
        incompat = model.load_state_dict(head_state, strict=False)
        if incompat.unexpected_keys:
            raise ValueError(
                f"Unexpected keys when loading head from {cfg.init_head_from}: "
                f"{incompat.unexpected_keys}"
            )
        print(
            f"[LP-FT] Warm-started {len(head_state)} head tensors from {cfg.init_head_from}",
            flush=True,
        )
    if cfg.model.scorer_type == "linear_interaction":
        fit_linear_feature_scaler(model, train_ds, store, device=device)

    trainable_params = model.trainable_param_count()

    param_groups = model.parameter_groups(
        lr_backbone=cfg.lr_backbone,
        lr_head=cfg.lr_head,
        weight_decay=cfg.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (cfg.batch_size * cfg.grad_accum_steps)))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )

    # Save resolved config + metadata upfront
    resolved_payload = cfg.to_dict()
    resolved_payload["runtime"] = {
        "git_commit": _git_commit_hash(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "resolved_precision": precision_label,
        "trainable_params": trainable_params,
        "train_impressions": len(train_ds),
        "val_impressions": len(val_ds),
        "seen_train_readers": len(seen_train_readers),
    }
    (run_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump(resolved_payload, sort_keys=False), encoding="utf-8"
    )

    best_ndcg10 = -1.0
    best_epoch = 0
    best_overall: dict[str, float] = {}
    best_stratified: dict[str, dict[str, float | int]] = {}
    best_imp_rows: list[dict[str, Any]] = []
    best_pred_rows: list[dict[str, Any]] = []
    history_log: list[dict[str, Any]] = []
    epochs_no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        generator = torch.Generator()
        generator.manual_seed(cfg.train_seed + epoch)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            collate_fn=UniqueNewsCollator(store),
            generator=generator,
        )

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            if cfg.use_grad_cache and model.text_encoder.uses_raw_text:
                batch_loss = _backward_grad_cache_batch(
                    model,
                    batch,
                    store,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                    loss_type=cfg.loss_type,
                    grad_accum_steps=cfg.grad_accum_steps,
                    chunk_size=cfg.grad_cache_chunk_size,
                    scaler=scaler,
                )
            else:
                cand_mask = batch["cand_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    scores = _forward_batch(
                        model,
                        batch,
                        store,
                        device=device,
                        encode_micro_batch_size=cfg.encode_micro_batch_size,
                    )
                    loss = compute_ranking_loss(scores, labels, cand_mask, loss_type=cfg.loss_type)
                    scaled_loss = loss / float(cfg.grad_accum_steps)

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                batch_loss = float(loss.detach().item())

            running_loss += batch_loss
            n_batches += 1

            if step_idx % cfg.grad_accum_steps == 0 or step_idx == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(1, n_batches)
        val_overall, val_strat, val_imp_rows, val_pred_rows = evaluate_dataset(
            model,
            val_ds,
            store,
            seen_train_readers=seen_train_readers,
            device=device,
            amp_dtype=amp_dtype,
            eval_batch_size=cfg.eval_batch_size,
            encode_micro_batch_size=cfg.encode_micro_batch_size,
            collect_predictions=cfg.save_val_predictions,
        )
        ep_sec = time.perf_counter() - ep_start
        ep_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val_overall["auc"],
            "val_mrr": val_overall["mrr"],
            "val_ndcg5": val_overall["ndcg5"],
            "val_ndcg10": val_overall["ndcg10"],
            "seconds": round(ep_sec, 2),
        }
        history_log.append(ep_record)
        print(
            f"[epoch {epoch:02d}/{cfg.epochs}] loss={train_loss:.4f} "
            f"val_auc={val_overall['auc']:.4f} val_mrr={val_overall['mrr']:.4f} "
            f"val_ndcg5={val_overall['ndcg5']:.4f} val_ndcg10={val_overall['ndcg10']:.4f} "
            f"({ep_sec:.1f}s)",
            flush=True,
        )

        if val_overall["ndcg10"] > best_ndcg10:
            best_ndcg10 = val_overall["ndcg10"]
            best_epoch = epoch
            best_overall = val_overall
            best_stratified = val_strat
            best_imp_rows = val_imp_rows
            best_pred_rows = val_pred_rows
            epochs_no_improve = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.to_dict(),
                    "preprocessor": store.preprocessor.to_dict(),
                    "train_reader_ids": sorted(seen_train_readers),
                    "best_epoch": best_epoch,
                    "best_val_ndcg10": best_ndcg10,
                },
                run_dir / "best.pt",
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                print(f"Early stopping at epoch {epoch} (patience={cfg.patience})", flush=True)
                break

    pd.DataFrame(best_imp_rows).to_csv(run_dir / "impression_metrics.csv", index=False)
    if cfg.save_val_predictions and best_pred_rows:
        save_predictions_gz(run_dir / "predictions.csv.gz", best_pred_rows)

    summary = {
        "exp_name": cfg.exp_name,
        "best_epoch": best_epoch,
        "trainable_params": trainable_params,
        "resolved_precision": precision_label,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "val_overall": best_overall,
        "val_stratified": best_stratified,
        "epochs": history_log,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a modular MindRec ranking model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted config overrides, e.g. --override model.lora_rank=8 --override weight_decay=0.05",
    )
    args = parser.parse_args()
    cfg = load_experiment_config(args.config, overrides=args.override)
    run_training(cfg)


if __name__ == "__main__":
    main()
