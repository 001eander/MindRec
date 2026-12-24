"""Unified evaluation entrypoint with explicit data-isolation guardrails and paired bootstrap."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.config import ExperimentConfig
from src.data.dataset import FittedNewsPreprocessor, ImpressionDataset, NewsFeatureStore
from src.data.kg_features import build_relation_matrix
from src.data.loaders import (
    assert_split_allowed,
    load_behaviors,
    load_news,
    load_news_embeddings,
    load_sample_split,
    load_vec_embeddings,
)
from src.data.splits import build_development_splits
from src.eval.metrics import METRIC_NAMES
from src.eval.stats import paired_bootstrap
from src.models.ranker import NewsRanker
from src.train import evaluate_dataset, resolve_device_and_precision


def _load_split_records(
    data_dir: Path | str,
    split: str,
    *,
    allow_test: bool = False,
    allow_final_holdout: bool = False,
) -> tuple[str, list[Any]]:
    """Load ImpressionRecords for `val`, `test`, `E1`, or `E2` under strict isolation guardrails."""
    assert_split_allowed(
        split, allow_test=allow_test, allow_final_holdout=allow_final_holdout
    )
    if split in {"train", "val", "test"}:
        splits = build_development_splits(data_dir)
        ids = set(splits[split]["impression_id"].tolist())
        records = load_behaviors(data_dir, impression_ids=ids, source="train")
        records.sort(key=lambda r: r.impression_id)
        return "train", records

    # Final holdouts E1 / E2 from MINDsmall/dev/ (Phase 4 only)
    sample_split = load_sample_split(data_dir)
    ids = set(
        sample_split.loc[
            (sample_split["source"] == "dev") & (sample_split["split"] == split),
            "impression_id",
        ].tolist()
    )
    records = load_behaviors(
        data_dir,
        impression_ids=ids,
        source="dev",
        allow_final_holdout=allow_final_holdout,
    )
    records.sort(key=lambda r: r.impression_id)
    return "dev", records


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    *,
    split: str = "val",
    data_dir: Path | str | None = None,
    allow_test: bool = False,
    allow_final_holdout: bool = False,
    compare_baseline_csv: Path | str | None = None,
    save_outputs: bool = True,
    save_predictions: bool = False,
    max_impressions: int | None = None,
) -> dict[str, Any]:
    """Reload a saved checkpoint and evaluate on `val`, `test`, `E1`, or `E2`."""
    assert_split_allowed(
        split, allow_test=allow_test, allow_final_holdout=allow_final_holdout
    )
    ckpt_file = Path(checkpoint_path)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    effective_data_dir = Path(data_dir) if data_dir is not None else Path(cfg.data_dir)
    preprocessor = FittedNewsPreprocessor.from_dict(ckpt["preprocessor"])
    seen_train_users = set(ckpt["train_user_ids"])

    source, records = _load_split_records(
        effective_data_dir,
        split,
        allow_test=allow_test,
        allow_final_holdout=allow_final_holdout,
    )
    if max_impressions is not None:
        records = records[:max_impressions]

    news_df = load_news(
        effective_data_dir,
        source=source,
        allow_final_holdout=(source == "dev" and allow_final_holdout),
    )
    news_to_row, news_embs = load_news_embeddings(effective_data_dir)

    entity_vecs = None
    if cfg.model.use_entity or cfg.model.use_relation:
        entity_vecs = load_vec_embeddings(
            effective_data_dir / "MINDsmall" / source / "entity_embedding.vec",
            allow_final_holdout=(source == "dev" and allow_final_holdout),
        )

    relation_matrix: torch.Tensor | None = None
    if cfg.model.use_relation:
        rel_dict = load_vec_embeddings(
            effective_data_dir / "MINDsmall" / source / "relation_embedding.vec",
            allow_final_holdout=(source == "dev" and allow_final_holdout),
        )
        _, rel_mat_np = build_relation_matrix(rel_dict)
        relation_matrix = torch.from_numpy(rel_mat_np)

    store = NewsFeatureStore.from_news_df(
        news_df=news_df,
        train_news_ids=None,
        news_to_row=news_to_row,
        news_embeddings=news_embs,
        entity_vecs=entity_vecs,
        relation_top_m=cfg.model.relation_top_m,
        fitted_preprocessor=preprocessor,
    )

    dataset = ImpressionDataset(
        records,
        store,
        history_mode=cfg.history_mode,
        max_history_len=None,
        train_max_negatives=None,
    )

    device, amp_dtype, precision_label = resolve_device_and_precision(cfg.precision)
    model = NewsRanker(cfg.model, relation_matrix=relation_matrix).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    overall, stratified, imp_rows, pred_rows = evaluate_dataset(
        model,
        dataset,
        store,
        seen_train_users=seen_train_users,
        device=device,
        amp_dtype=amp_dtype,
        eval_batch_size=cfg.eval_batch_size,
        encode_micro_batch_size=cfg.encode_micro_batch_size,
        collect_predictions=save_predictions,
    )

    paired_vs_baseline: dict[str, Any] = {}
    if compare_baseline_csv is not None:
        base_df = pd.read_csv(compare_baseline_csv, encoding="utf-8-sig")
        if "model" in base_df.columns:
            base_df = base_df.loc[base_df["model"] == "ridge_interaction"].copy()
        cur_df = pd.DataFrame(imp_rows)
        base_df["impression_id"] = base_df["impression_id"].astype(str)
        cur_df["impression_id"] = cur_df["impression_id"].astype(str)
        merged = cur_df.merge(
            base_df, on="impression_id", suffixes=("_cur", "_base"), how="inner"
        )
        for name in METRIC_NAMES:
            paired_vs_baseline[f"{name}_user_clustered"] = paired_bootstrap(
                merged[f"{name}_cur"].to_numpy(),
                merged[f"{name}_base"].to_numpy(),
                users=merged["user_id_cur"].to_numpy(),
            )
            paired_vs_baseline[f"{name}_impression"] = paired_bootstrap(
                merged[f"{name}_cur"].to_numpy(),
                merged[f"{name}_base"].to_numpy(),
                users=None,
            )

    summary: dict[str, Any] = {
        "checkpoint": str(ckpt_file),
        "split": split,
        "resolved_precision": precision_label,
        "overall": overall,
        "stratified": stratified,
    }
    if paired_vs_baseline:
        summary["paired_vs_baseline"] = paired_vs_baseline

    if save_outputs:
        out_dir = ckpt_file.parent
        (out_dir / f"{split}_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        pd.DataFrame(imp_rows).to_csv(
            out_dir / f"{split}_impression_metrics.csv", index=False
        )
        if save_predictions and pred_rows:
            with gzip.open(
                out_dir / f"{split}_predictions.csv.gz", "wt", encoding="utf-8", newline=""
            ) as f:
                pd.DataFrame(pred_rows).to_csv(f, index=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MindRec checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt checkpoint.")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "E1", "E2"],
        help="Target evaluation split.",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Override data directory.")
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="Explicitly permit evaluating Development Test Split (`test`, 2019-11-14).",
    )
    parser.add_argument(
        "--allow-final-holdout-eval",
        action="store_true",
        help="Explicitly permit Phase 4 evaluation on Final Holdouts (`E1`/`E2`, 2019-11-15).",
    )
    parser.add_argument(
        "--compare-baseline",
        type=str,
        default=None,
        help="Optional impression_metrics.csv path for 2000x paired bootstrap comparison.",
    )
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    result = evaluate_checkpoint(
        args.checkpoint,
        split=args.split,
        data_dir=args.data_dir,
        allow_test=args.allow_test_eval,
        allow_final_holdout=args.allow_final_holdout_eval,
        compare_baseline_csv=args.compare_baseline,
        save_outputs=True,
        save_predictions=args.save_predictions,
    )
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
