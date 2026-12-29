"""Unified evaluation entrypoint with explicit data-isolation guardrails, paired bootstrap, and case export."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.config import ExperimentConfig
from src.data.dataset import FittedNewsPreprocessor, ImpressionDataset
from src.data.loaders import (
    ImpressionRecord,
    assert_split_allowed,
    load_behaviors,
    load_sample_split,
)
from src.data.splits import build_development_splits
from src.eval.metrics import METRIC_NAMES
from src.eval.stats import paired_bootstrap
from src.models.ranker import NewsRanker
from src.train import (
    build_store_and_relations,
    evaluate_dataset,
    resolve_device_and_precision,
    save_predictions_gz,
)


def _load_split_records(
    data_dir: Path | str,
    split: str,
    *,
    allow_test: bool = False,
    allow_final_holdout: bool = False,
) -> tuple[str, list[ImpressionRecord]]:
    """Load ImpressionRecords for `val`, `test`, `E1`, or `E2` under strict isolation guardrails."""
    assert_split_allowed(split, allow_test=allow_test, allow_final_holdout=allow_final_holdout)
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


def _build_case_analysis_df(
    *,
    imp_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    records: list[ImpressionRecord],
    news_df: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    """Extract top-N best and worst impressions by nDCG@10 with titles and Reading History summary."""
    imp_df = pd.DataFrame(imp_rows).sort_values("ndcg10", kind="mergesort")
    worst_ids = imp_df.head(top_n)["impression_id"].tolist()
    best_ids = imp_df.tail(top_n)["impression_id"].iloc[::-1].tolist()
    selected = [(imp_id, "best") for imp_id in best_ids] + [
        (imp_id, "worst") for imp_id in worst_ids
    ]
    selected_set = {imp_id for imp_id, _ in selected}

    news_meta = news_df.drop_duplicates("news_id").set_index("news_id")
    rec_map = {r.impression_id: r for r in records if r.impression_id in selected_set}
    imp_metric_map = {r["impression_id"]: r for r in imp_rows if r["impression_id"] in selected_set}
    preds_by_imp: dict[str, list[dict[str, Any]]] = {}
    for p in pred_rows:
        if p["impression_id"] in selected_set:
            preds_by_imp.setdefault(p["impression_id"], []).append(p)

    case_rows: list[dict[str, Any]] = []
    for imp_id, group_tag in selected:
        rec = rec_map[imp_id]
        hist_cats = Counter(
            str(news_meta.at[nid, "category"]) for nid in rec.history if nid in news_meta.index
        )
        hist_summary = ", ".join(f"{c}:{cnt}" for c, cnt in hist_cats.most_common(5))
        ranked = sorted(preds_by_imp.get(imp_id, []), key=lambda x: -float(x["score"]))
        ndcg10 = float(imp_metric_map[imp_id]["ndcg10"])
        for rank_idx, p in enumerate(ranked[:10], start=1):
            nid = str(p["news_id"])
            title = str(news_meta.at[nid, "title"]) if nid in news_meta.index else ""
            cat = str(news_meta.at[nid, "category"]) if nid in news_meta.index else ""
            subcat = str(news_meta.at[nid, "subcategory"]) if nid in news_meta.index else ""
            case_rows.append(
                {
                    "case_group": group_tag,
                    "impression_id": imp_id,
                    "ndcg10": ndcg10,
                    "rank": rank_idx,
                    "news_id": nid,
                    "label": int(p["label"]),
                    "score": float(p["score"]),
                    "category": cat,
                    "subcategory": subcat,
                    "title": title,
                    "history_length": len(rec.history),
                    "history_top_categories": hist_summary,
                }
            )
    return pd.DataFrame(case_rows)


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    *,
    split: str = "val",
    data_dir: Path | str | None = None,
    embeddings_dir: Path | str | None = None,
    allow_test: bool = False,
    allow_final_holdout: bool = False,
    compare_baseline_csv: Path | str | None = None,
    compare_model: str = "ridge_interaction",
    save_outputs: bool = True,
    save_predictions: bool = False,
    export_cases: int = 0,
    max_impressions: int | None = None,
) -> dict[str, Any]:
    """Reload a saved checkpoint and evaluate on `val`, `test`, `E1`, or `E2`."""
    assert_split_allowed(split, allow_test=allow_test, allow_final_holdout=allow_final_holdout)
    ckpt_file = Path(checkpoint_path)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    effective_data_dir = Path(data_dir) if data_dir is not None else Path(cfg.data_dir)
    effective_embeddings_dir = (
        embeddings_dir if embeddings_dir is not None else cfg.precomputed_embeddings_dir
    )
    preprocessor = FittedNewsPreprocessor.from_dict(ckpt["preprocessor"])
    seen_train_readers = set(ckpt.get("train_reader_ids", ckpt.get("train_user_ids", [])))

    source, records = _load_split_records(
        effective_data_dir,
        split,
        allow_test=allow_test,
        allow_final_holdout=allow_final_holdout,
    )
    if max_impressions is not None:
        records = records[:max_impressions]

    store, relation_matrix, news_df = build_store_and_relations(
        effective_data_dir,
        source=source,
        use_entity=cfg.model.use_entity,
        use_relation=cfg.model.use_relation,
        relation_top_m=cfg.model.relation_top_m,
        fitted_preprocessor=preprocessor,
        allow_final_holdout=(source == "dev" and allow_final_holdout),
        text_format=cfg.text_format,
        embeddings_dir=effective_embeddings_dir,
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
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    need_preds = save_predictions or export_cases > 0
    overall, stratified, imp_rows, pred_rows = evaluate_dataset(
        model,
        dataset,
        store,
        seen_train_readers=seen_train_readers,
        device=device,
        amp_dtype=amp_dtype,
        eval_batch_size=cfg.eval_batch_size,
        encode_micro_batch_size=cfg.encode_micro_batch_size,
        collect_predictions=need_preds,
    )

    paired_vs_baseline: dict[str, Any] = {}
    if compare_baseline_csv is not None:
        base_df = pd.read_csv(compare_baseline_csv, encoding="utf-8-sig")
        if "model" in base_df.columns:
            base_df = base_df.loc[base_df["model"] == compare_model].copy()
        cur_df = pd.DataFrame(imp_rows)
        base_df["source"] = base_df["source"].astype(str)
        base_df["impression_id"] = base_df["impression_id"].astype(str)
        cur_df["source"] = cur_df["source"].astype(str)
        cur_df["impression_id"] = cur_df["impression_id"].astype(str)
        merged = cur_df.merge(
            base_df, on=["source", "impression_id"], suffixes=("_cur", "_base"), how="inner"
        )
        if len(merged) != len(cur_df):
            raise ValueError(
                f"Paired comparison alignment mismatch: current has {len(cur_df)} impressions "
                f"but matched only {len(merged)} against {compare_baseline_csv}"
            )
        for name in METRIC_NAMES:
            paired_vs_baseline[f"{name}_reader_clustered"] = paired_bootstrap(
                merged[f"{name}_cur"].to_numpy(),
                merged[f"{name}_base"].to_numpy(),
                readers=merged["user_id_cur"].to_numpy(),
            )
            paired_vs_baseline[f"{name}_impression"] = paired_bootstrap(
                merged[f"{name}_cur"].to_numpy(),
                merged[f"{name}_base"].to_numpy(),
                readers=None,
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
        pd.DataFrame(imp_rows).to_csv(out_dir / f"{split}_impression_metrics.csv", index=False)
        if save_predictions and pred_rows:
            save_predictions_gz(out_dir / f"{split}_predictions.csv.gz", pred_rows)
        if export_cases > 0 and pred_rows:
            cases_df = _build_case_analysis_df(
                imp_rows=imp_rows,
                pred_rows=pred_rows,
                records=records,
                news_df=news_df,
                top_n=export_cases,
            )
            cases_df.to_csv(out_dir / f"{split}_cases.csv", index=False)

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
        "--embeddings-dir",
        type=str,
        default=None,
        help="Override precomputed embeddings directory (e.g. dev cache for Post-Holdout E1/E2).",
    )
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
    parser.add_argument(
        "--compare-model",
        type=str,
        default="ridge_interaction",
        help="Model name filter when comparing against a multi-model impression_metrics.csv.",
    )
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument(
        "--export-cases",
        type=int,
        default=0,
        help="If > 0, export top-N best and worst impressions with titles into <split>_cases.csv.",
    )
    args = parser.parse_args()

    result = evaluate_checkpoint(
        args.checkpoint,
        split=args.split,
        data_dir=args.data_dir,
        embeddings_dir=args.embeddings_dir,
        allow_test=args.allow_test_eval,
        allow_final_holdout=args.allow_final_holdout_eval,
        compare_baseline_csv=args.compare_baseline,
        compare_model=args.compare_model,
        save_outputs=True,
        save_predictions=args.save_predictions,
        export_cases=args.export_cases,
    )
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
