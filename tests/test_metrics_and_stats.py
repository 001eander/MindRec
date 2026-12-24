"""Tests for ranking metrics parity (<1e-12 vs baseline), stratification, and paired bootstrap."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import pytest

from src.eval.metrics import aggregate_impression_metrics, impression_metrics
from src.eval.stats import compute_stratified_metrics, paired_bootstrap

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_RUN_DIR = REPO_ROOT / "archive" / "baseline" / "runs" / "full384"


@pytest.mark.slow
def test_metrics_match_baseline_validation_predictions_within_1e_12() -> None:
    expected: dict[str, dict[str, float]] = {}
    with (BASELINE_RUN_DIR / "validation_results.csv").open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            expected[row["model"]] = {
                "auc": float(row["auc"]),
                "mrr": float(row["mrr"]),
                "ndcg5": float(row["ndcg5"]),
                "ndcg10": float(row["ndcg10"]),
            }

    model_cols = {
        "popularity": "popularity_score",
        "cosine": "cosine_score",
        "ridge_content": "ridge_content_score",
        "ridge_interaction": "ridge_interaction_score",
    }
    grouped: dict[str, dict[str, list[object]]] = {}
    with gzip.open(
        BASELINE_RUN_DIR / "validation_predictions.csv.gz", "rt", encoding="utf-8-sig"
    ) as f:
        for row in csv.DictReader(f):
            key = f"{row['source']}:{row['impression_id']}"
            bucket = grouped.setdefault(
                key,
                {
                    "labels": [],
                    "news_ids": [],
                    "popularity": [],
                    "cosine": [],
                    "ridge_content": [],
                    "ridge_interaction": [],
                },
            )
            bucket["labels"].append(int(row["label"]))
            bucket["news_ids"].append(row["news_id"])
            for model_name, col in model_cols.items():
                bucket[model_name].append(float(row[col]))

    assert len(grouped) == 6327
    for model_name in model_cols:
        per_imp = [
            impression_metrics(
                labels=g["labels"],
                scores=g[model_name],
                candidate_ids=g["news_ids"],
                impression_key=imp_key,
                seed=20261208,
            )
            for imp_key, g in grouped.items()
        ]
        agg = aggregate_impression_metrics(per_imp)
        for metric_name in ("auc", "mrr", "ndcg5", "ndcg10"):
            assert abs(agg[metric_name] - expected[model_name][metric_name]) < 1e-12, (
                f"{model_name}.{metric_name}: got {agg[metric_name]}, "
                f"expected {expected[model_name][metric_name]}"
            )


def test_impression_metrics_ties_and_multi_click_mrr() -> None:
    # Exact tie in scores must give AUC = 0.5 and deterministic ranking independent of order
    m1 = impression_metrics([1, 0, 0], [0.5, 0.5, 0.5], ["N1", "N2", "N3"], "train:10")
    m2 = impression_metrics([0, 1, 0], [0.5, 0.5, 0.5], ["N2", "N1", "N3"], "train:10")
    assert m1["auc"] == pytest.approx(0.5)
    assert m1["mrr"] == pytest.approx(m2["mrr"])
    assert m1["ndcg10"] == pytest.approx(m2["ndcg10"])

    # Multi-click MRR averages reciprocal ranks of ALL positives: ranks 1 and 3 -> (1 + 1/3)/2 = 2/3
    m_multi = impression_metrics(
        [1, 0, 1, 0], [4.0, 3.0, 2.0, 1.0], ["A", "B", "C", "D"], "train:1"
    )
    assert m_multi["mrr"] == pytest.approx((1.0 + 1.0 / 3.0) / 2.0)


def test_paired_bootstrap_and_stratified_metrics() -> None:
    # Known deterministic difference of +0.2 across users
    a = np.array([0.8, 0.7, 0.6, 0.5])
    b = np.array([0.6, 0.5, 0.4, 0.3])
    readers = np.array(["U1", "U1", "U2", "U3"])
    ci = paired_bootstrap(a, b, readers=readers, repeats=500, seed=20261208)
    assert ci["difference"] == pytest.approx(0.2)
    assert ci["ci_low"] == pytest.approx(0.2)
    assert ci["ci_high"] == pytest.approx(0.2)
    assert ci["resampling_units"] == 3

    rows = [
        {
            "auc": 0.7,
            "mrr": 0.4,
            "ndcg5": 0.4,
            "ndcg10": 0.5,
            "seen_user_train": 1,
            "history_bucket": "empty",
        },
        {
            "auc": 0.8,
            "mrr": 0.5,
            "ndcg5": 0.5,
            "ndcg10": 0.6,
            "seen_user_train": 0,
            "history_bucket": "short_1_5",
        },
        {
            "auc": 0.9,
            "mrr": 0.6,
            "ndcg5": 0.6,
            "ndcg10": 0.7,
            "seen_user_train": 1,
            "history_bucket": "long_6_plus",
        },
    ]
    strata = compute_stratified_metrics(rows)
    assert strata["seen_1"]["impressions"] == 2
    assert strata["seen_0"]["impressions"] == 1
    assert strata["bucket_long_6_plus"]["ndcg10"] == pytest.approx(0.7)
