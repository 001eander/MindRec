"""Stratified evaluation and reader-clustered paired bootstrap intervals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.eval.metrics import METRIC_NAMES, aggregate_impression_metrics


def paired_bootstrap(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    readers: Sequence[str] | np.ndarray | None = None,
    repeats: int = 2000,
    seed: int = 20261208,
) -> dict[str, float | int]:
    """95% percentile CI for (A - B); preserves impression-weighted mean under Reader clustering."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or repeats < 1:
        raise ValueError("Invalid paired bootstrap inputs")
    valid = np.isfinite(a) & np.isfinite(b)
    delta = (a - b)[valid]
    if len(delta) == 0:
        raise ValueError("No jointly valid impressions")

    rng = np.random.default_rng(seed)
    if readers is None:
        sums = delta
        counts = np.ones(len(delta), dtype=float)
    else:
        r_ids = np.asarray(readers)
        if r_ids.shape != a.shape:
            raise ValueError("readers length mismatch")
        _, inv = np.unique(r_ids[valid], return_inverse=True)
        sums = np.bincount(inv, weights=delta).astype(float)
        counts = np.bincount(inv).astype(float)

    n_units = len(sums)
    resamples = np.empty(repeats, dtype=float)
    for r in range(repeats):
        idx = rng.integers(0, n_units, size=n_units)
        resamples[r] = float(sums[idx].sum() / counts[idx].sum())

    lo, hi = np.quantile(resamples, [0.025, 0.975])
    return {
        "difference": float(delta.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "valid_impressions": len(delta),
        "resampling_units": int(n_units),
        "repeats": int(repeats),
    }


def _summarize_slice(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    agg = aggregate_impression_metrics(rows)
    out: dict[str, float | int] = {"impressions": len(rows)}
    for name in METRIC_NAMES:
        out[name] = float(agg[name])
    return out


def compute_stratified_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float | int]]:
    """Compute overall, Seen/Unseen Reader, history-bucket, and cross-stratified metrics."""
    result: dict[str, dict[str, float | int]] = {"overall": _summarize_slice(rows)}

    for seen_flag in (1, 0):
        subset = [r for r in rows if int(r["seen_user_train"]) == seen_flag]
        result[f"seen_{seen_flag}"] = _summarize_slice(subset)

    for bucket in ("empty", "short_1_5", "long_6_plus"):
        subset = [r for r in rows if str(r["history_bucket"]) == bucket]
        result[f"bucket_{bucket}"] = _summarize_slice(subset)

    for seen_flag in (1, 0):
        for bucket in ("empty", "short_1_5", "long_6_plus"):
            subset = [
                r
                for r in rows
                if int(r["seen_user_train"]) == seen_flag and str(r["history_bucket"]) == bucket
            ]
            result[f"seen_{seen_flag}_{bucket}"] = _summarize_slice(subset)

    return result
