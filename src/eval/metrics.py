"""Impression-level news ranking metrics with exact baseline tie-breaking parity."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

METRIC_NAMES: tuple[str, ...] = ("auc", "mrr", "ndcg5", "ndcg10")


def impression_metrics(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    candidate_ids: Sequence[str],
    impression_key: str,
    seed: int = 20261208,
) -> dict[str, float]:
    """Compute AUC (half-credit ties), all-positive MRR, and binary nDCG@5/10 for one Impression."""
    raw_y = np.asarray(labels)
    if not np.isin(raw_y, [0, 1]).all():
        raise ValueError("Binary labels required")
    y = raw_y.astype(int)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or len(y) == 0 or len(candidate_ids) != len(y):
        raise ValueError("Invalid input lengths")
    if not np.isfinite(s).all():
        raise ValueError("Finite scores required")
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Duplicate candidates in impression")

    pos = int(y.sum())
    neg = len(y) - pos
    auc = float("nan")
    if pos > 0 and neg > 0:
        order = np.argsort(s, kind="stable")
        ss = s[order]
        yy = y[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        ends = np.r_[starts[1:], len(y)]
        rank_sum = sum(
            float(yy[a:b].sum()) * (a + 1 + b) / 2.0 for a, b in zip(starts, ends, strict=True)
        )
        auc = (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)

    ties = [
        hashlib.sha256(f"{seed}|{impression_key}|{cid}".encode()).hexdigest()
        for cid in candidate_ids
    ]
    rank_order = sorted(range(len(y)), key=lambda j: (-s[j], ties[j], str(candidate_ids[j])))
    ranked = y[rank_order]

    out: dict[str, float] = {
        "auc": float(auc),
        "mrr": float("nan"),
        "ndcg5": float("nan"),
        "ndcg10": float("nan"),
    }
    if pos > 0:
        out["mrr"] = float(np.sum(ranked / np.arange(1, len(y) + 1)) / pos)
        for k in (5, 10):
            limit = min(k, len(y))
            discounts = 1.0 / np.log2(np.arange(2, limit + 2))
            ideal = float(discounts[: min(pos, k)].sum())
            out[f"ndcg{k}"] = float(np.sum(ranked[:k] * discounts) / ideal)
    return out


def aggregate_impression_metrics(
    per_impression: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Equal-weight average of finite impression metrics."""
    out: dict[str, float] = {}
    for name in METRIC_NAMES:
        vals = np.asarray([float(row[name]) for row in per_impression], dtype=float)
        valid = vals[np.isfinite(vals)]
        out[name] = float(valid.mean()) if len(valid) > 0 else float("nan")
    out["impressions"] = float(len(per_impression))
    return out
