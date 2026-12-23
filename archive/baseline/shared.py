"""Reusable history/features/evaluation helpers; not a fitted model or training runner.
NumPy only. Preprocessing and model fitting must use training data only.
"""
import hashlib
import numpy as np


def build_history(history_ids, news_to_row, news_vectors, history_k=None):
    """Average selected news vectors then L2-normalize; zero for no valid history.
    news_vectors must already use the desired representation (raw or fitted PCA).
    history_k=None selects all; history_k=5 selects the last five stored IDs BEFORE
    filtering missing IDs. Do not fill missing recent IDs from older history.
    File order is preserved; no per-history timestamps are provided by this helper.
    """
    if history_k is not None and (not isinstance(history_k, int) or history_k <= 0):
        raise ValueError('history_k must be None or a positive integer')
    ids = list(history_ids)
    chosen = ids if history_k is None else ids[-history_k:]
    known = [news_to_row[i] for i in chosen if i in news_to_row]
    h = np.zeros(news_vectors.shape[1], dtype=np.float32)
    if known:
        h = np.asarray(news_vectors[known].mean(axis=0), dtype=np.float32)
        norm = float(np.linalg.norm(h))
        if norm > 0:
            h /= norm
    return h, dict(raw_length=len(ids), selected_length=len(chosen), valid_length=len(known))


def feature_batch(candidate_vectors, history_vectors, content_covariates=None, interaction=True):
    """Unstandardized [e, h*e, z_content]; one candidate per row, float32.
    Estimate column means/stds with training batches only; reuse at inference.
    Keep z_content identical between the content-only and interaction models.
    """
    e = np.asarray(candidate_vectors, dtype=np.float32)
    h = np.asarray(history_vectors, dtype=np.float32)
    if e.ndim != 2 or e.shape != h.shape:
        raise ValueError('candidate and history arrays must have equal 2-D shape')
    blocks = [e]
    if interaction:
        blocks.append(e * h)
    if content_covariates is not None:
        z = np.asarray(content_covariates, dtype=np.float32)
        if z.ndim != 2 or len(z) != len(e):
            raise ValueError('invalid content covariates')
        blocks.append(z)
    return np.concatenate(blocks, axis=1)


def impression_metrics(labels, scores, candidate_ids, impression_key, seed=20261208):
    """Group AUC; mean reciprocal ranks over ALL positives; binary nDCG@5/10.
    AUC ties receive half credit. Ranking ties use an ID-based deterministic hash,
    independent of original candidate order and labels. This is an explicit tie
    policy, not a claim of bit-for-bit equivalence to reference np.argsort ties.
    No positives: MRR/nDCG NaN (exclude and report count); single class: AUC NaN.
    """
    raw_y = np.asarray(labels)
    if not np.isin(raw_y, [0, 1]).all():
        raise ValueError('Binary labels required')
    y, s = raw_y.astype(int), np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not len(y) or len(candidate_ids) != len(y):
        raise ValueError('Invalid input lengths')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError('Binary labels and finite scores required')
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError('Duplicate candidates in impression')
    pos = int(y.sum())
    neg = len(y) - pos
    auc = float('nan')
    if pos and neg:
        order = np.argsort(s, kind='stable')
        ss, yy = s[order], y[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
        ends = np.r_[starts[1:], len(y)]
        rank_sum = sum(float(yy[a:b].sum()) * (a + 1 + b) / 2 for a, b in zip(starts, ends))
        auc = (rank_sum - pos * (pos + 1) / 2) / (pos * neg)
    ties = [hashlib.sha256(f'{seed}|{impression_key}|{i}'.encode()).hexdigest() for i in candidate_ids]
    order = sorted(range(len(y)), key=lambda j: (-s[j], ties[j], str(candidate_ids[j])))
    ranked = y[order]
    out = {'auc': float(auc), 'mrr': float('nan'), 'ndcg5': float('nan'), 'ndcg10': float('nan')}
    if pos:
        out['mrr'] = float(np.sum(ranked / np.arange(1, len(y)+1)) / pos)
        for k in (5, 10):
            discounts = 1 / np.log2(np.arange(2, min(k, len(y))+2))
            out[f'ndcg{k}'] = float(np.sum(ranked[:k]*discounts) / discounts[:min(pos, k)].sum())
    return out


def paired_bootstrap(values_a, values_b, users=None, repeats=2000, seed=20261208):
    """95% percentile CI for A-B; aligned per-impression arrays REQUIRED.
    users=None: resample impressions. Otherwise sample users with replacement and
    retain all their impressions; estimand remains the impression-weighted mean.
    These CIs condition on fitted models; they do not include training uncertainty.
    """
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    if a.ndim != 1 or a.shape != b.shape or repeats < 1:
        raise ValueError('Invalid inputs')
    valid = np.isfinite(a) & np.isfinite(b)
    delta = (a-b)[valid]
    if not len(delta):
        raise ValueError('No jointly valid impressions')
    rng = np.random.default_rng(seed)
    if users is None:
        sums, counts = delta, np.ones(len(delta))
    else:
        u = np.asarray(users)
        if u.shape != a.shape:
            raise ValueError('users length mismatch')
        _, inv = np.unique(u[valid], return_inverse=True)
        sums, counts = np.bincount(inv, weights=delta), np.bincount(inv)
    result = np.empty(repeats)
    for r in range(repeats):
        idx = rng.integers(0, len(sums), size=len(sums))
        result[r] = sums[idx].sum()/counts[idx].sum()
    lo, hi = np.quantile(result, [.025, .975])
    return dict(difference=float(delta.mean()), ci_low=float(lo), ci_high=float(hi),
                valid_impressions=len(delta), resampling_units=len(sums), repeats=repeats)


def nested_impression_subsets(impression_ids, fractions=(.15, .35, 1.), seed=20261208):
    """Stable input-order-independent nested subsets; floor(n*f), at least one.
    Sample whole impressions; use the same seed for all fractions. Does not sample
    candidates. Use several seeds to assess training-subsample variability.
    """
    ids = sorted(map(str, impression_ids))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Need nonempty unique impression IDs')
    if any(not 0 < f <= 1 for f in fractions):
        raise ValueError('Fractions must lie in (0,1]')
    permutation = np.random.default_rng(seed).permutation(len(ids))
    return {f: {ids[i] for i in permutation[:max(1, int(len(ids)*f))]} for f in fractions}
