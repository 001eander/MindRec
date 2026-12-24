"""Knowledge-graph entity and TransE relation feature preparation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.loaders import ENTITY_EMBEDDING_DIM, parse_entities_json


@dataclass(frozen=True)
class NewsKGFeatures:
    """Aligned per-news knowledge-graph tensors and discrete WikidataId sets."""

    ent_vecs: np.ndarray  # (N, 100) float32, L2-normalized weighted pool; 0 when has_ent==0
    has_ent: np.ndarray  # (N,) float32, 1.0 if >=1 entity exists in .vec else 0.0
    top_ent_vecs: np.ndarray  # (N, top_m, 100) float32, raw TransE vectors for 1-hop relation match
    top_ent_mask: np.ndarray  # (N, top_m) float32, 1.0 for valid entity slot else 0.0
    wikidata_ids: tuple[frozenset[str], ...]  # All WikidataIds from news.tsv JSON (incl. .vec OOV)


def _extract_ranked_entities(
    title_raw: str,
    abstract_raw: str,
    entity_vecs: Mapping[str, np.ndarray],
    title_weight: float = 1.0,
    abstract_weight: float = 0.5,
) -> tuple[list[tuple[str, float, int, float]], frozenset[str]]:
    """Return ([(qid, weight, is_title, conf), ...], all_qids_set) for one news article."""
    all_qids: set[str] = set()
    # Keep best entry per WikidataId: prefer title (is_title=1), then highest confidence
    best_per_qid: dict[str, tuple[float, int, float]] = {}

    for is_title, raw_str, source_w in (
        (1, title_raw, title_weight),
        (0, abstract_raw, abstract_weight),
    ):
        for ent in parse_entities_json(raw_str):
            qid_obj = ent.get("WikidataId")
            if not isinstance(qid_obj, str) or not qid_obj:
                continue
            all_qids.add(qid_obj)
            if qid_obj not in entity_vecs:
                continue
            conf_obj = ent.get("Confidence", 1.0)
            conf = float(conf_obj) if isinstance(conf_obj, (int, float, str)) else 1.0
            conf = max(0.0, conf)
            weight = source_w * conf
            prev = best_per_qid.get(qid_obj)
            if prev is None or (is_title, conf) > (prev[1], prev[2]):
                best_per_qid[qid_obj] = (weight, is_title, conf)

    ranked = [
        (qid, w, is_t, c)
        for qid, (w, is_t, c) in best_per_qid.items()
    ]
    # Prioritize title entities first, then confidence descending, then qid for determinism
    ranked.sort(key=lambda item: (-item[2], -item[3], item[0]))
    return ranked, frozenset(all_qids)


def build_news_kg_features(
    news_df: pd.DataFrame,
    entity_vecs: Mapping[str, np.ndarray],
    *,
    relation_top_m: int = 2,
    title_weight: float = 1.0,
    abstract_weight: float = 0.5,
    dim: int = ENTITY_EMBEDDING_DIM,
) -> NewsKGFeatures:
    """Build per-news entity pooled vectors, top-m TransE vectors, masks, and WikidataId sets."""
    if relation_top_m < 1:
        raise ValueError(f"relation_top_m must be >= 1, got {relation_top_m}")

    n_news = len(news_df)
    ent_pool = np.zeros((n_news, dim), dtype=np.float32)
    has_ent = np.zeros((n_news,), dtype=np.float32)
    top_vecs = np.zeros((n_news, relation_top_m, dim), dtype=np.float32)
    top_mask = np.zeros((n_news, relation_top_m), dtype=np.float32)
    all_qids_list: list[frozenset[str]] = []

    title_col = news_df["title_entities"].tolist()
    abs_col = news_df["abstract_entities"].tolist()

    for idx in range(n_news):
        ranked, qids = _extract_ranked_entities(
            title_col[idx],
            abs_col[idx],
            entity_vecs,
            title_weight=title_weight,
            abstract_weight=abstract_weight,
        )
        all_qids_list.append(qids)
        if not ranked:
            continue

        has_ent[idx] = 1.0
        weights = np.asarray([item[1] for item in ranked], dtype=np.float32)
        vecs = np.stack([entity_vecs[item[0]] for item in ranked], axis=0).astype(np.float32)
        if float(weights.sum()) > 0.0:
            pooled = (weights[:, None] * vecs).sum(axis=0)
        else:
            # Fallback to source-priority weights if all reported confidences are 0
            fallback_w = np.asarray(
                [title_weight if item[2] == 1 else abstract_weight for item in ranked],
                dtype=np.float32,
            )
            pooled = (fallback_w[:, None] * vecs).sum(axis=0)
        norm = float(np.linalg.norm(pooled))
        if norm > 0.0:
            ent_pool[idx] = pooled / norm

        take = min(relation_top_m, len(ranked))
        for slot in range(take):
            top_vecs[idx, slot] = entity_vecs[ranked[slot][0]]
            top_mask[idx, slot] = 1.0

    return NewsKGFeatures(
        ent_vecs=ent_pool,
        has_ent=has_ent,
        top_ent_vecs=top_vecs,
        top_ent_mask=top_mask,
        wikidata_ids=tuple(all_qids_list),
    )


def build_relation_matrix(
    relation_vecs: Mapping[str, np.ndarray],
    *,
    dim: int = ENTITY_EMBEDDING_DIM,
) -> tuple[list[str], np.ndarray]:
    """Convert relation_embedding.vec dict into deterministic sorted (R, dim) float32 matrix."""
    rel_ids = sorted(relation_vecs.keys())
    if not rel_ids:
        return [], np.zeros((0, dim), dtype=np.float32)
    mat = np.stack([relation_vecs[rid] for rid in rel_ids], axis=0).astype(np.float32)
    if mat.shape[1] != dim:
        raise ValueError(f"Expected relation matrix dim {dim}, got {mat.shape}")
    return rel_ids, mat
