"""Train-only feature preprocessing, ImpressionDataset, and unique-news batch collation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.kg_features import NewsKGFeatures, build_news_kg_features
from src.data.loaders import ENTITY_EMBEDDING_DIM, ImpressionRecord, format_news_text_by_mode

EXACT_QID_FEAT_DIM = 3


def select_history_ids(
    history: Sequence[str],
    known_news: Mapping[str, Any] | set[str] | frozenset[str],
    *,
    history_mode: str = "full",
    max_history_len: int | None = None,
) -> list[str]:
    """Slice rightmost history BEFORE filtering missing IDs, preserving duplicates and order."""
    if history_mode not in {"full", "last5"}:
        raise ValueError(f"Unsupported history_mode: {history_mode!r}")
    if max_history_len is not None and max_history_len <= 0:
        raise ValueError("max_history_len must be positive or None")

    if history_mode == "last5":
        sliced: Sequence[str] = history[-5:]
    elif max_history_len is not None:
        sliced = history[-max_history_len:]
    else:
        sliced = history

    return [nid for nid in sliced if nid in known_news]


@dataclass(frozen=True)
class FittedNewsPreprocessor:
    """Vocabulary and title-length moments fitted strictly on the active Train Split."""

    cat_vocab: dict[str, int]  # 0 reserved for <UNK>
    subcat_vocab: dict[str, int]  # 0 reserved for <UNK>
    title_len_mean: float
    title_len_std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cat_vocab": self.cat_vocab,
            "subcat_vocab": self.subcat_vocab,
            "title_len_mean": self.title_len_mean,
            "title_len_std": self.title_len_std,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FittedNewsPreprocessor:
        return cls(
            cat_vocab={str(k): int(v) for k, v in payload["cat_vocab"].items()},
            subcat_vocab={str(k): int(v) for k, v in payload["subcat_vocab"].items()},
            title_len_mean=float(payload["title_len_mean"]),
            title_len_std=float(payload["title_len_std"]),
        )


@dataclass
class NewsFeatureStore:
    """In-memory indexed table of all news features for fast unique-news batching."""

    news_ids: tuple[str, ...]
    news_id_to_idx: dict[str, int]
    texts: tuple[str, ...]
    precomputed_embs: np.ndarray  # (N, 384) float32
    cat_ids: np.ndarray  # (N,) int64
    subcat_ids: np.ndarray  # (N,) int64
    title_log_len_std: np.ndarray  # (N,) float32
    kg: NewsKGFeatures
    preprocessor: FittedNewsPreprocessor

    def gather_tensors(
        self,
        unique_idx_cpu: torch.Tensor,
        device: torch.device,
        *,
        override_text_embs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Gather unique-news tensors for a batch onto `device`."""
        idx_np = unique_idx_cpu.numpy()
        if override_text_embs is not None:
            text_embs = override_text_embs.to(device, non_blocking=True)
        else:
            text_embs = torch.from_numpy(self.precomputed_embs[idx_np]).to(
                device, non_blocking=True
            )
        return {
            "text_embs": text_embs,
            "cat_ids": torch.from_numpy(self.cat_ids[idx_np]).to(device, non_blocking=True),
            "subcat_ids": torch.from_numpy(self.subcat_ids[idx_np]).to(device, non_blocking=True),
            "title_log_len_std": torch.from_numpy(self.title_log_len_std[idx_np]).to(
                device, non_blocking=True
            ),
            "ent_vecs": torch.from_numpy(self.kg.ent_vecs[idx_np]).to(device, non_blocking=True),
            "has_ent": torch.from_numpy(self.kg.has_ent[idx_np]).to(device, non_blocking=True),
            "top_ent_vecs": torch.from_numpy(self.kg.top_ent_vecs[idx_np]).to(
                device, non_blocking=True
            ),
            "top_ent_mask": torch.from_numpy(self.kg.top_ent_mask[idx_np]).to(
                device, non_blocking=True
            ),
        }

    @property
    def num_categories(self) -> int:
        return len(self.preprocessor.cat_vocab) + 1  # +1 for <UNK> at index 0

    @property
    def num_subcategories(self) -> int:
        return len(self.preprocessor.subcat_vocab) + 1  # +1 for <UNK> at index 0

    @classmethod
    def from_news_df(
        cls,
        news_df: pd.DataFrame,
        *,
        train_news_ids: Iterable[str] | None,
        news_to_row: Mapping[str, int],
        news_embeddings: np.ndarray,
        entity_vecs: Mapping[str, np.ndarray] | None = None,
        relation_top_m: int = 2,
        fitted_preprocessor: FittedNewsPreprocessor | None = None,
        text_format: str = "plain",
    ) -> NewsFeatureStore:
        """Build a NewsFeatureStore fitting vocabs/scalers strictly on `train_news_ids`."""
        df = news_df.drop_duplicates(subset=["news_id"], keep="first").reset_index(drop=True)
        news_ids = tuple(df["news_id"].tolist())
        news_id_to_idx = {nid: i for i, nid in enumerate(news_ids)}

        titles = df["title"].tolist()
        abstracts = df["abstract"].tolist()
        categories = df["category"].tolist()
        subcategories = df["subcategory"].tolist()
        title_ents = (
            df["title_entities"].tolist()
            if "title_entities" in df.columns
            else [""] * len(news_ids)
        )
        abstract_ents = (
            df["abstract_entities"].tolist()
            if "abstract_entities" in df.columns
            else [""] * len(news_ids)
        )
        texts = tuple(
            format_news_text_by_mode(
                t,
                a,
                category=c,
                subcategory=sc,
                title_entities_raw=te,
                abstract_entities_raw=ae,
                text_format=text_format,
            )
            for t, a, c, sc, te, ae in zip(
                titles, abstracts, categories, subcategories, title_ents, abstract_ents, strict=True
            )
        )
        raw_log_lens = np.asarray([np.log1p(len(t.split())) for t in titles], dtype=np.float32)

        if fitted_preprocessor is None:
            if train_news_ids is None:
                raise ValueError("Either train_news_ids or fitted_preprocessor must be provided")
            train_set = set(train_news_ids)
            train_mask = np.asarray([nid in train_set for nid in news_ids], dtype=bool)
            if not train_mask.any():
                raise ValueError("train_news_ids has zero overlap with news_df")

            train_cats = sorted(set(df.loc[train_mask, "category"].tolist()))
            train_subcats = sorted(set(df.loc[train_mask, "subcategory"].tolist()))
            cat_vocab = {c: i + 1 for i, c in enumerate(train_cats)}
            subcat_vocab = {s: i + 1 for i, s in enumerate(train_subcats)}
            mean_val = float(raw_log_lens[train_mask].mean())
            std_val = float(raw_log_lens[train_mask].std())
            if std_val <= 1e-8:
                std_val = 1.0
            preprocessor = FittedNewsPreprocessor(
                cat_vocab=cat_vocab,
                subcat_vocab=subcat_vocab,
                title_len_mean=mean_val,
                title_len_std=std_val,
            )
        else:
            preprocessor = fitted_preprocessor

        cat_ids = np.asarray(
            [preprocessor.cat_vocab.get(c, 0) for c in df["category"].tolist()],
            dtype=np.int64,
        )
        subcat_ids = np.asarray(
            [preprocessor.subcat_vocab.get(s, 0) for s in df["subcategory"].tolist()],
            dtype=np.int64,
        )
        title_log_len_std = (
            (raw_log_lens - preprocessor.title_len_mean) / preprocessor.title_len_std
        ).astype(np.float32)

        emb_dim = int(news_embeddings.shape[1])
        aligned_embs = np.zeros((len(news_ids), emb_dim), dtype=np.float32)
        for i, nid in enumerate(news_ids):
            row = news_to_row.get(nid)
            if row is not None:
                aligned_embs[i] = news_embeddings[row]

        kg = build_news_kg_features(
            df,
            entity_vecs or {},
            relation_top_m=relation_top_m,
            dim=ENTITY_EMBEDDING_DIM,
        )

        return cls(
            news_ids=news_ids,
            news_id_to_idx=news_id_to_idx,
            texts=texts,
            precomputed_embs=aligned_embs,
            cat_ids=cat_ids,
            subcat_ids=subcat_ids,
            title_log_len_std=title_log_len_std,
            kg=kg,
            preprocessor=preprocessor,
        )


@dataclass(frozen=True)
class PreparedImpression:
    """Indexed impression ready for fast batching."""

    impression_id: str
    impression_key: str
    user_id: str
    raw_history_length: int
    history_indices: tuple[int, ...]
    last5_indices: tuple[int, ...]
    candidate_indices: tuple[int, ...]
    candidate_ids: tuple[str, ...]
    labels: tuple[int, ...]


class ImpressionDataset(Dataset[PreparedImpression]):
    """Impression-level dataset supporting full/last5 history and optional negative subsampling."""

    def __init__(
        self,
        records: Sequence[ImpressionRecord],
        store: NewsFeatureStore,
        *,
        history_mode: str = "full",
        max_history_len: int | None = None,
        train_max_negatives: int | None = None,
        hard_negative_ratio: float = 0.0,
        seed: int = 20261208,
    ) -> None:
        if train_max_negatives is not None and train_max_negatives <= 0:
            raise ValueError(f"train_max_negatives must be >= 1 or None, got {train_max_negatives}")
        if not (0.0 <= hard_negative_ratio <= 1.0):
            raise ValueError(
                f"hard_negative_ratio must be within [0.0, 1.0], got {hard_negative_ratio}"
            )
        self.store = store
        self.history_mode = history_mode
        self.max_history_len = max_history_len
        self.train_max_negatives = train_max_negatives
        self.hard_negative_ratio = float(hard_negative_ratio)
        self._seed = seed
        self._sample_step = 0

        idx_map = store.news_id_to_idx
        prepared: list[PreparedImpression] = []
        for rec in records:
            selected_hist = select_history_ids(
                rec.history,
                idx_map,
                history_mode=history_mode,
                max_history_len=max_history_len,
            )
            last5_cap = 5 if max_history_len is None else min(5, max_history_len)
            last5_hist = select_history_ids(
                rec.history, idx_map, history_mode="full", max_history_len=last5_cap
            )
            hist_idx = tuple(idx_map[nid] for nid in selected_hist)
            last5_idx = tuple(idx_map[nid] for nid in last5_hist)
            missing_cands = [nid for nid in rec.candidate_ids if nid not in idx_map]
            if missing_cands:
                raise KeyError(
                    f"Impression {rec.impression_key} contains candidate news missing from store: "
                    f"{missing_cands[:5]}"
                )
            cand_idx = tuple(idx_map[nid] for nid in rec.candidate_ids)
            cand_ids = rec.candidate_ids
            labels = rec.labels
            prepared.append(
                PreparedImpression(
                    impression_id=rec.impression_id,
                    impression_key=rec.impression_key,
                    user_id=rec.user_id,
                    raw_history_length=len(rec.history),
                    history_indices=hist_idx,
                    last5_indices=last5_idx,
                    candidate_indices=cand_idx,
                    candidate_ids=cand_ids,
                    labels=labels,
                )
            )
        self._items = prepared

    def unique_news_indices(self) -> list[int]:
        """Return sorted unique global news indices referenced across all impressions."""
        seen: set[int] = set()
        for item in self._items:
            seen.update(item.history_indices)
            seen.update(item.candidate_indices)
        return sorted(seen)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> PreparedImpression:
        item = self._items[index]
        if self.train_max_negatives is None:
            return item

        pos_positions = [i for i, lbl in enumerate(item.labels) if lbl == 1]
        neg_positions = [i for i, lbl in enumerate(item.labels) if lbl == 0]
        if len(neg_positions) <= self.train_max_negatives:
            return item

        # Worker-safe per-draw RNG seeded from (seed, index, draw counter)
        self._sample_step += 1
        rng = np.random.default_rng((self._seed, index, self._sample_step))

        chosen_negs: list[int] = []
        remaining_negs = neg_positions
        if self.hard_negative_ratio > 0.0 and item.history_indices:
            n_hard = min(
                len(neg_positions),
                round(self.train_max_negatives * self.hard_negative_ratio),
            )
            if n_hard > 0:
                hist_embs = self.store.precomputed_embs[list(item.history_indices)]
                reader_vec = hist_embs.mean(axis=0)
                norm = float(np.linalg.norm(reader_vec))
                if norm > 1e-8:
                    reader_vec = reader_vec / norm
                    neg_news_idx = [item.candidate_indices[p] for p in neg_positions]
                    neg_embs = self.store.precomputed_embs[neg_news_idx]
                    sims = neg_embs @ reader_vec
                    order = np.argsort(-sims, kind="mergesort")
                    hard_idx = set(order[:n_hard].tolist())
                    chosen_negs = [neg_positions[i] for i in order[:n_hard].tolist()]
                    remaining_negs = [p for i, p in enumerate(neg_positions) if i not in hard_idx]

        n_rand = self.train_max_negatives - len(chosen_negs)
        if n_rand > 0 and remaining_negs:
            rand_negs = rng.choice(
                remaining_negs, size=min(n_rand, len(remaining_negs)), replace=False
            ).tolist()
            chosen_negs.extend(rand_negs)

        keep = sorted(pos_positions + chosen_negs)
        return PreparedImpression(
            impression_id=item.impression_id,
            impression_key=item.impression_key,
            user_id=item.user_id,
            raw_history_length=item.raw_history_length,
            history_indices=item.history_indices,
            last5_indices=item.last5_indices,
            candidate_indices=tuple(item.candidate_indices[i] for i in keep),
            candidate_ids=tuple(item.candidate_ids[i] for i in keep),
            labels=tuple(item.labels[i] for i in keep),
        )


class UniqueNewsCollator:
    """Batch collator deduplicating all history & candidate news IDs across the batch."""

    def __init__(self, store: NewsFeatureStore) -> None:
        self.store = store

    def __call__(self, batch: Sequence[PreparedImpression]) -> dict[str, Any]:
        bsz = len(batch)
        max_hist = max((len(x.history_indices) for x in batch), default=0)
        max_cand = max(len(x.candidate_indices) for x in batch)
        # Ensure at least 1 slot for history tensors so empty-history batches stay rank-2
        hist_width = max(1, max_hist)

        unique_news: list[int] = []
        global_to_local: dict[int, int] = {}

        def _local(global_idx: int) -> int:
            loc = global_to_local.get(global_idx)
            if loc is None:
                loc = len(unique_news)
                global_to_local[global_idx] = loc
                unique_news.append(global_idx)
            return loc

        hist_local = np.zeros((bsz, hist_width), dtype=np.int64)
        hist_mask = np.zeros((bsz, hist_width), dtype=np.bool_)
        cand_local = np.zeros((bsz, max_cand), dtype=np.int64)
        cand_mask = np.zeros((bsz, max_cand), dtype=np.bool_)
        labels = np.zeros((bsz, max_cand), dtype=np.float32)
        exact_qid_feats = np.zeros((bsz, max_cand, EXACT_QID_FEAT_DIM), dtype=np.float32)

        qids_table = self.store.kg.wikidata_ids

        for b, item in enumerate(batch):
            hist_qids: set[str] = set()
            for j, g_idx in enumerate(item.history_indices):
                hist_local[b, j] = _local(g_idx)
                hist_mask[b, j] = True
                hist_qids.update(qids_table[g_idx])

            last5_qids: set[str] = set()
            for g_idx in item.last5_indices:
                last5_qids.update(qids_table[g_idx])

            for k, (g_idx, lbl) in enumerate(zip(item.candidate_indices, item.labels, strict=True)):
                cand_local[b, k] = _local(g_idx)
                cand_mask[b, k] = True
                labels[b, k] = float(lbl)

                if hist_qids:
                    cand_qids = qids_table[g_idx]
                    if cand_qids:
                        overlap = len(cand_qids & hist_qids)
                        if overlap > 0:
                            exact_qid_feats[b, k, 0] = float(np.log1p(overlap))
                            exact_qid_feats[b, k, 1] = float(overlap / len(cand_qids))
                            if cand_qids & last5_qids:
                                exact_qid_feats[b, k, 2] = 1.0

        unique_arr = np.asarray(unique_news, dtype=np.int64)
        return {
            "unique_news_idx": torch.from_numpy(unique_arr),
            "history_local_idx": torch.from_numpy(hist_local),
            "history_mask": torch.from_numpy(hist_mask),
            "cand_local_idx": torch.from_numpy(cand_local),
            "cand_mask": torch.from_numpy(cand_mask),
            "labels": torch.from_numpy(labels),
            "exact_qid_feats": torch.from_numpy(exact_qid_feats),
            "impression_ids": [x.impression_id for x in batch],
            "impression_keys": [x.impression_key for x in batch],
            "user_ids": [x.user_id for x in batch],
            "candidate_ids_list": [x.candidate_ids for x in batch],
            "raw_history_lengths": [x.raw_history_length for x in batch],
        }
