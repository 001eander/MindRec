"""Strict data loaders and split-isolation guardrails for MIND-small."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

NEWS_COLUMNS: tuple[str, ...] = (
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
)

BEHAVIOR_COLUMNS: tuple[str, ...] = (
    "impression_id",
    "user_id",
    "time",
    "history",
    "impressions",
)

ENTITY_EMBEDDING_DIM = 100
NEWS_EMBEDDING_DIM = 384


class DataIsolationError(PermissionError):
    """Raised when code attempts to access a protected evaluation split."""


def assert_split_allowed(
    split_name: str,
    *,
    allow_test: bool = False,
    allow_final_holdout: bool = False,
) -> bool:
    """Enforce access guardrails for `test` (11/14) and final holdouts `E1`/`E2` (11/15)."""
    if split_name in {"train", "val"}:
        return True
    if split_name == "test":
        if not allow_test:
            raise DataIsolationError(
                "Access to Development Test Split (`test`, 2019-11-14) is blocked. "
                "Pass allow_test=True / --allow-test-eval only for frozen confirmatory evaluation."
            )
        return True
    if split_name in {"E1", "E2"}:
        if not allow_final_holdout:
            raise DataIsolationError(
                f"Access to Final Holdout Split (`{split_name}`, 2019-11-15) is blocked. "
                "Pass allow_final_holdout=True / --allow-final-holdout-eval only in Phase 4."
            )
        return True
    raise ValueError(f"Unknown split name: {split_name!r}")


def _assert_source_allowed(source: str, *, allow_final_holdout: bool = False) -> None:
    if source == "train":
        return
    if source == "dev":
        if not allow_final_holdout:
            raise DataIsolationError(
                "Reading `data/MINDsmall/dev/` is strictly prohibited before Phase 4. "
                "Pass allow_final_holdout=True only for frozen E1/E2 evaluation."
            )
        return
    raise ValueError(f"Unknown MIND source: {source!r} (expected 'train' or 'dev')")


def load_sample_split(data_dir: Path | str) -> pd.DataFrame:
    """Load `data/MINDsmall/sample_split.csv` with string `impression_id`."""
    path = Path(data_dir) / "MINDsmall" / "sample_split.csv"
    df = pd.read_csv(path, dtype={"source": str, "split": str, "impression_id": str})
    return df


def load_news(
    data_dir: Path | str,
    *,
    source: str = "train",
    allow_final_holdout: bool = False,
) -> pd.DataFrame:
    """Load `news.tsv` using QUOTE_NONE and keep_default_na=False to prevent row corruption."""
    _assert_source_allowed(source, allow_final_holdout=allow_final_holdout)
    path = Path(data_dir) / "MINDsmall" / source / "news.tsv"
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=list(NEWS_COLUMNS),
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype=str,
    )
    return df


def format_news_text(title: str, abstract: str) -> str:
    """Exact plain-text rule matching `data/embedding/embedding_metadata.json` (ADR-0001)."""
    return f"{title.strip()} {abstract.strip()}".strip()


def parse_entities_json(raw: str) -> list[dict[str, object]]:
    """Parse MIND title_entities / abstract_entities JSON column safely."""
    if not raw or raw == "[]":
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON list for entity field, got {type(parsed).__name__}")
    return parsed


@dataclass(frozen=True)
class ImpressionRecord:
    """One parsed Impression row from `behaviors.tsv`."""

    source: str
    impression_id: str
    user_id: str
    time_str: str
    history: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    labels: tuple[int, ...]

    @property
    def impression_key(self) -> str:
        return f"{self.source}:{self.impression_id}"


def load_behaviors(
    data_dir: Path | str,
    *,
    impression_ids: Iterable[str] | None = None,
    source: str = "train",
    allow_final_holdout: bool = False,
) -> list[ImpressionRecord]:
    """Load `behaviors.tsv` records, optionally filtering to an exact set of impression IDs."""
    _assert_source_allowed(source, allow_final_holdout=allow_final_holdout)
    allowed_ids = set(impression_ids) if impression_ids is not None else None
    path = Path(data_dir) / "MINDsmall" / source / "behaviors.tsv"

    records: list[ImpressionRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 5:
                raise ValueError(f"Malformed behaviors.tsv row with {len(parts)} columns")
            imp_id, user_id, time_str, hist_raw, imps_raw = parts
            if allowed_ids is not None and imp_id not in allowed_ids:
                continue
            history = tuple(hist_raw.split()) if hist_raw else ()
            cand_ids: list[str] = []
            labels: list[int] = []
            for token in imps_raw.split():
                nid, lbl_str = token.rsplit("-", 1)
                cand_ids.append(nid)
                labels.append(int(lbl_str))
            records.append(
                ImpressionRecord(
                    source=source,
                    impression_id=imp_id,
                    user_id=user_id,
                    time_str=time_str,
                    history=history,
                    candidate_ids=tuple(cand_ids),
                    labels=tuple(labels),
                )
            )
    return records


def load_news_embeddings(data_dir: Path | str) -> tuple[dict[str, int], np.ndarray]:
    """Load precomputed 384-dim L2-normalized MiniLM embeddings and `news_id -> row` map."""
    emb_dir = Path(data_dir) / "embedding"
    index_df = pd.read_csv(
        emb_dir / "news_embedding_index.tsv",
        sep="\t",
        dtype={"row": int, "news_id": str, "text_sha256": str},
    )
    news_to_row = dict(zip(index_df["news_id"].tolist(), index_df["row"].tolist()))
    embeddings = np.load(emb_dir / "news_embedding.npy").astype(np.float32, copy=False)
    if embeddings.ndim != 2 or embeddings.shape[1] != NEWS_EMBEDDING_DIM:
        raise ValueError(
            f"Expected news_embedding.npy shape (N, {NEWS_EMBEDDING_DIM}), got {embeddings.shape}"
        )
    return news_to_row, embeddings


def load_vec_embeddings(
    vec_path: Path | str,
    *,
    expected_dim: int = ENTITY_EMBEDDING_DIM,
    allow_final_holdout: bool = False,
) -> dict[str, np.ndarray]:
    """Load MIND `.vec` TransE embeddings, stripping trailing tabs and verifying exact dimension."""
    path = Path(vec_path)
    if "MINDsmall/dev/" in path.as_posix() and not allow_final_holdout:
        raise DataIsolationError(
            "Reading `dev/*.vec` is blocked before Phase 4. Pass allow_final_holdout=True in Phase 4."
        )
    vectors: dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) != expected_dim + 1:
                raise ValueError(
                    f"{path}:{line_no} expected {expected_dim} floats after ID, "
                    f"got {len(parts) - 1}"
                )
            vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    return vectors
