"""Tests for development splits, Problem 3 nested subsets, loaders, and leakage guardrails."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import pytest

from src.data.loaders import (
    DataIsolationError,
    assert_split_allowed,
    load_behaviors,
    load_news,
    load_vec_embeddings,
)
from src.data.splits import build_development_splits, build_problem3_subsets, save_manifests

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
BASELINE_AUDIT_DIR = REPO_ROOT / "archive" / "baseline" / "audit"
BASELINE_SUBSETS_PATH = (
    REPO_ROOT / "archive" / "baseline" / "runs" / "full384" / "problem3_nested_subsets.csv.gz"
)


def _read_baseline_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [row["impression_id"] for row in csv.DictReader(f)]


@pytest.mark.slow
def test_development_splits_match_baseline_manifests_exactly() -> None:
    splits = build_development_splits(DATA_DIR)

    assert set(splits.keys()) == {"train", "val", "test"}

    expected_train = set(_read_baseline_ids(BASELINE_AUDIT_DIR / "train_manifest.csv"))
    expected_val = set(_read_baseline_ids(BASELINE_AUDIT_DIR / "validation_manifest.csv"))
    expected_test = set(_read_baseline_ids(BASELINE_AUDIT_DIR / "late_holdout_manifest.csv"))

    assert set(splits["train"]["impression_id"]) == expected_train
    assert set(splits["val"]["impression_id"]) == expected_val
    assert set(splits["test"]["impression_id"]) == expected_test
    assert len(splits["train"]) == 19321
    assert len(splits["val"]) == 6327
    assert len(splits["test"]) == 6049


@pytest.mark.slow
def test_problem3_nested_subsets_match_baseline_and_are_strictly_nested() -> None:
    splits = build_development_splits(DATA_DIR)
    train_ids = splits["train"]["impression_id"].tolist()

    subsets = build_problem3_subsets(
        train_ids,
        fractions=(0.15, 0.35, 1.0),
        seeds=(20261208, 20261209, 20261210),
    )

    expected: dict[tuple[int, float], set[str]] = {}
    with gzip.open(BASELINE_SUBSETS_PATH, "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["subset_seed"]), float(row["fraction"]))
            expected.setdefault(key, set()).add(row["impression_id"])

    assert set(subsets.keys()) == set(expected.keys())
    for seed in (20261208, 20261209, 20261210):
        s15 = subsets[(seed, 0.15)]
        s35 = subsets[(seed, 0.35)]
        s100 = subsets[(seed, 1.0)]
        assert s15 < s35 < s100
        assert len(s15) == 2898
        assert len(s35) == 6762
        assert len(s100) == 19321
        assert s15 == expected[(seed, 0.15)]
        assert s35 == expected[(seed, 0.35)]
        assert s100 == expected[(seed, 1.0)]


def test_data_isolation_guardrails_block_test_and_final_holdouts() -> None:
    assert_split_allowed("train")
    assert_split_allowed("val")

    with pytest.raises(DataIsolationError):
        assert_split_allowed("test")
    assert_split_allowed("test", allow_test=True)

    for split_name in ("E1", "E2"):
        with pytest.raises(DataIsolationError):
            assert_split_allowed(split_name)
        with pytest.raises(DataIsolationError):
            assert_split_allowed(split_name, allow_test=True)
        assert_split_allowed(split_name, allow_final_holdout=True)

    with pytest.raises(DataIsolationError):
        load_news(DATA_DIR, source="dev")
    with pytest.raises(DataIsolationError):
        load_behaviors(DATA_DIR, impression_ids={"1"}, source="dev")
    with pytest.raises(DataIsolationError):
        load_vec_embeddings(DATA_DIR / "MINDsmall" / "dev" / "entity_embedding.vec")


@pytest.mark.slow
def test_save_manifests_writes_all_files(tmp_path: Path) -> None:
    written = save_manifests(DATA_DIR, tmp_path)
    assert set(written.keys()) == {"train", "val", "test", "problem3_subsets"}
    for path in written.values():
        assert path.exists() and path.stat().st_size > 0


@pytest.mark.slow
def test_news_loader_quote_none_and_vec_exact_100_dims() -> None:
    news_df = load_news(DATA_DIR, source="train")
    assert len(news_df) == 51282
    assert list(news_df.columns) == [
        "news_id",
        "category",
        "subcategory",
        "title",
        "abstract",
        "url",
        "title_entities",
        "abstract_entities",
    ]
    assert not news_df["abstract"].isna().any()

    rel_vecs = load_vec_embeddings(DATA_DIR / "MINDsmall" / "train" / "relation_embedding.vec")
    assert len(rel_vecs) == 1091
    for vec in list(rel_vecs.values())[:20]:
        assert vec.shape == (100,)

    ent_vecs = load_vec_embeddings(DATA_DIR / "MINDsmall" / "train" / "entity_embedding.vec")
    assert len(ent_vecs) == 26904
    for vec in list(ent_vecs.values())[:20]:
        assert vec.shape == (100,)
