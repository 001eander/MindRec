"""Tests for KG feature extraction, vocab fitting, history truncation, and unique-news collation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.dataset import (
    ImpressionDataset,
    NewsFeatureStore,
    UniqueNewsCollator,
    select_history_ids,
)
from src.data.kg_features import build_news_kg_features
from src.data.loaders import (
    QWEN3_NEWS_INSTRUCTION,
    ImpressionRecord,
    format_news_text_by_mode,
)


def _make_sample_news_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "news_id": "N1",
                "category": "sports",
                "subcategory": "football_nfl",
                "title": "Team Alpha wins big game",
                "abstract": "Quarterback leads victory",
                "url": "",
                "title_entities": json.dumps(
                    [
                        {"WikidataId": "Q1", "Confidence": 0.9},
                        {"WikidataId": "Q2", "Confidence": 0.4},
                    ]
                ),
                "abstract_entities": json.dumps([{"WikidataId": "Q3", "Confidence": 1.0}]),
            },
            {
                "news_id": "N2",
                "category": "news",
                "subcategory": "newsus",
                "title": "City Council votes",
                "abstract": "",
                "url": "",
                "title_entities": json.dumps([{"WikidataId": "Q_MISSING", "Confidence": 0.95}]),
                "abstract_entities": "[]",
            },
            {
                "news_id": "N3",
                "category": "tv",
                "subcategory": "tvnews",
                "title": "New drama premieres tonight",
                "abstract": "Actors discuss the pilot",
                "url": "",
                "title_entities": json.dumps(
                    [
                        {"WikidataId": "Q1", "Confidence": 0.8},
                        {"WikidataId": "Q_MISSING", "Confidence": 0.7},
                    ]
                ),
                "abstract_entities": "[]",
            },
        ]
    )


def test_kg_features_confidence_weighting_top_m_and_zero_mask() -> None:
    news_df = _make_sample_news_df()
    e1 = np.zeros(100, dtype=np.float32)
    e1[0] = 1.0
    e2 = np.zeros(100, dtype=np.float32)
    e2[1] = 1.0
    e3 = np.zeros(100, dtype=np.float32)
    e3[2] = 1.0
    entity_vecs = {"Q1": e1, "Q2": e2, "Q3": e3}

    kg = build_news_kg_features(news_df, entity_vecs, relation_top_m=2)

    # N1: weighted average is 0.9*e1 + 0.4*e2 + (0.5*1.0)*e3, then L2 normalized
    expected_raw = 0.9 * e1 + 0.4 * e2 + 0.5 * e3
    expected_norm = expected_raw / np.linalg.norm(expected_raw)
    assert kg.has_ent[0] == pytest.approx(1.0)
    assert np.allclose(kg.ent_vecs[0], expected_norm, atol=1e-6)
    # Top-2 entities for N1 prioritize title entities (Q1 conf 0.9, Q2 conf 0.4) over abstract (Q3)
    assert np.allclose(kg.top_ent_vecs[0, 0], e1)
    assert np.allclose(kg.top_ent_vecs[0, 1], e2)
    assert np.allclose(kg.top_ent_mask[0], [1.0, 1.0])

    # N2: entity Q_MISSING is absent from entity_vecs -> strict zero vector & mask,
    # YET wikidata_ids keeps Q_MISSING for exact discrete overlap!
    assert kg.has_ent[1] == pytest.approx(0.0)
    assert np.allclose(kg.ent_vecs[1], 0.0)
    assert np.allclose(kg.top_ent_vecs[1], 0.0)
    assert np.allclose(kg.top_ent_mask[1], [0.0, 0.0])
    assert "Q_MISSING" in kg.wikidata_ids[1]


def test_history_last5_takes_rightmost_before_filtering_and_preserves_duplicates() -> None:
    hist = ("N1", "N2", "N3", "N4", "N5", "N5", "UNKNOWN")
    known = {"N1", "N2", "N3", "N4", "N5"}

    # last5 slices [-5:] = (N3, N4, N5, N5, UNKNOWN) BEFORE filtering UNKNOWN; does NOT pull in N2
    selected_last5 = select_history_ids(hist, known, history_mode="last5")
    assert selected_last5 == ["N3", "N4", "N5", "N5"]

    # full keeps all known items in order including duplicates
    selected_full = select_history_ids(hist, known, history_mode="full")
    assert selected_full == ["N1", "N2", "N3", "N4", "N5", "N5"]

    # train_max_history_len slices rightmost N before filtering
    selected_cap = select_history_ids(hist, known, history_mode="full", max_history_len=3)
    assert selected_cap == ["N5", "N5"]


def test_news_store_fit_only_on_train_vocab_and_unique_collator_overlap() -> None:
    news_df = _make_sample_news_df()
    # Suppose only N1 and N2 appear in train -> "tv"/"tvnews" (N3) must map to UNK (0)!
    news_to_row = {"N1": 0, "N2": 1, "N3": 2}
    news_embs = np.eye(3, 384, dtype=np.float32)
    entity_vecs = {"Q1": np.ones(100, dtype=np.float32)}

    store = NewsFeatureStore.from_news_df(
        news_df=news_df,
        train_news_ids={"N1", "N2"},
        news_to_row=news_to_row,
        news_embeddings=news_embs,
        entity_vecs=entity_vecs,
        relation_top_m=2,
    )
    idx_n3 = store.news_id_to_idx["N3"]
    assert store.cat_ids[idx_n3] == 0  # UNK because N3 was excluded from train_news_ids
    assert store.subcat_ids[idx_n3] == 0

    # Verify title_len_mean and title_len_std are computed strictly from train_news_ids (N1, N2)
    expected_train_lens = np.asarray([np.log1p(5), np.log1p(3)], dtype=np.float32)
    assert store.preprocessor.title_len_mean == pytest.approx(
        float(expected_train_lens.mean()), abs=1e-6
    )
    assert store.preprocessor.title_len_std == pytest.approx(
        float(expected_train_lens.std()), abs=1e-6
    )

    # Validation: invalid train_max_negatives and missing candidate IDs must fail loudly
    with pytest.raises(ValueError):
        ImpressionDataset([], store, train_max_negatives=0)
    bad_rec = ImpressionRecord(
        "train", "99", "U9", "11/09/2019 9:00:00 AM", (), ("N_MISSING",), (1,)
    )
    with pytest.raises(KeyError):
        ImpressionDataset([bad_rec], store)

    records = [
        ImpressionRecord(
            "train", "1", "U1", "11/09/2019 9:00:00 AM", ("N1", "N2"), ("N3", "N2"), (1, 0)
        ),
        ImpressionRecord("train", "2", "U2", "11/09/2019 9:05:00 AM", (), ("N1", "N3"), (0, 1)),
    ]
    ds = ImpressionDataset(records, store, history_mode="full")
    collator = UniqueNewsCollator(store)
    batch = collator([ds[0], ds[1]])

    # Only 3 unique news across both impressions
    assert batch["unique_news_idx"].shape == (3,)
    # Impression 0: history=(N1, N2) has Q1, Q2, Q3, Q_MISSING; candidate N3 has Q1, Q_MISSING -> 2 exact overlaps!
    assert batch["exact_qid_feats"][0, 0, 0].item() == pytest.approx(np.log1p(2.0), abs=1e-5)
    assert batch["exact_qid_feats"][0, 0, 1].item() == pytest.approx(1.0, abs=1e-5)  # 2/2 ratio
    assert batch["exact_qid_feats"][0, 0, 2].item() == pytest.approx(1.0, abs=1e-5)  # in last5
    # Impression 1: empty history -> all overlap features strictly 0
    assert float(batch["exact_qid_feats"][1].abs().sum().item()) == 0.0


def test_format_news_text_by_mode_and_hard_negative_sampling() -> None:
    title_ents = json.dumps(
        [
            {"Label": "Tom Brady", "WikidataId": "Q313381", "Confidence": 0.99},
            {"Label": "Low Conf Entity", "WikidataId": "Q999", "Confidence": 0.4},
        ]
    )
    abs_ents = json.dumps(
        [
            {"Label": "tom brady", "WikidataId": "Q313381", "Confidence": 1.0},  # dup case-insens
            {"Label": "New England Patriots", "WikidataId": "Q193390", "Confidence": 0.95},
        ]
    )
    plain = format_news_text_by_mode("Brady throws 4 TDs", "Patriots win", text_format="plain")
    assert plain == "Brady throws 4 TDs Patriots win"

    structured = format_news_text_by_mode(
        "Brady throws 4 TDs",
        "Patriots win",
        category="sports",
        subcategory="football_nfl",
        title_entities_raw=title_ents,
        abstract_entities_raw=abs_ents,
        text_format="structured",
    )
    assert "Category: sports / football_nfl." in structured
    assert "Entities: Tom Brady, New England Patriots." in structured
    assert "Low Conf Entity" not in structured

    inst_struct = format_news_text_by_mode(
        "Brady throws 4 TDs",
        "Patriots win",
        category="sports",
        subcategory="football_nfl",
        title_entities_raw=title_ents,
        abstract_entities_raw=abs_ents,
        text_format="instruct_structured",
    )
    assert inst_struct.startswith(f"Instruct: {QWEN3_NEWS_INSTRUCTION}\nQuery: ")
    assert structured in inst_struct

    # Hard negative mining: pick highest cosine similarity negatives deterministically
    news_df = pd.DataFrame(
        [
            {
                "news_id": f"N{i}",
                "category": "sports",
                "subcategory": "football_nfl",
                "title": f"News {i}",
                "abstract": "",
                "url": "",
                "title_entities": "[]",
                "abstract_entities": "[]",
            }
            for i in range(6)
        ]
    )
    # History is N0 = [1, 0, ...]; Negatives: N2 (sim 0.95), N3 (sim 0.8), N4 (sim 0.1), N5 (sim 0.0)
    embs = np.zeros((6, 4), dtype=np.float32)
    embs[0] = [1.0, 0.0, 0.0, 0.0]
    embs[1] = [1.0, 0.0, 0.0, 0.0]  # positive
    embs[2] = [0.95, 0.31, 0.0, 0.0]  # hardest neg
    embs[3] = [0.80, 0.60, 0.0, 0.0]  # 2nd hardest neg
    embs[4] = [0.10, 0.99, 0.0, 0.0]
    embs[5] = [0.00, 1.00, 0.0, 0.0]
    store = NewsFeatureStore.from_news_df(
        news_df=news_df,
        train_news_ids=[f"N{i}" for i in range(6)],
        news_to_row={f"N{i}": i for i in range(6)},
        news_embeddings=embs,
    )
    rec = ImpressionRecord(
        "train",
        "10",
        "U1",
        "11/09/2019 9:00:00 AM",
        ("N0",),
        ("N1", "N2", "N3", "N4", "N5"),
        (1, 0, 0, 0, 0),
    )
    ds = ImpressionDataset(
        [rec], store, train_max_negatives=2, hard_negative_ratio=0.5, seed=20261208
    )
    sample = ds[0]
    assert "N1" in sample.candidate_ids  # positive preserved
    assert "N2" in sample.candidate_ids  # top-1 hard negative guaranteed
    assert len(sample.candidate_ids) == 3  # 1 pos + 1 hard neg + 1 rand neg
