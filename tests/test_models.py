"""Tests for text encoders (incl. ADR-0001 parity), fusion, attention, KG matcher, and ranker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import ExperimentConfig
from src.data.loaders import format_news_text, load_news, load_news_embeddings
from src.models.kg_matcher import KGMatcher
from src.models.news_fusion import NewsFusion
from src.models.ranker import NewsRanker, RankerConfig, compute_ranking_loss
from src.models.reader_encoder import ReaderEncoder
from src.models.text_encoder import (
    MINILM_MODEL_NAME,
    MINILM_REVISION,
    TextEncoder,
    compute_minilm_lora_param_count,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


@pytest.mark.slow
def test_lora_minilm_rank_zero_matches_precomputed_news_embeddings() -> None:
    news_df = load_news(DATA_DIR, source="train").head(6)
    news_to_row, pre_embs = load_news_embeddings(DATA_DIR)
    texts = [
        format_news_text(t, a) for t, a in zip(news_df["title"], news_df["abstract"], strict=True)
    ]
    expected = torch.from_numpy(
        np.stack([pre_embs[nid] for nid in [news_to_row[n] for n in news_df["news_id"]]], axis=0)
    )

    enc = TextEncoder(
        backbone="lora_minilm",
        lora_rank=0,
        model_name_or_path=MINILM_MODEL_NAME,
        model_revision=MINILM_REVISION,
        local_files_only=True,
    )
    enc.eval()
    with torch.no_grad():
        actual = enc.encode_texts(texts, device=torch.device("cpu"))

    cos_sim = (actual * expected).sum(dim=-1)
    assert float(cos_sim.min().item()) > 0.99999
    assert float((actual - expected).abs().max().item()) < 5e-4


@pytest.mark.slow
def test_adapter_minilm_parameter_count_matches_live_lora_minilm() -> None:
    for rank in (4, 8):
        lora_enc = TextEncoder(
            backbone="lora_minilm",
            lora_rank=rank,
            model_name_or_path=MINILM_MODEL_NAME,
            model_revision=MINILM_REVISION,
            local_files_only=True,
        )
        lora_params = sum(p.numel() for p in lora_enc.parameters() if p.requires_grad)
        assert lora_params == compute_minilm_lora_param_count(rank)
        adapter_enc = TextEncoder(backbone="adapter_minilm", lora_rank=rank)
        adapter_params = sum(p.numel() for p in adapter_enc.parameters() if p.requires_grad)
        assert adapter_params == lora_params


def test_news_fusion_and_kg_matcher_strict_zero_when_has_ent_is_zero() -> None:
    torch.manual_seed(0)
    fusion = NewsFusion(
        text_dim=384,
        d_model=64,
        num_categories=18,
        num_subcategories=265,
        use_subcat=True,
        use_entity=True,
    )
    fusion.eval()

    e_text = torch.randn(4, 384)
    cat_ids = torch.tensor([1, 2, 3, 4])
    subcat_ids = torch.tensor([5, 6, 7, 8])
    title_len = torch.randn(4)
    has_ent = torch.tensor([1.0, 0.0, 1.0, 0.0])

    ent_a = torch.randn(4, 100)
    ent_b = ent_a.clone()
    ent_b[1] = torch.randn(100) * 100.0
    ent_b[3] = torch.randn(100) * -100.0

    with torch.no_grad():
        out_a = fusion(e_text, cat_ids, subcat_ids, title_len, ent_a, has_ent)
        out_b = fusion(e_text, cat_ids, subcat_ids, title_len, ent_b, has_ent)

    assert torch.allclose(out_a[1], out_b[1], atol=0.0)
    assert torch.allclose(out_a[3], out_b[3], atol=0.0)


def test_news_fusion_balanced_initial_scales() -> None:
    torch.manual_seed(0)
    fusion = NewsFusion(
        text_dim=384,
        d_model=256,
        num_categories=18,
        num_subcategories=265,
        use_subcat=True,
        use_entity=True,
    )
    unit_text = torch.nn.functional.normalize(torch.randn(32, 384), dim=-1)
    text_rms = float(fusion.text_proj(unit_text).pow(2).mean().sqrt().item())
    cat_rms = float(fusion.cat_emb.weight.pow(2).mean().sqrt().item())
    assert fusion.subcat_emb is not None
    subcat_rms = float(fusion.subcat_emb.weight.pow(2).mean().sqrt().item())
    title_rms = float(fusion.title_len_proj.weight.pow(2).mean().sqrt().item())
    assert text_rms > cat_rms
    assert text_rms > subcat_rms
    assert text_rms > title_rms
    assert cat_rms < 0.05
    assert subcat_rms < 0.05
    assert title_rms < 0.05

    # KGMatcher strict zero when candidate or history has no entities
    rel_mat = torch.randn(16, 100)
    matcher = KGMatcher(
        use_entity=True,
        use_relation=True,
        relation_matrix=rel_mat,
        relation_proj_dim=8,
    )
    matcher.eval()
    B, L, K, M, D = 2, 3, 2, 2, 100
    hist_ent = torch.randn(B, L, D)
    cand_ent = torch.randn(B, K, D)
    hist_has = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    cand_has = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    hist_mask = torch.tensor([[True, True, False], [True, False, False]])
    exact_qid = torch.zeros(B, K, 3)

    hist_top = torch.randn(B, L, M, D)
    hist_top_mask = torch.tensor(
        [[[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]
    )
    cand_top = torch.randn(B, K, M, D)
    cand_top_mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]]])

    with torch.no_grad():
        kg_scores = matcher(
            hist_ent=hist_ent,
            hist_has_ent=hist_has,
            hist_mask=hist_mask,
            cand_ent=cand_ent,
            cand_has_ent=cand_has,
            exact_qid_feats=exact_qid,
            hist_top_ent=hist_top,
            hist_top_mask=hist_top_mask,
            cand_top_ent=cand_top,
            cand_top_mask=cand_top_mask,
        )
    # Candidate (0, 1) has cand_has=0 -> zero contribution; Impression 1 has all hist_has=0 -> zero
    assert kg_scores[0, 1].item() == 0.0
    assert kg_scores[1, 0].item() == 0.0
    assert kg_scores[1, 1].item() == 0.0

    # Relation buffers must be non-persistent so Phase 4 dev/relation_embedding.vec isn't overwritten
    state_keys = set(matcher.state_dict().keys())
    assert "rel_mat" not in state_keys
    assert "rel_norm" not in state_keys
    assert "rel_sq" not in state_keys

    # Identical-entity zero displacement must be masked out of 1-hop TransE relation branch
    rel_only = KGMatcher(
        use_entity=False, use_relation=True, relation_matrix=rel_mat, relation_proj_dim=8
    )
    rel_only.eval()
    same_ent = torch.ones(1, 1, 1, 100)
    same_mask = torch.ones(1, 1, 1)
    with torch.no_grad():
        rel_same = rel_only(
            hist_ent=torch.ones(1, 1, 100),
            hist_has_ent=torch.ones(1, 1),
            hist_mask=torch.ones(1, 1, dtype=torch.bool),
            cand_ent=torch.ones(1, 1, 100),
            cand_has_ent=torch.ones(1, 1),
            exact_qid_feats=torch.zeros(1, 1, 3),
            hist_top_ent=same_ent,
            hist_top_mask=same_mask,
            cand_top_ent=same_ent,
            cand_top_mask=same_mask,
        )
    assert rel_same.item() == 0.0


def test_reader_encoder_empty_history_outputs_zero_without_nan() -> None:
    for agg in (
        "mean",
        "target_attention",
        "residual_target_attention",
        "recency_residual_target_attention",
    ):
        enc = ReaderEncoder(d_model=64, history_agg=agg, num_heads=4)
        hist = torch.randn(2, 4, 64, requires_grad=True)
        cand = torch.randn(2, 3, 64, requires_grad=True)
        mask = torch.tensor([[True, True, False, False], [False, False, False, False]])
        out = enc(hist, mask, cand)
        assert out.shape == (2, 3, 64)
        assert torch.isfinite(out).all()
        assert torch.allclose(out[1], torch.zeros_like(out[1]), atol=0.0)
        out.sum().backward()
        for p in enc.parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()


def test_residual_and_recency_target_attention_param_budget_and_long_seq() -> None:
    res_enc = ReaderEncoder(d_model=512, history_agg="residual_target_attention")
    rec_enc = ReaderEncoder(d_model=512, history_agg="recency_residual_target_attention")
    assert sum(p.numel() for p in res_enc.parameters()) == 2
    assert sum(p.numel() for p in rec_enc.parameters()) == 3

    # Long history (>256) in bf16 must remain finite and emphasize rightmost (most recent) item
    hist_len = 300
    hist = torch.zeros(1, hist_len, 16, dtype=torch.bfloat16)
    hist[0, 0, 0] = 1.0  # oldest item along dim 0
    hist[0, hist_len - 1, 1] = 1.0  # newest item along dim 1
    cand = torch.ones(1, 1, 16, dtype=torch.bfloat16)
    mask = torch.ones(1, hist_len, dtype=torch.bool)

    out = rec_enc(hist, mask, cand)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert float(out[0, 0, 1].item()) > float(out[0, 0, 0].item())


def test_frozen_precomputed_backbone_supports_1024d_and_d512() -> None:
    cfg = RankerConfig(
        scorer_type="neural_biencoder",
        backbone="frozen_precomputed",
        precomputed_dim=1024,
        d_model=512,
        history_agg="residual_target_attention",
        use_entity=True,
        num_categories=18,
        num_subcategories=265,
    )
    model = NewsRanker(cfg)
    assert model.text_encoder.output_dim == 1024
    assert model.text_encoder.hf_model is None

    U, B, L, K = 6, 2, 3, 4
    scores = model.forward_from_unique_features(
        text_embs=torch.nn.functional.normalize(torch.randn(U, 1024), dim=-1),
        cat_ids=torch.randint(0, 18, (U,)),
        subcat_ids=torch.randint(0, 265, (U,)),
        title_log_len_std=torch.randn(U),
        ent_vecs=torch.nn.functional.normalize(torch.randn(U, 100), dim=-1),
        has_ent=torch.ones(U),
        top_ent_vecs=torch.randn(U, 2, 100),
        top_ent_mask=torch.ones(U, 2),
        history_local_idx=torch.randint(0, U, (B, L)),
        history_mask=torch.tensor([[True, True, False], [False, False, False]]),
        cand_local_idx=torch.randint(0, U, (B, K)),
        exact_qid_feats=torch.zeros(B, K, 3),
    )
    assert scores.shape == (B, K)
    assert torch.isfinite(scores).all()

    # Verify LP-FT head state compatibility between frozen_precomputed and lora_llm heads
    head_state = {k: v for k, v in model.state_dict().items() if not k.startswith("text_encoder.")}
    assert len(head_state) > 0
    model_copy = NewsRanker(cfg)
    incompat = model_copy.load_state_dict(head_state, strict=False)
    assert incompat.unexpected_keys == []
    assert all(k.startswith("text_encoder.") for k in incompat.missing_keys)


@pytest.mark.slow
def test_top_k_lora_and_grad_cache_exact_gradient_parity() -> None:
    from src.data.dataset import NewsFeatureStore
    from src.train import _backward_grad_cache_batch, _forward_batch

    torch.manual_seed(42)
    cfg = RankerConfig(
        scorer_type="neural_biencoder",
        backbone="lora_minilm",
        lora_rank=4,
        lora_dropout=0.05,
        lora_top_k_layers=2,
        model_name_or_path=MINILM_MODEL_NAME,
        model_revision=MINILM_REVISION,
        max_seq_length=32,
        local_files_only=True,
        gradient_checkpointing=True,
        d_model=64,
        history_agg="residual_target_attention",
        use_entity=False,
        num_categories=4,
        num_subcategories=4,
    )
    model_std = NewsRanker(cfg)
    model_gc = NewsRanker(cfg)
    model_gc.load_state_dict(model_std.state_dict())

    # Verify only top-2 layers (indices 4 and 5 out of 6) carry trainable LoRA weights
    trainable_backbone_names = [
        name for name, p in model_std.text_encoder.named_parameters() if p.requires_grad
    ]
    assert len(trainable_backbone_names) > 0
    assert all((".layer.4." in name or ".layer.5." in name) for name in trainable_backbone_names)

    import pandas as pd

    news_df = pd.DataFrame(
        [
            {
                "news_id": f"N{i}",
                "category": "news",
                "subcategory": "newsus",
                "title": f"Breaking news story number {i} about politics and sports",
                "abstract": f"Detailed abstract for article {i}",
                "url": "",
                "title_entities": "[]",
                "abstract_entities": "[]",
            }
            for i in range(5)
        ]
    )
    store = NewsFeatureStore.from_news_df(
        news_df=news_df,
        train_news_ids=[f"N{i}" for i in range(5)],
        news_to_row={f"N{i}": i for i in range(5)},
        news_embeddings=np.zeros((5, 384), dtype=np.float32),
    )
    batch = {
        "unique_news_idx": torch.arange(5, dtype=torch.long),
        "history_local_idx": torch.tensor([[0, 1], [2, 0]], dtype=torch.long),
        "history_mask": torch.tensor([[True, True], [True, False]], dtype=torch.bool),
        "cand_local_idx": torch.tensor([[2, 3, 4], [1, 3, 4]], dtype=torch.long),
        "cand_mask": torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool),
        "labels": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32),
        "exact_qid_feats": torch.zeros((2, 3, 3), dtype=torch.float32),
    }

    device = torch.device("cpu")
    model_std.train()
    model_gc.train()

    # Run standard forward/backward with chunk size 2 (matching GradCache chunking + RNG seed)
    torch.manual_seed(1234)
    scores_std = _forward_batch(model_std, batch, store, device=device, encode_micro_batch_size=2)
    loss_std = compute_ranking_loss(
        scores_std, batch["labels"], batch["cand_mask"], loss_type="listwise"
    )
    loss_std.backward()

    torch.manual_seed(1234)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    loss_gc = _backward_grad_cache_batch(
        model_gc,
        batch,
        store,
        device=device,
        amp_dtype=torch.float32,
        use_amp=False,
        loss_type="listwise",
        grad_accum_steps=1,
        chunk_size=2,
        scaler=scaler,
    )

    assert loss_gc == pytest.approx(float(loss_std.item()), abs=1e-5)
    for (name, p_std), (_, p_gc) in zip(
        model_std.named_parameters(), model_gc.named_parameters(), strict=True
    ):
        if not p_std.requires_grad:
            continue
        assert p_std.grad is not None, f"Missing std grad for {name}"
        assert p_gc.grad is not None, f"Missing GradCache grad for {name}"
        assert torch.allclose(p_std.grad, p_gc.grad, atol=1e-5, rtol=1e-4), (
            f"Grad mismatch on {name}: max diff {(p_std.grad - p_gc.grad).abs().max().item()}"
        )


def test_config_rejects_unknown_keys_and_invalid_linear_combinations() -> None:
    with pytest.raises(ValueError, match="Unknown top-level config keys"):
        ExperimentConfig.from_dict({"lora_rank": 8})
    with pytest.raises(ValueError, match="Unknown model config keys"):
        RankerConfig.from_dict({"weight_decay": 0.01})
    with pytest.raises(ValueError, match="linear_interaction"):
        NewsRanker(
            RankerConfig(scorer_type="linear_interaction", history_agg="mean", use_entity=True)
        )


def test_ranker_forward_backward_and_multi_positive_listwise_loss() -> None:
    rel_mat = torch.randn(12, 100)
    B, L, K = 2, 4, 5
    U = 7
    pre_embs = torch.randn(U, 384)
    pre_embs = torch.nn.functional.normalize(pre_embs, dim=-1)
    cat_ids = torch.randint(0, 18, (U,))
    subcat_ids = torch.randint(0, 265, (U,))
    title_len = torch.randn(U)
    ent_vecs = torch.nn.functional.normalize(torch.randn(U, 100), dim=-1)
    has_ent = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    top_ent = torch.randn(U, 2, 100)
    top_mask = torch.ones(U, 2)
    top_mask[2] = 0.0
    top_mask[4] = 0.0

    hist_local = torch.randint(0, U, (B, L))
    hist_mask = torch.tensor([[True, True, True, False], [False, False, False, False]])
    cand_local = torch.randint(0, U, (B, K))
    cand_mask = torch.tensor([[True, True, True, True, True], [True, True, False, False, False]])
    labels = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    exact_qid = torch.rand(B, K, 3)

    for scorer_type, loss_type, use_rel in (
        ("linear_interaction", "bce", False),
        ("linear_interaction", "listwise", False),
        ("neural_biencoder", "listwise", True),
    ):
        cfg = RankerConfig(
            scorer_type=scorer_type,
            backbone="frozen_minilm",
            d_model=64,
            num_heads=4,
            history_agg="mean" if scorer_type == "linear_interaction" else "target_attention",
            use_subcat=scorer_type == "neural_biencoder",
            use_entity=scorer_type == "neural_biencoder",
            use_relation=use_rel,
            num_categories=18,
            num_subcategories=265,
        )
        model = NewsRanker(cfg, relation_matrix=rel_mat if use_rel else None)
        scores = model.forward_from_unique_features(
            text_embs=pre_embs,
            cat_ids=cat_ids,
            subcat_ids=subcat_ids,
            title_log_len_std=title_len,
            ent_vecs=ent_vecs,
            has_ent=has_ent,
            top_ent_vecs=top_ent,
            top_ent_mask=top_mask,
            history_local_idx=hist_local,
            history_mask=hist_mask,
            cand_local_idx=cand_local,
            exact_qid_feats=exact_qid,
        )
        assert scores.shape == (B, K)
        loss = compute_ranking_loss(scores, labels, cand_mask, loss_type=loss_type)
        assert torch.isfinite(loss)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
