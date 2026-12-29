"""Unified NewsRanker (`linear_interaction` & `neural_biencoder`) and ranking losses."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.models.kg_matcher import KGMatcher
from src.models.news_fusion import NewsFusion
from src.models.reader_encoder import ReaderEncoder
from src.models.text_encoder import MINILM_MODEL_NAME, MINILM_REVISION, TextEncoder


@dataclass
class RankerConfig:
    """Configuration switches controlling every M0-M7 ablation from one schema."""

    scorer_type: str = "neural_biencoder"  # linear_interaction | neural_biencoder
    backbone: str = "frozen_minilm"  # frozen_minilm | frozen_precomputed | adapter_minilm | lora_minilm | lora_llm
    precomputed_dim: int = 384
    lora_rank: int = 0
    lora_dropout: float = 0.05
    lora_top_k_layers: int | None = None
    lora_target_modules: list[str] | None = None
    model_name_or_path: str = MINILM_MODEL_NAME
    model_revision: str | None = MINILM_REVISION
    max_seq_length: int = 256
    local_files_only: bool = True
    gradient_checkpointing: bool = False

    d_model: int = 256
    num_heads: int = 4
    dropout: float = 0.1
    history_agg: str = "target_attention"  # mean | target_attention | residual_target_attention | recency_residual_target_attention

    use_subcat: bool = False
    use_entity: bool = False
    use_relation: bool = False
    relation_top_m: int = 2
    relation_proj_dim: int = 16
    relation_max_hist: int = 8

    num_categories: int = 18
    num_subcategories: int = 265

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RankerConfig:
        unknown = sorted(k for k in data if k not in cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown model config keys: {unknown}")
        return cls(**data)


def compute_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    cand_mask: torch.Tensor,
    *,
    loss_type: str = "listwise",
) -> torch.Tensor:
    """Compute BCE or ADR-0002 full-impression multi-positive soft-target Cross-Entropy in fp32."""
    scores_f = scores.float()
    labels_f = labels.float()
    mask_f = cand_mask.float()

    if loss_type == "bce":
        per_cand = F.binary_cross_entropy_with_logits(scores_f, labels_f, reduction="none")
        denom = mask_f.sum().clamp(min=1.0)
        return (per_cand * mask_f).sum() / denom

    if loss_type == "listwise":
        masked_scores = scores_f.masked_fill(~cand_mask, -1e9)
        log_probs = F.log_softmax(masked_scores, dim=-1)
        pos_counts = (labels_f * mask_f).sum(dim=-1)  # (B,)
        valid_imp = pos_counts > 0.0
        if not valid_imp.any():
            return scores_f.sum() * 0.0
        target_dist = (labels_f * mask_f) / pos_counts.clamp(min=1.0).unsqueeze(-1)
        # Zero out masked entries before multiply so -1e9 * 0 never produces NaN
        safe_log_probs = log_probs.masked_fill(~cand_mask, 0.0)
        per_imp = -(target_dist * safe_log_probs).sum(dim=-1)
        return per_imp[valid_imp].mean()

    raise ValueError(f"Unsupported loss_type: {loss_type!r}")


class NewsRanker(nn.Module):
    """Unified modular ranking model supporting both linear baseline (M0/M1) and neural stack (M2-M7)."""

    def __init__(
        self,
        config: RankerConfig,
        *,
        relation_matrix: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if config.scorer_type not in {"linear_interaction", "neural_biencoder"}:
            raise ValueError(f"Unsupported scorer_type: {config.scorer_type!r}")
        self.config = config

        self.text_encoder = TextEncoder(
            backbone=config.backbone,
            precomputed_dim=config.precomputed_dim,
            lora_rank=config.lora_rank,
            lora_dropout=config.lora_dropout,
            lora_top_k_layers=config.lora_top_k_layers,
            lora_target_modules=config.lora_target_modules,
            adapter_dropout=config.lora_dropout,
            model_name_or_path=config.model_name_or_path,
            model_revision=config.model_revision,
            max_seq_length=config.max_seq_length,
            local_files_only=config.local_files_only,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        text_dim = self.text_encoder.output_dim

        self.linear_head: nn.Linear | None = None
        self.news_fusion: NewsFusion | None = None
        self.reader_encoder: ReaderEncoder | None = None
        self.content_head: nn.Sequential | None = None
        self.kg_matcher: KGMatcher | None = None

        if config.scorer_type == "linear_interaction":
            if config.use_subcat or config.use_entity or config.use_relation:
                raise ValueError(
                    "scorer_type='linear_interaction' reproduces Problem 1 baseline and does not "
                    "support use_subcat/use_entity/use_relation; switch to 'neural_biencoder'."
                )
            if config.history_agg != "mean":
                raise ValueError("scorer_type='linear_interaction' requires history_agg='mean'.")
            # Exact baseline feature space: [e, h * e, onehot(cat), title_log_len_std]
            linear_in = 2 * text_dim + config.num_categories + 1
            self.linear_head = nn.Linear(linear_in, 1)
            self.register_buffer("linear_mean", torch.zeros(linear_in, dtype=torch.float32))
            self.register_buffer("linear_std", torch.ones(linear_in, dtype=torch.float32))
        else:
            self.news_fusion = NewsFusion(
                text_dim=text_dim,
                d_model=config.d_model,
                num_categories=config.num_categories,
                num_subcategories=config.num_subcategories,
                use_subcat=config.use_subcat,
                use_entity=config.use_entity,
                dropout=config.dropout,
            )
            self.reader_encoder = ReaderEncoder(
                d_model=config.d_model,
                history_agg=config.history_agg,
                num_heads=config.num_heads,
                dropout=config.dropout,
            )
            hidden_mid = max(32, config.d_model // 2)
            self.content_head = nn.Sequential(
                nn.Linear(config.d_model, hidden_mid),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(hidden_mid, 1),
            )
            if config.use_entity or config.use_relation:
                self.kg_matcher = KGMatcher(
                    use_entity=config.use_entity,
                    use_relation=config.use_relation,
                    relation_matrix=relation_matrix,
                    relation_proj_dim=config.relation_proj_dim,
                    relation_max_hist=config.relation_max_hist,
                )

    def set_linear_scaler(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Install training-only per-column feature moments for `linear_interaction` parity."""
        if self.config.scorer_type != "linear_interaction":
            raise ValueError("set_linear_scaler is only valid for scorer_type='linear_interaction'")
        safe_std = torch.where(std > 1e-8, std, torch.ones_like(std))
        lin_mean: torch.Tensor = self.linear_mean  # type: ignore[assignment]
        lin_std: torch.Tensor = self.linear_std  # type: ignore[assignment]
        lin_mean.copy_(mean.to(device=lin_mean.device, dtype=lin_mean.dtype))
        lin_std.copy_(safe_std.to(device=lin_std.device, dtype=lin_std.dtype))

    def build_linear_features(
        self,
        *,
        text_embs: torch.Tensor,
        cat_ids: torch.Tensor,
        title_log_len_std: torch.Tensor,
        history_local_idx: torch.Tensor,
        history_mask: torch.Tensor,
        cand_local_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Construct unstandardized baseline feature tensor `[e, h * e, onehot(cat), title_len]`."""
        hist_e = text_embs[history_local_idx]  # (B, L, D)
        mask_f = history_mask.unsqueeze(-1).to(hist_e.dtype)
        hist_sum = (hist_e * mask_f).sum(dim=1)
        hist_cnt = mask_f.sum(dim=1).clamp(min=1.0)
        hist_mean = hist_sum / hist_cnt
        has_hist = history_mask.any(dim=1).unsqueeze(-1).to(hist_e.dtype)
        h_norm = F.normalize(hist_mean, p=2, dim=-1) * has_hist  # (B, D)

        cand_e = text_embs[cand_local_idx]  # (B, K, D)
        h_exp = h_norm.unsqueeze(1).expand_as(cand_e)
        interaction = cand_e * h_exp

        cand_cat = F.one_hot(cat_ids[cand_local_idx], num_classes=self.config.num_categories).to(
            cand_e.dtype
        )
        cand_len = title_log_len_std[cand_local_idx].unsqueeze(-1).to(cand_e.dtype)
        return torch.cat([cand_e, interaction, cand_cat, cand_len], dim=-1)

    def forward_from_unique_features(
        self,
        *,
        text_embs: torch.Tensor,
        cat_ids: torch.Tensor,
        subcat_ids: torch.Tensor,
        title_log_len_std: torch.Tensor,
        ent_vecs: torch.Tensor,
        has_ent: torch.Tensor,
        top_ent_vecs: torch.Tensor,
        top_ent_mask: torch.Tensor,
        history_local_idx: torch.Tensor,
        history_mask: torch.Tensor,
        cand_local_idx: torch.Tensor,
        exact_qid_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Score a batch from already-computed unique-news text embeddings `(U, text_dim)`."""
        if not self.text_encoder.uses_raw_text:
            text_embs = self.text_encoder.forward_precomputed(text_embs)

        if self.config.scorer_type == "linear_interaction":
            assert self.linear_head is not None
            feats = self.build_linear_features(
                text_embs=text_embs,
                cat_ids=cat_ids,
                title_log_len_std=title_log_len_std,
                history_local_idx=history_local_idx,
                history_mask=history_mask,
                cand_local_idx=cand_local_idx,
            )
            lin_mean: torch.Tensor = self.linear_mean  # type: ignore[assignment]
            lin_std: torch.Tensor = self.linear_std  # type: ignore[assignment]
            feats_std = (feats - lin_mean.to(feats.dtype)) / lin_std.to(feats.dtype)
            linear_out: torch.Tensor = self.linear_head(feats_std).squeeze(-1)
            return linear_out

        assert (
            self.news_fusion is not None
            and self.reader_encoder is not None
            and self.content_head is not None
        )
        e_news = self.news_fusion(
            e_text=text_embs,
            cat_ids=cat_ids,
            subcat_ids=subcat_ids,
            title_log_len_std=title_log_len_std,
            ent_vecs=ent_vecs,
            has_ent=has_ent,
        )
        hist_news = e_news[history_local_idx]  # (B, L, d_model)
        cand_news = e_news[cand_local_idx]  # (B, K, d_model)

        reader_repr = self.reader_encoder(hist_news, history_mask, cand_news)  # (B, K, d_model)
        match_score = (reader_repr * cand_news).sum(dim=-1) / math.sqrt(self.config.d_model)
        content_score = self.content_head(cand_news).squeeze(-1)
        scores: torch.Tensor = match_score + content_score

        if self.kg_matcher is not None:
            kg_score: torch.Tensor = self.kg_matcher(
                hist_ent=ent_vecs[history_local_idx],
                hist_has_ent=has_ent[history_local_idx],
                hist_mask=history_mask,
                cand_ent=ent_vecs[cand_local_idx],
                cand_has_ent=has_ent[cand_local_idx],
                exact_qid_feats=exact_qid_feats,
                hist_top_ent=top_ent_vecs[history_local_idx],
                hist_top_mask=top_ent_mask[history_local_idx],
                cand_top_ent=top_ent_vecs[cand_local_idx],
                cand_top_mask=top_ent_mask[cand_local_idx],
            )
            scores = scores + kg_score

        return scores

    def parameter_groups(
        self,
        *,
        lr_backbone: float,
        lr_head: float,
        weight_decay: float,
    ) -> list[dict[str, Any]]:
        """Build differential-LR AdamW parameter groups applying weight_decay only to non-bias/LN."""
        backbone_ids = {id(p) for p in self.text_encoder.backbone_parameters()}
        groups: dict[tuple[str, bool], list[nn.Parameter]] = {
            ("backbone", True): [],
            ("backbone", False): [],
            ("head", True): [],
            ("head", False): [],
        }
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            bucket = "backbone" if id(param) in backbone_ids else "head"
            no_decay = (
                param.ndim <= 1
                or name.endswith(".bias")
                or "norm" in name.lower()
                or "layernorm" in name.lower()
            )
            groups[(bucket, not no_decay)].append(param)

        result: list[dict[str, Any]] = []
        for (bucket, apply_wd), params in groups.items():
            if not params:
                continue
            result.append(
                {
                    "params": params,
                    "lr": lr_backbone if bucket == "backbone" else lr_head,
                    "weight_decay": weight_decay if apply_wd else 0.0,
                }
            )
        return result

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
