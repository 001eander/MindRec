"""Reader history encoders: mean, multi-head Target Attention, and zero-projection residual Target Attention."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

SUPPORTED_HISTORY_AGGS: frozenset[str] = frozenset(
    {"mean", "target_attention", "residual_target_attention", "recency_residual_target_attention"}
)


class ReaderEncoder(nn.Module):
    """Aggregate Reading History representations into candidate-aligned reader representations."""

    def __init__(
        self,
        *,
        d_model: int = 256,
        history_agg: str = "target_attention",
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if history_agg not in SUPPORTED_HISTORY_AGGS:
            raise ValueError(f"Unsupported history_agg: {history_agg!r}")
        if history_agg == "target_attention" and d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.history_agg = history_agg
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj: nn.Linear | None = None
        self.k_proj: nn.Linear | None = None
        self.v_proj: nn.Linear | None = None
        self.out_proj: nn.Linear | None = None
        self.attn_dropout: nn.Dropout | None = None
        self.gamma: nn.Parameter | None = None
        self.log_tau: nn.Parameter | None = None
        self.raw_recency_decay: nn.Parameter | None = None

        if history_agg == "target_attention":
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            self.attn_dropout = nn.Dropout(dropout)
        elif history_agg in {"residual_target_attention", "recency_residual_target_attention"}:
            # Only 2 scalar parameters (gamma, log_tau), plus 1 recency scalar if enabled
            self.gamma = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
            self.log_tau = nn.Parameter(torch.tensor(math.log(0.2), dtype=torch.float32))
            if history_agg == "recency_residual_target_attention":
                # softplus(-3.0) ~= 0.0486 (half-life ~14 articles)
                self.raw_recency_decay = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))

    def forward(
        self,
        hist_embs: torch.Tensor,
        history_mask: torch.Tensor,
        cand_embs: torch.Tensor,
    ) -> torch.Tensor:
        """Return reader representations `(B, K, d_model)`, strictly zero when history is empty."""
        bsz, hist_len, dim = hist_embs.shape
        cand_len = cand_embs.shape[1]
        has_history = history_mask.any(dim=1)  # (B,)

        if self.history_agg == "mean":
            mask_f = history_mask.unsqueeze(-1).to(hist_embs.dtype)  # (B, L, 1)
            summed = (hist_embs * mask_f).sum(dim=1)  # (B, D)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            mean_vec = summed / denom
            mean_vec = mean_vec * has_history.unsqueeze(-1).to(hist_embs.dtype)
            return mean_vec.unsqueeze(1).expand(bsz, cand_len, dim)

        if self.history_agg in {"residual_target_attention", "recency_residual_target_attention"}:
            assert self.gamma is not None and self.log_tau is not None
            hist_f = hist_embs.float()
            cand_f = cand_embs.float()
            mask_f32 = history_mask.float()  # (B, L)

            # Shared-space cosine similarity in fp32 for bf16/fp16 stability
            cand_norm = F.normalize(cand_f, p=2, dim=-1)  # (B, K, D)
            hist_norm = F.normalize(hist_f, p=2, dim=-1)  # (B, L, D)
            sim = torch.bmm(cand_norm, hist_norm.transpose(1, 2))  # (B, K, L)
            tau = torch.exp(self.log_tau.float()).clamp(min=0.05, max=10.0)
            scores = sim / tau

            if self.history_agg == "recency_residual_target_attention":
                assert self.raw_recency_decay is not None
                decay = F.softplus(self.raw_recency_decay.float())
                # Compute sequence positions strictly in fp32 (bf16 loses precision > 256)
                pos = torch.arange(
                    hist_len, device=hist_embs.device, dtype=torch.float32
                ).unsqueeze(0)
                valid_len = mask_f32.sum(dim=1, keepdim=True)  # (B, 1)
                dist = (valid_len - 1.0 - pos).clamp(min=0.0)  # rightmost valid item has dist=0
                rec_w = torch.exp(-decay * dist) * mask_f32  # (B, L)
                base_vec = (hist_f * rec_w.unsqueeze(-1)).sum(dim=1) / rec_w.sum(
                    dim=1, keepdim=True
                ).clamp(min=1e-9)
                scores = scores - decay * dist.unsqueeze(1)
            else:
                base_vec = (hist_f * mask_f32.unsqueeze(-1)).sum(dim=1) / mask_f32.sum(
                    dim=1, keepdim=True
                ).clamp(min=1.0)

            valid_mask = history_mask.unsqueeze(1)  # (B, 1, L)
            scores = scores.masked_fill(~valid_mask, -1e9)
            attn = F.softmax(scores, dim=-1) * valid_mask.float()  # (B, K, L)
            attn_ctx = torch.bmm(attn, hist_f)  # (B, K, D)

            combined = base_vec.unsqueeze(1).expand(bsz, cand_len, dim) + (
                self.gamma.float() * attn_ctx
            )
            combined = combined * has_history.view(bsz, 1, 1).float()
            return combined.to(hist_embs.dtype)

        assert (
            self.q_proj is not None
            and self.k_proj is not None
            and self.v_proj is not None
            and self.out_proj is not None
            and self.attn_dropout is not None
        )

        # Multi-head scaled dot-product attention: Query = candidate (K), Key/Value = history (L)
        q = (
            self.q_proj(cand_embs)
            .view(bsz, cand_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hist_embs)
            .view(bsz, hist_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hist_embs)
            .view(bsz, hist_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, K, L)
        valid_mask = history_mask.view(bsz, 1, 1, hist_len)
        scores = scores.masked_fill(~valid_mask, -1e4)
        attn = F.softmax(scores, dim=-1)
        # Zero out padded slots and empty-history impressions cleanly (no NaN, exact zero output)
        attn = attn * valid_mask.to(attn.dtype)
        attn = self.attn_dropout(attn)

        context = torch.matmul(attn, v)  # (B, H, K, d_h)
        context = context.transpose(1, 2).contiguous().view(bsz, cand_len, dim)
        out: torch.Tensor = self.out_proj(context)
        return out * has_history.view(bsz, 1, 1).to(out.dtype)
