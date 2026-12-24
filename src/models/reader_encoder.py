"""Reader history encoders: masked mean pooling vs multi-head candidate-aware Target Attention."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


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
        if history_agg not in {"mean", "target_attention"}:
            raise ValueError(f"Unsupported history_agg: {history_agg!r}")
        if history_agg == "target_attention" and d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.history_agg = history_agg
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        if history_agg == "target_attention":
            self.q_proj: nn.Linear | None = nn.Linear(d_model, d_model, bias=False)
            self.k_proj: nn.Linear | None = nn.Linear(d_model, d_model, bias=False)
            self.v_proj: nn.Linear | None = nn.Linear(d_model, d_model, bias=False)
            self.out_proj: nn.Linear | None = nn.Linear(d_model, d_model, bias=False)
            self.attn_dropout: nn.Dropout | None = nn.Dropout(dropout)
        else:
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
            self.out_proj = None
            self.attn_dropout = None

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
