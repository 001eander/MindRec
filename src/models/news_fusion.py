"""Multi-source news representation fusion (text + category/subcategory + gated entity + title length)."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.data.loaders import ENTITY_EMBEDDING_DIM


class NewsFusion(nn.Module):
    """Fuse text vector, structured categories, title length, and gated KG entity vector."""

    def __init__(
        self,
        *,
        text_dim: int = 384,
        d_model: int = 256,
        num_categories: int = 18,
        num_subcategories: int = 265,
        use_subcat: bool = False,
        use_entity: bool = False,
        entity_dim: int = ENTITY_EMBEDDING_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_subcat = use_subcat
        self.use_entity = use_entity

        self.text_proj = nn.Linear(text_dim, d_model)
        self.cat_emb = nn.Embedding(num_categories, d_model)
        self.subcat_emb = nn.Embedding(num_subcategories, d_model) if use_subcat else None
        self.title_len_proj = nn.Linear(1, d_model, bias=False)

        if use_entity:
            self.ent_proj: nn.Linear | None = nn.Linear(entity_dim, d_model)
            self.ent_gate: nn.Linear | None = nn.Linear(text_dim + entity_dim, d_model)
        else:
            self.ent_proj = None
            self.ent_gate = None

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self._init_balanced_scales()

    def _init_balanced_scales(self) -> None:
        """Keep auxiliary embeddings/projections small so they never drown unit-norm text vectors."""
        text_std = 1.0 / math.sqrt(self.d_model)
        nn.init.normal_(self.text_proj.weight, mean=0.0, std=text_std)
        nn.init.zeros_(self.text_proj.bias)

        nn.init.normal_(self.cat_emb.weight, mean=0.0, std=0.02)
        if self.subcat_emb is not None:
            nn.init.normal_(self.subcat_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.title_len_proj.weight, mean=0.0, std=0.02)

        if self.ent_proj is not None:
            nn.init.normal_(self.ent_proj.weight, mean=0.0, std=text_std)
            nn.init.zeros_(self.ent_proj.bias)

    def forward(
        self,
        e_text: torch.Tensor,
        cat_ids: torch.Tensor,
        subcat_ids: torch.Tensor,
        title_log_len_std: torch.Tensor,
        ent_vecs: torch.Tensor,
        has_ent: torch.Tensor,
    ) -> torch.Tensor:
        """Return fused news representation `(U, d_model)` with strict zeroing when `has_ent == 0`."""
        fused = (
            self.text_proj(e_text)
            + self.cat_emb(cat_ids)
            + self.title_len_proj(title_log_len_std.unsqueeze(-1))
        )
        if self.subcat_emb is not None:
            fused = fused + self.subcat_emb(subcat_ids)

        if self.ent_proj is not None and self.ent_gate is not None:
            mask = has_ent.unsqueeze(-1)  # (U, 1)
            safe_ent = ent_vecs * mask
            gate = torch.sigmoid(self.ent_gate(torch.cat([e_text, safe_ent], dim=-1)))
            ent_term = mask * gate * self.ent_proj(safe_ent)
            fused = fused + ent_term

        out: torch.Tensor = self.dropout(self.norm(fused))
        return out
