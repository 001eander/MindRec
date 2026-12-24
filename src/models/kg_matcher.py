"""Explicit knowledge-graph entity matching and Implicit 1-Hop TransE Relation Matching."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.data.loaders import ENTITY_EMBEDDING_DIM


class KGMatcher(nn.Module):
    """Compute additive KG interaction scores with strict zeroing when entity pairs are absent."""

    def __init__(
        self,
        *,
        use_entity: bool = False,
        use_relation: bool = False,
        relation_matrix: torch.Tensor | None = None,
        relation_proj_dim: int = 16,
        relation_tau: float = 0.2,
        relation_max_hist: int = 8,
        relation_chunk_size: int = 256,
        entity_dim: int = ENTITY_EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        self.use_entity = use_entity
        self.use_relation = use_relation
        self.relation_tau = relation_tau
        self.relation_max_hist = relation_max_hist
        self.relation_chunk_size = relation_chunk_size

        self.entity_head: nn.Linear | None = None
        if use_entity:
            # 2 continuous entity match scalars (attn_sim, max_sim) + 3 exact WikidataId features
            self.entity_head = nn.Linear(5, 1, bias=False)

        self.rel_proj: nn.Linear | None = None
        self.rel_head: nn.Linear | None = None
        if use_relation:
            if relation_matrix is None or relation_matrix.ndim != 2 or relation_matrix.shape[1] != entity_dim:
                raise ValueError(
                    f"use_relation=True requires relation_matrix of shape (R, {entity_dim})"
                )
            rel_mat = relation_matrix.float()
            self.register_buffer("rel_mat", rel_mat)
            self.register_buffer("rel_norm", F.normalize(rel_mat, p=2, dim=-1))
            self.register_buffer("rel_sq", (rel_mat * rel_mat).sum(dim=-1))  # (R,)
            self.rel_proj = nn.Linear(entity_dim, relation_proj_dim, bias=False)
            # 2 scalar TransE scores (max_cos, -min_L2) + relation_proj_dim inferred relation features
            self.rel_head = nn.Linear(2 + relation_proj_dim, 1, bias=False)

    def _select_history_for_relation(
        self,
        hist_top_ent: torch.Tensor,
        hist_top_mask: torch.Tensor,
        hist_valid: torch.Tensor,
        sim_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select up to `relation_max_hist` history items per candidate (no OOM on L=386)."""
        bsz, hist_len, top_m, dim = hist_top_ent.shape
        cand_len = sim_matrix.shape[1]
        if hist_len <= self.relation_max_hist:
            sel_ent = hist_top_ent.unsqueeze(1).expand(bsz, cand_len, hist_len, top_m, dim)
            sel_mask = (hist_top_mask * hist_valid.unsqueeze(-1)).unsqueeze(1).expand(
                bsz, cand_len, hist_len, top_m
            )
            return sel_ent, sel_mask

        # Select half by highest entity affinity + half by recency (rightmost valid items)
        p_cap = self.relation_max_hist
        n_recent = p_cap // 2
        n_sim = p_cap - n_recent

        # Priority scores for top entity-sim slots (invalid items get -1e4)
        sim_priority = sim_matrix.masked_fill(~(hist_valid.unsqueeze(1) > 0.5), -1e4)
        _, sim_idx = torch.topk(sim_priority, k=n_sim, dim=-1)  # (B, K, n_sim)

        # Priority scores for most recent valid items (rightmost index)
        positions = torch.arange(hist_len, device=hist_top_ent.device, dtype=sim_matrix.dtype)
        rec_priority = positions.unsqueeze(0).expand(bsz, hist_len)
        rec_priority = rec_priority.masked_fill(~(hist_valid > 0.5), -1e4)
        _, rec_idx = torch.topk(rec_priority, k=n_recent, dim=-1)  # (B, n_recent)
        rec_idx_exp = rec_idx.unsqueeze(1).expand(bsz, cand_len, n_recent)

        chosen_idx = torch.cat([sim_idx, rec_idx_exp], dim=-1)  # (B, K, P)
        flat_idx = chosen_idx.reshape(bsz, cand_len * p_cap)

        gather_ent_idx = flat_idx.view(bsz, cand_len * p_cap, 1, 1).expand(-1, -1, top_m, dim)
        sel_ent = torch.gather(hist_top_ent, dim=1, index=gather_ent_idx).view(
            bsz, cand_len, p_cap, top_m, dim
        )
        valid_top = hist_top_mask * hist_valid.unsqueeze(-1)
        gather_mask_idx = flat_idx.view(bsz, cand_len * p_cap, 1).expand(-1, -1, top_m)
        sel_mask = torch.gather(valid_top, dim=1, index=gather_mask_idx).view(
            bsz, cand_len, p_cap, top_m
        )
        return sel_ent, sel_mask

    def _compute_relation_score(
        self,
        *,
        cand_top_ent: torch.Tensor,
        cand_top_mask: torch.Tensor,
        cand_has_ent: torch.Tensor,
        hist_top_ent: torch.Tensor,
        hist_top_mask: torch.Tensor,
        hist_valid: torch.Tensor,
        sim_matrix: torch.Tensor,
    ) -> torch.Tensor:
        assert self.rel_proj is not None and self.rel_head is not None
        rel_mat: torch.Tensor = self.rel_mat  # type: ignore[assignment]
        rel_norm: torch.Tensor = self.rel_norm  # type: ignore[assignment]
        rel_sq: torch.Tensor = self.rel_sq  # type: ignore[assignment]

        bsz, cand_len, top_m, dim = cand_top_ent.shape
        sel_hist_ent, sel_hist_mask = self._select_history_for_relation(
            hist_top_ent, hist_top_mask, hist_valid, sim_matrix
        )
        p_len = sel_hist_ent.shape[2]

        # Flatten (B, K) into N_bk and process in chunks to keep peak VRAM small
        n_bk = bsz * cand_len
        c_ent_flat = cand_top_ent.reshape(n_bk, top_m, dim).float()
        c_mask_flat = (cand_top_mask * cand_has_ent.unsqueeze(-1)).reshape(n_bk, top_m).float()
        h_ent_flat = sel_hist_ent.reshape(n_bk, p_len * top_m, dim).float()
        h_mask_flat = sel_hist_mask.reshape(n_bk, p_len * top_m).float()

        feat_chunks: list[torch.Tensor] = []
        valid_chunks: list[torch.Tensor] = []

        for start in range(0, n_bk, self.relation_chunk_size):
            end = min(start + self.relation_chunk_size, n_bk)
            c_e = c_ent_flat[start:end]  # (C, M, D)
            c_m = c_mask_flat[start:end]  # (C, M)
            h_e = h_ent_flat[start:end]  # (C, P*M, D)
            h_m = h_mask_flat[start:end]  # (C, P*M)

            # Pairwise valid mask (C, M, P*M) -> (C, S)
            pair_mask = (c_m.unsqueeze(2) * h_m.unsqueeze(1)).reshape(end - start, -1)
            any_pair = pair_mask.sum(dim=-1) > 0.5  # (C,)

            # Bidirectional displacements: delta_pos = t - h, delta_neg = h - t
            delta_pos = (c_e.unsqueeze(2) - h_e.unsqueeze(1)).reshape(end - start, -1, dim)
            delta_neg = -delta_pos
            deltas = torch.cat([delta_pos, delta_neg], dim=1)  # (C, 2S, D)
            d_mask = torch.cat([pair_mask, pair_mask], dim=1)  # (C, 2S)

            # Cosine similarity with relation bank
            d_norms = deltas.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cos_all = torch.matmul(deltas / d_norms, rel_norm.t())  # (C, 2S, R)
            cos_all = cos_all.masked_fill(d_mask.unsqueeze(-1) < 0.5, -1e4)
            max_cos_per_pair, _ = cos_all.max(dim=-1)  # (C, 2S)
            max_cos, best_pair_idx = max_cos_per_pair.max(dim=-1)  # (C,)

            # TransE L2 residual: ||delta - r||_2 = sqrt(||delta||^2 + ||r||^2 - 2 delta·r)
            d_sq = (deltas * deltas).sum(dim=-1, keepdim=True)  # (C, 2S, 1)
            dot_r = torch.matmul(deltas, rel_mat.t())  # (C, 2S, R)
            dist_sq = (d_sq + rel_sq.view(1, 1, -1) - 2.0 * dot_r).clamp(min=0.0)
            dist = torch.sqrt(dist_sq + 1e-8)
            dist = dist.masked_fill(d_mask.unsqueeze(-1) < 0.5, 1e4)
            min_dist = dist.amin(dim=(-1, -2))  # (C,)
            neg_min_dist = -min_dist

            # Inferred relation vector from the best-matching entity pair displacement
            batch_idx = torch.arange(end - start, device=deltas.device)
            best_delta = deltas[batch_idx, best_pair_idx]  # (C, D)
            rel_logits = torch.matmul(best_delta, rel_mat.t()) / self.relation_tau  # (C, R)
            rel_weights = F.softmax(rel_logits, dim=-1)
            r_inferred = torch.matmul(rel_weights, rel_mat)  # (C, D)

            r_proj = F.gelu(self.rel_proj(r_inferred.to(self.rel_proj.weight.dtype)))
            scalars = torch.stack([max_cos, neg_min_dist], dim=-1).to(r_proj.dtype)
            feats = torch.cat([scalars, r_proj], dim=-1)
            valid_f = any_pair.unsqueeze(-1).to(feats.dtype)
            feat_chunks.append(feats * valid_f)
            valid_chunks.append(valid_f)

        all_feats = torch.cat(feat_chunks, dim=0)
        all_valid = torch.cat(valid_chunks, dim=0)
        rel_scores: torch.Tensor = self.rel_head(all_feats) * all_valid
        return rel_scores.view(bsz, cand_len)

    def forward(
        self,
        *,
        hist_ent: torch.Tensor,
        hist_has_ent: torch.Tensor,
        hist_mask: torch.Tensor,
        cand_ent: torch.Tensor,
        cand_has_ent: torch.Tensor,
        exact_qid_feats: torch.Tensor,
        hist_top_ent: torch.Tensor | None = None,
        hist_top_mask: torch.Tensor | None = None,
        cand_top_ent: torch.Tensor | None = None,
        cand_top_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute additive KG score `(B, K)`, strictly zero where no KG signal exists."""
        bsz, cand_len, _ = cand_ent.shape
        total_score = torch.zeros((bsz, cand_len), device=cand_ent.device, dtype=cand_ent.dtype)
        if not self.use_entity and not self.use_relation:
            return total_score

        hist_valid = hist_has_ent * hist_mask.to(hist_has_ent.dtype)  # (B, L)
        pair_valid = cand_has_ent.unsqueeze(2) * hist_valid.unsqueeze(1)  # (B, K, L)
        has_any_ent_pair = (pair_valid.sum(dim=-1) > 0.5).to(cand_ent.dtype)  # (B, K)

        # Pairwise entity cosine similarity (ent_vecs are already L2-normalized)
        sim_matrix = torch.bmm(cand_ent, hist_ent.transpose(1, 2))  # (B, K, L)

        if self.entity_head is not None:
            masked_sim_for_max = sim_matrix.masked_fill(pair_valid < 0.5, -1e4)
            ent_max_sim = masked_sim_for_max.max(dim=-1).values * has_any_ent_pair

            attn_weights = F.softmax(masked_sim_for_max * 5.0, dim=-1) * pair_valid
            attn_denom = attn_weights.sum(dim=-1).clamp(min=1e-6)
            ent_attn_sim = ((attn_weights * sim_matrix).sum(dim=-1) / attn_denom) * has_any_ent_pair

            ent_feats = torch.cat(
                [
                    ent_attn_sim.unsqueeze(-1),
                    ent_max_sim.unsqueeze(-1),
                    exact_qid_feats.to(cand_ent.dtype),
                ],
                dim=-1,
            )
            has_any_qid = (exact_qid_feats.abs().sum(dim=-1) > 0.0).to(cand_ent.dtype)
            entity_active = torch.clamp(has_any_ent_pair + has_any_qid, max=1.0)
            total_score = total_score + self.entity_head(ent_feats).squeeze(-1) * entity_active

        if self.use_relation:
            assert (
                hist_top_ent is not None
                and hist_top_mask is not None
                and cand_top_ent is not None
                and cand_top_mask is not None
            )
            rel_score = self._compute_relation_score(
                cand_top_ent=cand_top_ent,
                cand_top_mask=cand_top_mask,
                cand_has_ent=cand_has_ent,
                hist_top_ent=hist_top_ent,
                hist_top_mask=hist_top_mask,
                hist_valid=hist_valid,
                sim_matrix=sim_matrix,
            )
            total_score = total_score + rel_score.to(total_score.dtype)

        return total_score
