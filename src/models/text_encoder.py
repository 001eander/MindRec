"""Text encoders supporting frozen MiniLM, parameter-matched Adapter, LoRA MiniLM, and LoRA LLM."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModel, AutoTokenizer

MINILM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MINILM_HIDDEN_DIM = 384
MINILM_NUM_LAYERS = 6


def compute_minilm_lora_param_count(rank: int) -> int:
    """Exact trainable parameter count for Q/V LoRA on 6-layer 384-dim MiniLM."""
    if rank < 0:
        raise ValueError(f"lora_rank must be >= 0, got {rank}")
    # 6 layers * 2 projections (query, value) * (A: r x 384 + B: 384 x r)
    return MINILM_NUM_LAYERS * 2 * (2 * MINILM_HIDDEN_DIM * rank)


class ResidualBottleneckAdapter(nn.Module):
    """Residual GELU bottleneck matched to LoRA trainable parameter count on frozen 384-dim vectors."""

    def __init__(self, hidden_dim: int, bottleneck_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.down = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.up = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        # Initialize up-projection to zero so the adapter starts at exact identity
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.up(self.dropout(F.gelu(self.down(x))))
        return F.normalize(x + delta, p=2, dim=-1)


class TextEncoder(nn.Module):
    """Unified text encoder across frozen_minilm / adapter_minilm / lora_minilm / lora_llm."""

    def __init__(
        self,
        *,
        backbone: str = "frozen_minilm",
        lora_rank: int = 0,
        lora_dropout: float = 0.05,
        adapter_dropout: float = 0.05,
        model_name_or_path: str = MINILM_MODEL_NAME,
        model_revision: str | None = MINILM_REVISION,
        max_seq_length: int = 256,
        local_files_only: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if backbone not in {"frozen_minilm", "adapter_minilm", "lora_minilm", "lora_llm"}:
            raise ValueError(f"Unsupported backbone: {backbone!r}")
        self.backbone = backbone
        self.lora_rank = int(lora_rank)
        self.max_seq_length = int(max_seq_length)
        self.uses_raw_text = backbone in {"lora_minilm", "lora_llm"}

        self.adapter: ResidualBottleneckAdapter | None = None
        self.tokenizer: Any = None
        self.hf_model: nn.Module | None = None
        self.output_dim: int = MINILM_HIDDEN_DIM

        if backbone == "frozen_minilm":
            self.output_dim = MINILM_HIDDEN_DIM
            return

        if backbone == "adapter_minilm":
            if lora_rank <= 0:
                raise ValueError("adapter_minilm requires lora_rank > 0 to match parameter budget")
            target_params = compute_minilm_lora_param_count(lora_rank)
            bottleneck_dim = max(1, round(target_params / (2 * MINILM_HIDDEN_DIM)))
            self.adapter = ResidualBottleneckAdapter(
                MINILM_HIDDEN_DIM, bottleneck_dim, dropout=adapter_dropout
            )
            self.output_dim = MINILM_HIDDEN_DIM
            return

        # Transformer backbones: lora_minilm (encoder mean-pool) or lora_llm (causal last-token pool)
        resolved_path = model_name_or_path
        is_local_dir = Path(model_name_or_path).exists()
        if not is_local_dir and local_files_only:
            # Resolve local HF cache directory upfront so transformers never probes network
            resolved_path = snapshot_download(
                repo_id=model_name_or_path,
                revision=model_revision if backbone == "lora_minilm" else None,
                local_files_only=True,
            )
            is_local_dir = True

        load_kwargs: dict[str, object] = {"local_files_only": local_files_only}
        if not is_local_dir and model_revision is not None and backbone == "lora_minilm":
            load_kwargs["revision"] = model_revision

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_path, **load_kwargs)
        if backbone == "lora_llm":
            # Left padding ensures last token index -1 is always the final non-pad token
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModel.from_pretrained(resolved_path, **load_kwargs)
        self.output_dim = int(base_model.config.hidden_size)

        if gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            if hasattr(base_model.config, "use_cache"):
                base_model.config.use_cache = False
            base_model.gradient_checkpointing_enable()
            if lora_rank > 0 and hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

        if lora_rank == 0:
            for p in base_model.parameters():
                p.requires_grad = False
            self.hf_model = base_model
        else:
            target_modules = (
                ["query", "value"] if backbone == "lora_minilm" else ["q_proj", "v_proj"]
            )
            lora_cfg = LoraConfig(
                r=lora_rank,
                lora_alpha=2 * lora_rank,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
            )
            self.hf_model = get_peft_model(base_model, lora_cfg)

    def forward_precomputed(self, precomputed_embs: torch.Tensor) -> torch.Tensor:
        """Transform precomputed 384-dim embeddings (frozen_minilm or adapter_minilm)."""
        if self.adapter is not None:
            adapted: torch.Tensor = self.adapter(precomputed_embs)
            return adapted
        return precomputed_embs

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        device: torch.device,
        micro_batch_size: int = 128,
    ) -> torch.Tensor:
        """Encode plain news texts (`title + ' ' + abstract`) into L2-normalized vectors."""
        if self.hf_model is None or self.tokenizer is None:
            raise RuntimeError(
                f"encode_texts is only valid for raw-text backbones, not {self.backbone}"
            )

        n = len(texts)
        if n == 0:
            return torch.empty((0, self.output_dim), dtype=torch.float32, device=device)
        chunks: list[torch.Tensor] = []
        for start in range(0, n, micro_batch_size):
            sub = list(texts[start : start + micro_batch_size])
            encoded = self.tokenizer(
                sub,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            outputs = self.hf_model(**encoded)
            hidden: torch.Tensor = outputs.last_hidden_state
            attn_mask: torch.Tensor = encoded["attention_mask"]

            if self.backbone == "lora_minilm":
                mask_f = attn_mask.unsqueeze(-1).to(hidden.dtype)
                summed = (hidden * mask_f).sum(dim=1)
                denom = mask_f.sum(dim=1).clamp(min=1e-9)
                pooled = summed / denom
            else:
                # Last-token pooling (works for both left-padded and right-padded sequences)
                left_padded = bool((attn_mask[:, -1].sum() == attn_mask.shape[0]).item())
                if left_padded:
                    pooled = hidden[:, -1]
                else:
                    seq_lens = (attn_mask.sum(dim=1) - 1).clamp(min=0)
                    batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
                    pooled = hidden[batch_idx, seq_lens]

            chunks.append(F.normalize(pooled.float(), p=2, dim=-1))

        return torch.cat(chunks, dim=0)

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Yield trainable parameters belonging to the pretrained backbone (for differential LR)."""
        if self.hf_model is not None:
            for p in self.hf_model.parameters():
                if p.requires_grad:
                    yield p
