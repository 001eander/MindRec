"""Text encoders supporting frozen MiniLM, precomputed external embeddings, Adapter, LoRA MiniLM, and LoRA LLM."""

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

SUPPORTED_BACKBONES: frozenset[str] = frozenset(
    {"frozen_minilm", "frozen_precomputed", "adapter_minilm", "lora_minilm", "lora_llm"}
)


def compute_minilm_lora_param_count(rank: int) -> int:
    """Exact trainable parameter count for Q/V LoRA on 6-layer 384-dim MiniLM."""
    if rank < 0:
        raise ValueError(f"lora_rank must be >= 0, got {rank}")
    # 6 layers * 2 projections (query, value) * (A: r x 384 + B: 384 x r)
    return MINILM_NUM_LAYERS * 2 * (2 * MINILM_HIDDEN_DIM * rank)


def _resolve_transformer_layers(base_model: nn.Module) -> nn.ModuleList | None:
    """Locate the main transformer layer stack on Qwen/Llama (`layers`) or BERT/MiniLM (`encoder.layer`)."""
    layers = getattr(base_model, "layers", None)
    if isinstance(layers, nn.ModuleList):
        return layers
    encoder = getattr(base_model, "encoder", None)
    enc_layers = getattr(encoder, "layer", None)
    if isinstance(enc_layers, nn.ModuleList):
        return enc_layers
    return None


def _require_grad_hidden_pre_hook(
    _module: nn.Module, args: tuple[Any, ...]
) -> tuple[Any, ...] | None:
    """Enable gradients right at the first LoRA layer so frozen bottom layers skip autograd."""
    if torch.is_grad_enabled() and args and isinstance(args[0], torch.Tensor):
        if not args[0].requires_grad:
            return (args[0].detach().requires_grad_(True), *args[1:])
    return None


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
    """Unified text encoder across frozen_minilm / frozen_precomputed / adapter_minilm / lora_minilm / lora_llm."""

    def __init__(
        self,
        *,
        backbone: str = "frozen_minilm",
        precomputed_dim: int = MINILM_HIDDEN_DIM,
        lora_rank: int = 0,
        lora_dropout: float = 0.05,
        lora_top_k_layers: int | None = None,
        lora_target_modules: Sequence[str] | None = None,
        adapter_dropout: float = 0.05,
        model_name_or_path: str = MINILM_MODEL_NAME,
        model_revision: str | None = MINILM_REVISION,
        max_seq_length: int = 256,
        local_files_only: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone: {backbone!r}")
        self.backbone = backbone
        self.lora_rank = int(lora_rank)
        self.lora_top_k_layers = lora_top_k_layers
        self.max_seq_length = int(max_seq_length)
        self.uses_raw_text = backbone in {"lora_minilm", "lora_llm"}

        self.adapter: ResidualBottleneckAdapter | None = None
        self.tokenizer: Any = None
        self.hf_model: nn.Module | None = None
        self.output_dim: int = MINILM_HIDDEN_DIM
        self._split_start_layer: int = 0
        self._split_layers: nn.ModuleList | None = None
        self._split_norm: nn.Module | None = None

        if backbone == "frozen_minilm":
            self.output_dim = MINILM_HIDDEN_DIM
            return

        if backbone == "frozen_precomputed":
            if precomputed_dim <= 0:
                raise ValueError(f"precomputed_dim must be positive, got {precomputed_dim}")
            self.output_dim = int(precomputed_dim)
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
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False

        num_layers = int(getattr(base_model.config, "num_hidden_layers", 0))
        start_layer = 0
        layers_to_transform: list[int] | None = None
        layers_pattern: str | None = None
        if lora_rank > 0 and lora_top_k_layers is not None:
            if num_layers <= 0:
                raise ValueError("Cannot apply lora_top_k_layers: num_hidden_layers unavailable")
            if not (1 <= lora_top_k_layers <= num_layers):
                raise ValueError(
                    f"lora_top_k_layers must be in [1, {num_layers}], got {lora_top_k_layers}"
                )
            start_layer = num_layers - lora_top_k_layers
            if start_layer > 0:
                layers_to_transform = list(range(start_layer, num_layers))
                layers_pattern = "layer" if backbone == "lora_minilm" else "layers"

        if gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            if hasattr(base_model.config, "use_cache"):
                base_model.config.use_cache = False
            base_model.gradient_checkpointing_enable()
            if (
                lora_rank > 0
                and start_layer == 0
                and hasattr(base_model, "enable_input_require_grads")
            ):
                base_model.enable_input_require_grads()

        if lora_rank == 0:
            for p in base_model.parameters():
                p.requires_grad = False
            self.hf_model = base_model
        else:
            default_targets = (
                ["query", "value"] if backbone == "lora_minilm" else ["q_proj", "v_proj"]
            )
            target_modules = (
                list(lora_target_modules) if lora_target_modules is not None else default_targets
            )
            lora_kwargs: dict[str, Any] = {
                "r": lora_rank,
                "lora_alpha": 2 * lora_rank,
                "lora_dropout": lora_dropout,
                "target_modules": target_modules,
                "bias": "none",
            }
            if layers_to_transform is not None and layers_pattern is not None:
                lora_kwargs["layers_to_transform"] = layers_to_transform
                lora_kwargs["layers_pattern"] = layers_pattern
            lora_cfg = LoraConfig(**lora_kwargs)
            self.hf_model = get_peft_model(base_model, lora_cfg)

            if start_layer > 0:
                layers = _resolve_transformer_layers(base_model)
                if layers is not None and start_layer < len(layers):
                    for idx in range(start_layer):
                        layer_mod: Any = layers[idx]
                        if hasattr(layer_mod, "gradient_checkpointing"):
                            layer_mod.gradient_checkpointing = False
                    layers[start_layer].register_forward_pre_hook(_require_grad_hidden_pre_hook)
                    # Enable split-layer GradCache for Qwen-style models with uniform attention_type
                    norm_mod = getattr(base_model, "norm", None)
                    attn_types = {
                        getattr(layers[i], "attention_type", "full_attention")
                        for i in range(start_layer, len(layers))
                    }
                    if (
                        backbone == "lora_llm"
                        and isinstance(norm_mod, nn.Module)
                        and len(attn_types) == 1
                    ):
                        self._split_start_layer = start_layer
                        self._split_layers = layers
                        self._split_norm = norm_mod
                elif gradient_checkpointing and hasattr(base_model, "enable_input_require_grads"):
                    base_model.enable_input_require_grads()

    @property
    def supports_split_grad_cache(self) -> bool:
        """True when frozen bottom layers can be skipped during GradCache Stage 3."""
        return (
            self._split_start_layer > 0
            and self._split_layers is not None
            and self._split_norm is not None
            and self.lora_rank > 0
        )

    def _pool_hidden(self, hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        if self.backbone == "lora_minilm":
            mask_f = attn_mask.unsqueeze(-1).to(hidden.dtype)
            summed = (hidden * mask_f).sum(dim=1)
            denom = mask_f.sum(dim=1).clamp(min=1e-9)
            pooled = summed / denom
        else:
            left_padded = bool((attn_mask[:, -1].sum() == attn_mask.shape[0]).item())
            if left_padded:
                pooled = hidden[:, -1]
            else:
                seq_lens = (attn_mask.sum(dim=1) - 1).clamp(min=0)
                batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
                pooled = hidden[batch_idx, seq_lens]
        return F.normalize(pooled.float(), p=2, dim=-1)

    def forward_precomputed(self, precomputed_embs: torch.Tensor) -> torch.Tensor:
        """Transform precomputed embeddings (`frozen_minilm`, `frozen_precomputed`, or `adapter_minilm`)."""
        if self.adapter is not None:
            adapted: torch.Tensor = self.adapter(precomputed_embs)
            return adapted
        return precomputed_embs

    def encode_texts_chunk(
        self,
        texts: Sequence[str],
        *,
        device: torch.device,
    ) -> torch.Tensor:
        """Encode one micro-batch of texts into L2-normalized float32 embeddings."""
        if self.hf_model is None or self.tokenizer is None:
            raise RuntimeError(
                f"encode_texts is only valid for raw-text backbones, not {self.backbone}"
            )
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        outputs = self.hf_model(**encoded)
        return self._pool_hidden(outputs.last_hidden_state, encoded["attention_mask"])

    def encode_texts_chunk_capture_split(
        self,
        texts: Sequence[str],
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """No-grad chunk forward capturing inputs & RNG right before the first LoRA layer."""
        if (
            self.hf_model is None
            or self.tokenizer is None
            or self._split_layers is None
            or not self.supports_split_grad_cache
        ):
            raise RuntimeError("Split-layer GradCache is not available for this encoder.")

        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        captured: dict[str, Any] = {}

        def _capture_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            captured["hidden"] = args[0].detach()
            kw = dict(kwargs)
            kw["past_key_values"] = None
            kw["use_cache"] = False
            captured["kwargs"] = kw
            captured["cpu_rng"] = torch.get_rng_state()
            captured["cuda_rng"] = (
                torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            )

        handle = self._split_layers[self._split_start_layer].register_forward_pre_hook(
            _capture_hook, with_kwargs=True
        )
        try:
            outputs = self.hf_model(**encoded)
        finally:
            handle.remove()

        captured["attention_mask"] = encoded["attention_mask"]
        embs = self._pool_hidden(outputs.last_hidden_state, encoded["attention_mask"])
        return embs, captured

    def encode_from_split_state(self, state: dict[str, Any]) -> torch.Tensor:
        """Replay only top-K LoRA layers + final norm + pooling from captured split state."""
        if self._split_layers is None or self._split_norm is None:
            raise RuntimeError("Split-layer GradCache is not available for this encoder.")
        h: torch.Tensor = state["hidden"].detach()
        layer_kwargs: dict[str, Any] = state["kwargs"]
        for layer in self._split_layers[self._split_start_layer :]:
            h = layer(h, **layer_kwargs)
        h = self._split_norm(h)
        return self._pool_hidden(h, state["attention_mask"])

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        device: torch.device,
        micro_batch_size: int = 128,
    ) -> torch.Tensor:
        """Encode news texts into L2-normalized float32 vectors using length-sorted micro-batches."""
        if self.hf_model is None or self.tokenizer is None:
            raise RuntimeError(
                f"encode_texts is only valid for raw-text backbones, not {self.backbone}"
            )

        n = len(texts)
        if n == 0:
            return torch.empty((0, self.output_dim), dtype=torch.float32, device=device)
        if n <= micro_batch_size:
            return self.encode_texts_chunk(texts, device=device)

        order = sorted(range(n), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        chunks: list[torch.Tensor] = []
        for start in range(0, n, micro_batch_size):
            sub = sorted_texts[start : start + micro_batch_size]
            chunks.append(self.encode_texts_chunk(sub, device=device))

        sorted_embs = torch.cat(chunks, dim=0)
        inv_order = [0] * n
        for pos, orig_idx in enumerate(order):
            inv_order[orig_idx] = pos
        inv_idx = torch.tensor(inv_order, dtype=torch.long, device=sorted_embs.device)
        return sorted_embs.index_select(0, inv_idx)

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Yield trainable parameters belonging to the pretrained backbone (for differential LR)."""
        if self.hf_model is not None:
            for p in self.hf_model.parameters():
                if p.requires_grad:
                    yield p
