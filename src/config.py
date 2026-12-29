"""YAML-driven experiment configuration with inheritance and CLI override support."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.models.ranker import RankerConfig

_SCI_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+$")


@dataclass
class ExperimentConfig:
    """Full experiment configuration controlling data, model, optimization, and output."""

    exp_name: str = "unnamed_exp"
    data_dir: str = "data"
    output_root: str = "runs"

    train_fraction: float = 1.0
    subset_seed: int = 20261208
    train_seed: int = 20261208

    history_mode: str = "full"  # full | last5
    train_max_history_len: int | None = None
    train_max_negatives: int | None = None
    hard_negative_ratio: float = 0.0
    text_format: str = "plain"  # plain | structured | instruct_plain | instruct_structured
    precomputed_embeddings_dir: str | None = None

    loss_type: str = "listwise"  # bce | listwise
    epochs: int = 15
    patience: int = 4
    batch_size: int = 32
    eval_batch_size: int = 64
    grad_accum_steps: int = 1
    lr_backbone: float = 2e-4
    lr_head: float = 1e-3
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    encode_micro_batch_size: int = 128
    use_grad_cache: bool = False
    grad_cache_chunk_size: int = 32
    init_head_from: str | None = None
    num_workers: int = 0
    save_val_predictions: bool = False

    model: RankerConfig = field(default_factory=RankerConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        data = dict(raw)
        data.pop("runtime", None)  # Metadata emitted in config_resolved.yaml
        model_dict = data.pop("model", {})
        if not isinstance(model_dict, dict):
            raise TypeError("`model` section in config must be a mapping")
        unknown = sorted(k for k in data if k not in cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"Unknown top-level config keys: {unknown}. Model switches belong under `model.*`."
            )
        return cls(**data, model=RankerConfig.from_dict(model_dict))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def apply_dotted_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply CLI overrides like `model.lora_rank=8` or `weight_decay=0.05`."""
    out = _deep_merge({}, raw)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}; expected key=value")
        key_path, val_str = item.split("=", 1)
        keys = key_path.strip().split(".")
        cursor: dict[str, Any] = out
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        parsed = yaml.safe_load(val_str.strip())
        if isinstance(parsed, str) and _SCI_FLOAT_RE.match(parsed):
            parsed = float(parsed)
        cursor[keys[-1]] = parsed
    return out


def load_experiment_config(
    config_path: Path | str,
    *,
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    """Load YAML experiment config with optional `base_config` inheritance and CLI overrides."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected YAML mapping in {path}")

    base_ref = loaded.pop("base_config", None)
    if base_ref is not None:
        base_path = Path(base_ref)
        if not base_path.is_absolute() and not base_path.exists():
            base_path = path.parent / base_ref
        with base_path.open("r", encoding="utf-8") as bf:
            base_dict = yaml.safe_load(bf) or {}
        merged = _deep_merge(base_dict, loaded)
    else:
        merged = loaded

    if overrides:
        merged = apply_dotted_overrides(merged, overrides)
    return ExperimentConfig.from_dict(merged)
