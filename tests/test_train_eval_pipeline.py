"""End-to-end integration tests for train.py, evaluate.py, config overrides, and guardrails."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import ExperimentConfig
from src.data.loaders import DataIsolationError
from src.evaluate import evaluate_checkpoint
from src.models.ranker import RankerConfig
from src.train import run_training

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


@pytest.mark.slow
def test_train_and_reload_evaluate_tiny_subset_with_guardrails(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        exp_name="unit_tiny_run",
        data_dir=str(DATA_DIR),
        output_root=str(tmp_path),
        train_fraction=0.01,  # ~193 impressions for fast CPU end-to-end verification
        subset_seed=20261208,
        train_seed=20261208,
        history_mode="last5",
        loss_type="listwise",
        epochs=1,
        patience=2,
        batch_size=32,
        eval_batch_size=128,
        lr_head=1e-3,
        weight_decay=1e-2,
        precision="fp32",
        save_val_predictions=True,
        model=RankerConfig(
            scorer_type="neural_biencoder",
            backbone="frozen_minilm",
            d_model=64,
            num_heads=4,
            history_agg="target_attention",
            use_subcat=True,
            use_entity=True,
            use_relation=False,
        ),
    )

    result = run_training(cfg, max_val_impressions=128)
    run_dir = tmp_path / "unit_tiny_run"
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "config_resolved.yaml").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "impression_metrics.csv").exists()
    assert (run_dir / "predictions.csv.gz").exists()

    saved_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert 0.0 <= saved_metrics["val_overall"]["ndcg10"] <= 1.0
    assert saved_metrics["val_overall"]["ndcg10"] == pytest.approx(
        result["val_overall"]["ndcg10"], abs=1e-12
    )

    # Guardrails: evaluate_checkpoint must refuse `test` and `E1`/`E2` without explicit flags
    with pytest.raises(DataIsolationError):
        evaluate_checkpoint(run_dir / "best.pt", split="test")
    with pytest.raises(DataIsolationError):
        evaluate_checkpoint(run_dir / "best.pt", split="E1")
    with pytest.raises(DataIsolationError):
        evaluate_checkpoint(run_dir / "best.pt", split="E2")

    # Reloading checkpoint on the same 128 val impressions must match saved nDCG@10 tightly
    # and export best/worst case analysis rows cleanly
    reloaded = evaluate_checkpoint(
        run_dir / "best.pt",
        split="val",
        max_impressions=128,
        save_outputs=True,
        export_cases=3,
    )
    assert reloaded["overall"]["ndcg10"] == pytest.approx(
        saved_metrics["val_overall"]["ndcg10"], abs=1e-6
    )
    assert (run_dir / "val_cases.csv").exists()
    assert (run_dir / "val_cases.csv").stat().st_size > 0
