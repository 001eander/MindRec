"""Generate publication-quality Figure 5 for Issue #4 Qwen3-0.6B P0+P1 exploration."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load_split_overall(exp: str, split: str) -> dict[str, float]:
    if split == "val":
        p = RUNS_DIR / exp / "metrics.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return {k: float(v) for k, v in d["val_overall"].items()}
        d = json.loads((RUNS_DIR / exp / "val_metrics.json").read_text(encoding="utf-8"))
        return {k: float(v) for k, v in d["overall"].items()}
    d = json.loads((RUNS_DIR / exp / f"{split}_metrics.json").read_text(encoding="utf-8"))
    return {k: float(v) for k, v in d["overall"].items()}


def _load_split_strat(exp: str, split: str) -> dict[str, dict[str, float]]:
    if split == "val":
        p = RUNS_DIR / exp / "metrics.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return d["val_stratified"]
        d = json.loads((RUNS_DIR / exp / "val_metrics.json").read_text(encoding="utf-8"))
        return d["stratified"]
    d = json.loads((RUNS_DIR / exp / f"{split}_metrics.json").read_text(encoding="utf-8"))
    return d["stratified"]


def make_fig5_qwen3_p0_p1() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel A: P0 Frozen Qwen3-0.6B (r=0) Ablation Progression on val (11/13)
    ax = axes[0]
    p0_items = [
        ("M_static*\n(MiniLM r=0)", "m2_mean_entity_only", "#7f8c8d"),
        ("M7-llm\n(PR#3 6.9h)", "m7_qwen3_emb_ent_r8", "#34495e"),
        ("P0 plain\nd256 mean", "qwen3_p0_plain_d256_mean", "#5dade2"),
        ("P0 plain\nd512 mean", "qwen3_p0_plain_d512_mean", "#2e86c1"),
        ("P0 struct\nd512 mean", "qwen3_p0_structured_d512_mean", "#1abc9c"),
        ("P0 inst+str\nd512 res-attn", "qwen3_p0_instruct_structured_d512_res_attn", "#f39c12"),
        ("P0 inst+str\nd512 mean*", "qwen3_p0_instruct_structured_d512_mean_reg", "#e67e22"),
        ("P0 inst+str\nd256 mean*", "qwen3_p0_instruct_structured_d256_mean", "#c0392b"),
    ]
    labels = [x[0] for x in p0_items]
    ndcgs = [_load_split_overall(x[1], "val")["ndcg10"] for x in p0_items]
    colors = [x[2] for x in p0_items]
    y_pos = np.arange(len(p0_items))
    bars = ax.barh(y_pos, ndcgs, color=colors, edgecolor="white", height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.405, 0.4245)
    ax.set_xlabel("Validation Split (val, 11/13) nDCG@10")
    ax.set_title("(a) P0 Frozen Qwen3-0.6B (r=0) Ablation on val")
    ax.axvline(
        _load_split_overall("m6_lora_ent_r8", "val")["ndcg10"],
        color="#8e44ad",
        linestyle="--",
        linewidth=1.1,
        label="M6-lora (r=8) val = 0.4143",
    )
    for bar, val in zip(bars, ndcgs, strict=True):
        ax.text(
            val + 0.0003,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.2,
            fontweight="bold" if val >= 0.419 else "normal",
        )
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Cross-Day Trajectory (val +1d -> test +2d -> E1/E2 +3d Post-Holdout)
    ax = axes[1]
    splits = ["val", "test", "E1", "E2"]
    x = np.arange(len(splits))
    series = [
        ("M6-lora (PR#3 Main)", "m6_lora_ent_r8", "#7f8c8d", "--", "o"),
        ("M7-llm (PR#3 28L 6.9h)", "m7_qwen3_emb_ent_r8", "#2c3e50", "-.", "s"),
        ("P0 Frozen plain (r=0, 2.5m)", "qwen3_p0_plain_d256_mean", "#2e86c1", ":", "^"),
        (
            "P1 LP-FT Top-8 plain (35m/ep)",
            "qwen3_p1_lpft_top8_plain_d256_fullneg",
            "#16a085",
            "-",
            "D",
        ),
        (
            "P1 Top-8 plain lr=5e-5 (35m/ep)",
            "qwen3_p1_top8_plain_d256_lr5e5_fullneg",
            "#e67e22",
            "-",
            "v",
        ),
        (
            "P0 Frozen inst+str d256 (2.5m)",
            "qwen3_p0_instruct_structured_d256_mean",
            "#c0392b",
            "-",
            "*",
        ),
    ]
    for label, exp, col, ls, mk in series:
        ys = [_load_split_overall(exp, sp)["ndcg10"] for sp in splits]
        ax.plot(
            x,
            ys,
            label=label,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.0 if col in {"#c0392b", "#e67e22", "#16a085"} else 1.5,
            markersize=7.5 if mk == "*" else 5.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["val\n11/13 (+1d)", "test\n11/14 (+2d)", "E1*\n11/15 (+3d)", "E2*\n11/15 (+3d)"]
    )
    ax.set_ylabel("Impression-Weighted nDCG@10")
    ax.set_ylim(0.374, 0.447)
    ax.set_title("(b) Cross-Day Trajectory (*Post-Holdout E1/E2)")
    ax.axvspan(1.5, 3.35, color="#fef9e7", alpha=0.55, zorder=0)
    ax.text(2.42, 0.376, "Post-Holdout (E1/E2)", ha="center", fontsize=8, color="#7d6608")
    ax.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, columnspacing=0.8)
    ax.grid(alpha=0.25)

    # Panel C: Reading History Bucket Breakdown on val (fixing Empty & 6+ buckets)
    ax = axes[2]
    buckets = [
        ("bucket_empty", "Empty (0)"),
        ("bucket_short_1_5", "Short (1-5)"),
        ("bucket_long_6_plus", "Long (6+)"),
        ("seen_0", "Unseen Reader"),
    ]
    comp_models = [
        ("M6-lora (r=8)", "m6_lora_ent_r8", "#7f8c8d"),
        ("M7-llm (PR#3)", "m7_qwen3_emb_ent_r8", "#34495e"),
        ("P1 LP-FT plain", "qwen3_p1_lpft_top8_plain_d256_fullneg", "#16a085"),
        ("P0 inst+str d256", "qwen3_p0_instruct_structured_d256_mean", "#c0392b"),
    ]
    bx = np.arange(len(buckets))
    width = 0.19
    for idx, (label, exp, col) in enumerate(comp_models):
        strat = _load_split_strat(exp, "val")
        vals = [float(strat[k]["ndcg10"]) for k, _ in buckets]
        offset = (idx - 1.5) * width
        b_bars = ax.bar(bx + offset, vals, width=width, label=label, color=col, edgecolor="white")
        if idx in (1, 3):
            for bar, v in zip(b_bars, vals, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.004,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=90,
                )
    ax.set_xticks(bx)
    ax.set_xticklabels([lbl for _, lbl in buckets])
    ax.set_ylim(0.22, 0.490)
    ax.set_ylabel("Validation Split (val) nDCG@10")
    ax.set_title("(c) History Buckets & Unseen Reader (val)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path = FIG_DIR / "fig5_qwen3_p0_p1_exploration.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_fig5_qwen3_p0_p1()
