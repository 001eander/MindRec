"""Generate publication-quality figures for Phase 2-4 directly from saved experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load_val(exp: str) -> dict[str, float]:
    p = RUNS_DIR / exp / "metrics.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        return {k: float(v) for k, v in d["val_overall"].items()}
    p2 = RUNS_DIR / exp / "val_metrics.json"
    d = json.loads(p2.read_text(encoding="utf-8"))
    return {k: float(v) for k, v in d["overall"].items()}


def _load_split(exp: str, split: str) -> dict[str, dict[str, float]]:
    if split == "val":
        p = RUNS_DIR / exp / "metrics.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return d["val_stratified"]
        d = json.loads((RUNS_DIR / exp / "val_metrics.json").read_text(encoding="utf-8"))
        return d["stratified"]
    d = json.loads((RUNS_DIR / exp / f"{split}_metrics.json").read_text(encoding="utf-8"))
    return d["stratified"]


def _load_ridge_val() -> dict[str, float]:
    df = pd.read_csv(
        REPO_ROOT / "archive/baseline/runs/full384/impression_metrics.csv", encoding="utf-8-sig"
    )
    sub = df.loc[df["model"] == "ridge_interaction"]
    return {m: float(sub[m].mean()) for m in ("auc", "mrr", "ndcg5", "ndcg10")}


def make_fig1_ablation() -> None:
    ridge = _load_ridge_val()
    items = [
        ("Ridge\n(P1 Base)", ridge["ndcg10"], ridge["auc"], "#7f8c8d"),
        (
            "M0\nLinear BCE",
            _load_val("m0_linear_bce")["ndcg10"],
            _load_val("m0_linear_bce")["auc"],
            "#95a5a6",
        ),
        (
            "M1\n+Listwise",
            _load_val("m1_linear_listwise")["ndcg10"],
            _load_val("m1_linear_listwise")["auc"],
            "#5dade2",
        ),
        (
            "M2-attn\n(Reg)",
            _load_val("m2_target_attn_reg")["ndcg10"],
            _load_val("m2_target_attn_reg")["auc"],
            "#a569bd",
        ),
        (
            "M2-mean\n(Bi-Enc)",
            _load_val("m2_neural_mean")["ndcg10"],
            _load_val("m2_neural_mean")["auc"],
            "#2e86c1",
        ),
        (
            "M_static*\n(+Entity)",
            _load_val("m2_mean_entity_only")["ndcg10"],
            _load_val("m2_mean_entity_only")["auc"],
            "#16a085",
        ),
        (
            "M6-adapter\n(r=8)",
            _load_val("m6_adapter_ent_r8")["ndcg10"],
            _load_val("m6_adapter_ent_r8")["auc"],
            "#d35400",
        ),
        (
            "M6-lora\n(r=8)*",
            _load_val("m6_lora_ent_r8")["ndcg10"],
            _load_val("m6_lora_ent_r8")["auc"],
            "#c0392b",
        ),
        (
            "M7-llm\n(Qwen3-0.6B)",
            _load_val("m7_qwen3_emb_ent_r8")["ndcg10"],
            _load_val("m7_qwen3_emb_ent_r8")["auc"],
            "#2c3e50",
        ),
    ]
    labels = [x[0] for x in items]
    ndcgs = [x[1] for x in items]
    aucs = [x[2] for x in items]
    colors = [x[3] for x in items]
    x = np.arange(len(items))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    b1 = ax1.bar(x, ndcgs, color=colors, width=0.65, edgecolor="white")
    ax1.axhline(ridge["ndcg10"], color="#7f8c8d", linestyle="--", linewidth=1, alpha=0.7)
    ax1.set_ylim(0.382, 0.421)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5, rotation=15, ha="right")
    ax1.set_ylabel("Validation nDCG@10 (2019-11-13)")
    ax1.set_title("(a) Progressive Ablation — Validation nDCG@10")
    for rect, val in zip(b1, ndcgs, strict=True):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.0008,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    b2 = ax2.bar(x, aucs, color=colors, width=0.65, edgecolor="white")
    ax2.axhline(ridge["auc"], color="#7f8c8d", linestyle="--", linewidth=1, alpha=0.7)
    ax2.set_ylim(0.635, 0.690)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5, rotation=15, ha="right")
    ax2.set_ylabel("Validation AUC (2019-11-13)")
    ax2.set_title("(b) Progressive Ablation — Validation AUC")
    for rect, val in zip(b2, aucs, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.001,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_phase2_ablation.png", dpi=300)
    plt.close(fig)


def make_fig2_lora_rank_and_history() -> None:
    ranks = [0, 2, 4, 8, 16, 32]
    rank_exps = [
        "m2_mean_entity_only",
        "m6_lora_ent_r2",
        "m6_lora_ent_r4",
        "m6_lora_ent_r8",
        "m6_lora_ent_r16",
        "m6_lora_ent_r32",
    ]
    ndcgs = [_load_val(e)["ndcg10"] for e in rank_exps]
    aucs = [_load_val(e)["auc"] for e in rank_exps]
    adp = _load_val("m6_adapter_ent_r8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    idx = np.arange(len(ranks))
    l1 = ax1.plot(idx, ndcgs, marker="o", linewidth=2.2, color="#c0392b", label="M6-lora (nDCG@10)")
    l2 = ax1.axhline(
        adp["ndcg10"],
        color="#d35400",
        linestyle="--",
        linewidth=1.4,
        label=f"M6-adapter r=8 ({adp['ndcg10']:.4f})",
    )
    for i, val in zip(idx, ndcgs, strict=True):
        dy = -14 if i in {1, 2, 3} else 8
        ax1.annotate(
            f"{val:.4f}",
            (i, val),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            fontsize=8,
            color="#922b21",
            fontweight="bold" if i == 3 else "normal",
        )
    ax1.set_xticks(idx)
    ax1.set_xticklabels([f"r={r}" for r in ranks])
    ax1.set_ylim(0.404, 0.417)
    ax1.set_xlabel("LoRA Rank Constraint r (r=0: Frozen M_static*)")
    ax1.set_ylabel("Validation nDCG@10", color="#c0392b")
    ax1.set_title("(a) Bias-Variance Curve over LoRA Rank r")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax1_r = ax1.twinx()
    l3 = ax1_r.plot(
        idx, aucs, marker="s", linestyle="-.", linewidth=1.6, color="#2980b9", label="M6-lora (AUC)"
    )
    ax1_r.set_ylabel("Validation AUC", color="#2980b9")
    ax1_r.set_ylim(0.668, 0.686)
    ax1_r.spines["top"].set_visible(False)
    lines = [*l1, l2, *l3]
    ax1.legend(
        lines, [str(ln.get_label()) for ln in lines], loc="lower left", frameon=False, fontsize=8
    )

    # Panel (b): full vs last5
    hist_models = [
        ("M0\nLinear", "m0_linear_bce", "m0_linear_bce_last5"),
        ("M2-attn\n(Reg)", "m2_target_attn_reg", "m2_target_attn_reg_last5"),
        ("M2-mean", "m2_neural_mean", "m2_neural_mean_last5"),
        ("M_static*\n(+Entity)", "m2_mean_entity_only", "m2_mean_entity_only_last5"),
        ("M6-lora\n(r=8)", "m6_lora_ent_r8", "m6_lora_ent_r8_last5"),
    ]
    x = np.arange(len(hist_models))
    w = 0.35
    full_v = [_load_val(a)["ndcg10"] for _, a, _ in hist_models]
    last_v = [_load_val(b)["ndcg10"] for _, _, b in hist_models]

    ax2.bar(x - w / 2, full_v, width=w, color="#1f618d", label="Full Reading History")
    ax2.bar(x + w / 2, last_v, width=w, color="#85c1e9", label="Last-5 History (history[-5:])")
    for i, (fv, lv) in enumerate(zip(full_v, last_v, strict=True)):
        ax2.text(
            i,
            fv + 0.0015,
            f"+{fv - lv:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#154360",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in hist_models])
    ax2.set_ylim(0.350, 0.432)
    ax2.set_ylabel("Validation nDCG@10 (2019-11-13)")
    ax2.set_title("(b) Full vs. Last-5 Reading History across Architectures")
    ax2.legend(loc="upper left", frameon=False)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_lora_rank_and_history.png", dpi=300)
    plt.close(fig)


def make_fig3_phase3_learning_curves() -> None:
    def stats(names: list[str]) -> tuple[float, float]:
        vals = [_load_val(n)["ndcg10"] for n in names]
        return float(np.mean(vals)), float(np.std(vals, ddof=0))

    fracs = [15, 35, 100]
    m0 = [
        stats(["p3_m0_f15_s08", "p3_m0_f15_s09", "p3_m0_f15_s10"]),
        stats(["p3_m0_f35_s08", "p3_m0_f35_s09", "p3_m0_f35_s10"]),
        stats(["m0_linear_bce", "p3_m0_f100_s09", "p3_m0_f100_s10"]),
    ]
    mst = [
        stats(["p3_mstatic_f15_s08", "p3_mstatic_f15_s09", "p3_mstatic_f15_s10"]),
        stats(["p3_mstatic_f35_s08", "p3_mstatic_f35_s09", "p3_mstatic_f35_s10"]),
        stats(["m2_mean_entity_only", "p3_mstatic_f100_s09", "p3_mstatic_f100_s10"]),
    ]
    lora = [
        stats(["p3_lora_unadj_f15_s08", "p3_lora_unadj_f15_s09", "p3_lora_unadj_f15_s10"]),
        stats(["p3_lora_unadj_f35_s08", "p3_lora_unadj_f35_s09", "p3_lora_unadj_f35_s10"]),
        stats(["p3_lora_f100_s08", "p3_lora_f100_s09", "p3_lora_f100_s10"]),
    ]
    adj_frozen_15 = stats(
        ["p3_adj_frozen_ent_f15_s08", "p3_adj_frozen_ent_f15_s09", "p3_adj_frozen_ent_f15_s10"]
    )
    adj_frozen_35 = stats(
        ["p3_adj_frozen_ent_f35_s08", "p3_adj_frozen_ent_f35_s09", "p3_adj_frozen_ent_f35_s10"]
    )
    adj_r2_15 = stats(
        ["p3_lora_adj_r2_f15_s08", "p3_lora_adj_r2_f15_s09", "p3_lora_adj_r2_f15_s10"]
    )
    adj_r4_35 = stats(
        ["p3_lora_adj_r4_f35_s08", "p3_lora_adj_r4_f35_s09", "p3_lora_adj_r4_f35_s10"]
    )
    noent_15 = stats(
        ["p3_mstatic_noent_f15_s08", "p3_mstatic_noent_f15_s09", "p3_mstatic_noent_f15_s10"]
    )
    noent_35 = stats(
        ["p3_mstatic_noent_f35_s08", "p3_mstatic_noent_f35_s09", "p3_mstatic_noent_f35_s10"]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for series, label, color, marker in [
        (m0, "M0 (Linear BCE)", "#7f8c8d", "^"),
        (mst, "M_static* (Frozen + Entity)", "#16a085", "s"),
        (lora, "M6-lora r=8 (Unadjusted)", "#c0392b", "o"),
    ]:
        means = np.array([s[0] for s in series])
        stds = np.array([s[1] for s in series])
        ax1.errorbar(
            fracs,
            means,
            yerr=stds,
            marker=marker,
            linewidth=2.0,
            capsize=4,
            color=color,
            label=label,
        )
    ax1.scatter(
        [15],
        [adj_frozen_15[0]],
        marker="*",
        s=160,
        color="#f39c12",
        zorder=5,
        label=f"15% Adjusted (Frozen+Reg: {adj_frozen_15[0]:.4f})",
    )
    ax1.set_xticks(fracs)
    ax1.set_xticklabels(["15%\n(2,898)", "35%\n(6,762)", "100%\n(19,321)"])
    ax1.set_xlabel("Retained Training Impressions (Nested Subsets x 3 Seeds)")
    ax1.set_ylabel("Validation nDCG@10 (mean ± std)")
    ax1.set_title("(a) Sample-Size Learning Curves & 15% Crossover")
    ax1.set_ylim(0.365, 0.418)
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=False, fontsize=8)

    # Panel (b): 15% & 35% adjustment comparison
    cats = ["15% Subset (2,898)", "35% Subset (6,762)"]
    x = np.arange(2)
    w = 0.19
    bars_spec = [
        ("Unadj. LoRA r=8", [lora[0][0], lora[1][0]], [lora[0][1], lora[1][1]], "#c0392b"),
        (
            "Shrunk LoRA (r=2 / r=4)",
            [adj_r2_15[0], adj_r4_35[0]],
            [adj_r2_15[1], adj_r4_35[1]],
            "#e67e22",
        ),
        (
            "Frozen + Strong Reg + KG",
            [adj_frozen_15[0], adj_frozen_35[0]],
            [adj_frozen_15[1], adj_frozen_35[1]],
            "#16a085",
        ),
        (
            "Frozen (No Entity KG)",
            [noent_15[0], noent_35[0]],
            [noent_15[1], noent_35[1]],
            "#7f8c8d",
        ),
    ]
    for k, (lbl, mvals, svals, col) in enumerate(bars_spec):
        offset = (k - 1.5) * w
        rects = ax2.bar(
            x + offset, mvals, yerr=svals, width=w, color=col, capsize=3, label=lbl, alpha=0.92
        )
        for r, mv, sv in zip(rects, mvals, svals, strict=True):
            ax2.text(
                r.get_x() + r.get_width() / 2,
                mv + sv + 0.0008,
                f"{mv:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0.378, 0.416)
    ax2.set_ylabel("Validation nDCG@10 (3-Seed mean ± std)")
    ax2.set_title("(b) Small-Sample Regularization & Entity KG Ablation")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_phase3_learning_curves.png", dpi=300)
    plt.close(fig)


def make_fig4_temporal_and_holdout() -> None:
    splits = ["val", "test", "E1", "E2"]
    split_labels = [
        "val\n(11/13, +1d)",
        "test\n(11/14, +2d)",
        "E1 Mixed\n(11/15, +3d)",
        "E2 Cold-Start\n(11/15, +3d)",
    ]
    models = [
        ("M0 (Linear BCE)", "m0_linear_bce", "#7f8c8d", "^", "--"),
        ("M_static* (Frozen+Entity)", "m2_mean_entity_only", "#16a085", "s", "-"),
        ("M6-adapter (r=8)", "m6_adapter_ent_r8", "#d35400", "d", ":"),
        ("M6-lora (r=8, Locked)", "m6_lora_ent_r8", "#c0392b", "o", "-"),
        ("M7-llm (Qwen3-0.6B)", "m7_qwen3_emb_ent_r8", "#2c3e50", "P", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5))
    x = np.arange(len(splits))
    for lbl, exp, col, mk, ls in models:
        vals = [_load_split(exp, sp)["overall"]["ndcg10"] for sp in splits]
        lw = 2.4 if exp in {"m6_lora_ent_r8", "m7_qwen3_emb_ent_r8"} else 1.7
        ax1.plot(x, vals, marker=mk, linestyle=ls, linewidth=lw, color=col, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(split_labels)
    ax1.set_ylim(0.352, 0.420)
    ax1.set_ylabel("nDCG@10")
    ax1.set_title("(a) Temporal Generalization Trajectory (11/13 → 11/15)")
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", frameon=False, fontsize=8)

    # Panel (b): E1 & E2 final holdout comparison across history buckets for locked M6-lora vs M_static* vs M7-llm vs M0
    slices = [
        ("E1\nOverall", "E1", "overall"),
        ("E1\nSeen", "E1", "seen_1"),
        ("E1\nUnseen", "E1", "seen_0"),
        ("E2\nCold-Start", "E2", "overall"),
        ("E2\nEmpty Hist", "E2", "bucket_empty"),
        ("E2\nLong 6+", "E2", "bucket_long_6_plus"),
    ]
    xb = np.arange(len(slices))
    w = 0.20
    bar_models = [
        ("M0 Linear", "m0_linear_bce", "#95a5a6"),
        ("M_static*", "m2_mean_entity_only", "#16a085"),
        ("M6-lora (Locked)", "m6_lora_ent_r8", "#c0392b"),
        ("M7-llm (Qwen3)", "m7_qwen3_emb_ent_r8", "#2c3e50"),
    ]
    for k, (lbl, exp, col) in enumerate(bar_models):
        vals = [_load_split(exp, sp)[sk]["ndcg10"] for _, sp, sk in slices]
        ax2.bar(xb + (k - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in slices], fontsize=8.5)
    ax2.set_ylim(0.280, 0.434)
    ax2.set_ylabel("Final Holdout nDCG@10")
    ax2.set_title("(b) Final Holdout Breakdown: E1 (Mixed) & E2 (Cold-Start)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper center", ncol=2, frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_temporal_and_holdout.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_ablation()
    make_fig2_lora_rank_and_history()
    make_fig3_phase3_learning_curves()
    make_fig4_temporal_and_holdout()
    print("Generated 4 figures in", FIG_DIR)
