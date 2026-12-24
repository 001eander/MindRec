"""Deterministic temporal splits of `development` and Problem 3 nested impression subsets."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loaders import load_sample_split

TRAIN_DATES: frozenset[str] = frozenset(
    {"2019-11-09", "2019-11-10", "2019-11-11", "2019-11-12"}
)
VAL_DATE = "2019-11-13"
TEST_DATE = "2019-11-14"

DEFAULT_PROBLEM3_FRACTIONS: tuple[float, ...] = (0.15, 0.35, 1.0)
DEFAULT_PROBLEM3_SEEDS: tuple[int, ...] = (20261208, 20261209, 20261210)


def history_bucket(history_length: int) -> str:
    """Map raw Reading History length to canonical stratification bucket."""
    if history_length == 0:
        return "empty"
    if history_length <= 5:
        return "short_1_5"
    return "long_6_plus"


def _assign_phase(date_str: str) -> str:
    if date_str in TRAIN_DATES:
        return "train"
    if date_str == VAL_DATE:
        return "val"
    if date_str == TEST_DATE:
        return "test"
    raise ValueError(f"Unexpected development date outside 2019-11-09..14: {date_str}")


def build_development_splits(data_dir: Path | str) -> dict[str, pd.DataFrame]:
    """Build deterministic `train` / `val` / `test` manifests from `development` only."""
    data_path = Path(data_dir)
    sample_split = load_sample_split(data_path)
    dev_ids = set(
        sample_split.loc[
            (sample_split["source"] == "train") & (sample_split["split"] == "development"),
            "impression_id",
        ].tolist()
    )

    rows: list[dict[str, object]] = []
    beh_path = data_path / "MINDsmall" / "train" / "behaviors.tsv"
    with beh_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            imp_id, user_id, time_str, hist_raw, _ = parts
            if imp_id not in dev_ids:
                continue
            dt = datetime.strptime(time_str, "%m/%d/%Y %I:%M:%S %p")
            date_str = dt.strftime("%Y-%m-%d")
            phase = _assign_phase(date_str)
            hist_len = len(hist_raw.split()) if hist_raw else 0
            rows.append(
                {
                    "source": "train",
                    "impression_id": imp_id,
                    "user_id": user_id,
                    "time": dt.isoformat(),
                    "date": date_str,
                    "phase": phase,
                    "history_length": hist_len,
                    "history_bucket": history_bucket(hist_len),
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(["time", "impression_id"], kind="mergesort").reset_index(drop=True)

    train_users = set(df.loc[df["phase"] == "train", "user_id"].tolist())
    df["seen_user_train"] = df["user_id"].isin(train_users).astype(int)

    return {
        phase: df.loc[df["phase"] == phase].reset_index(drop=True)
        for phase in ("train", "val", "test")
    }


def nested_impression_subsets(
    impression_ids: Iterable[str],
    *,
    fractions: tuple[float, ...] = DEFAULT_PROBLEM3_FRACTIONS,
    seed: int = 20261208,
) -> dict[float, set[str]]:
    """Order-independent nested whole-impression subsets matching baseline `shared.py`."""
    ids = sorted(map(str, impression_ids))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty unique impression IDs")
    if any(not (0.0 < f <= 1.0) for f in fractions):
        raise ValueError("Fractions must lie in (0, 1]")
    perm = np.random.default_rng(seed).permutation(len(ids))
    return {
        float(f): {ids[int(i)] for i in perm[: max(1, int(len(ids) * f))]}
        for f in fractions
    }


def build_problem3_subsets(
    train_impression_ids: Iterable[str],
    *,
    fractions: tuple[float, ...] = DEFAULT_PROBLEM3_FRACTIONS,
    seeds: tuple[int, ...] = DEFAULT_PROBLEM3_SEEDS,
) -> dict[tuple[int, float], set[str]]:
    """Generate `(seed, fraction) -> set[impression_id]` for Problem 3."""
    ids = list(train_impression_ids)
    out: dict[tuple[int, float], set[str]] = {}
    for seed in seeds:
        per_seed = nested_impression_subsets(ids, fractions=fractions, seed=seed)
        for frac, subset in per_seed.items():
            out[(int(seed), float(frac))] = subset
    return out


def save_manifests(data_dir: Path | str, output_dir: Path | str) -> dict[str, Path]:
    """Persist `train`/`val`/`test` manifests and Problem 3 nested subsets to disk."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = build_development_splits(data_dir)
    written: dict[str, Path] = {}
    for phase, df in splits.items():
        path = out_dir / f"{phase}_manifest.csv"
        df.to_csv(path, index=False)
        written[phase] = path

    subsets = build_problem3_subsets(splits["train"]["impression_id"].tolist())
    subset_rows: list[dict[str, object]] = []
    for (seed, frac), ids in sorted(subsets.items()):
        for imp_id in sorted(ids):
            subset_rows.append(
                {
                    "source": "train",
                    "impression_id": imp_id,
                    "fraction": frac,
                    "subset_seed": seed,
                }
            )
    subset_path = out_dir / "problem3_nested_subsets.csv.gz"
    pd.DataFrame(subset_rows).to_csv(subset_path, index=False, compression="gzip")
    written["problem3_subsets"] = subset_path
    return written


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate and persist development split manifests.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="data/manifests")
    args = parser.parse_args()
    written = save_manifests(args.data_dir, args.output_dir)
    for name, path in written.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
