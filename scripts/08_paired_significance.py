#!/usr/bin/env python3
"""Paired statistical significance tests: ENT-ProtDiff vs. 5 baselines (per-protein & per-cell Pearson r)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import load_processed_split


BASELINES = [
    ("cVAE", "cvae"),
    ("MLP", "mlp"),
    ("totalVI", "totalvi"),
    ("Seurat v4", "seurat_v4"),
    ("sciPENN", "scipenn"),
]


def load_pred(pred_dir: Path, stem: str, test_ids: list[str], prot_names: list[str]) -> np.ndarray:
    npy = pred_dir / f"{stem}.npy"
    if npy.exists():
        return np.load(npy).astype(np.float64)
    csv = pred_dir / f"{stem}.csv"
    df = pd.read_csv(csv, index_col=0)
    return df.loc[test_ids, prot_names].to_numpy(dtype=np.float64)


def rowwise_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    yt = y_true - y_true.mean(axis=1, keepdims=True)
    yp = y_pred - y_pred.mean(axis=1, keepdims=True)
    num = np.sum(yt * yp, axis=1)
    den = np.sqrt(np.sum(yt ** 2, axis=1) * np.sum(yp ** 2, axis=1))
    out = np.zeros_like(num, dtype=np.float64)
    valid = den > 1e-12
    out[valid] = num[valid] / den[valid]
    return out


def colwise_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return rowwise_pearson(y_true.T, y_pred.T)


def paired_stats(x_ours: np.ndarray, x_base: np.ndarray) -> dict[str, float]:
    diff = x_ours - x_base
    mean_ours = float(np.mean(x_ours))
    mean_base = float(np.mean(x_base))
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    cohens_d = mean_diff / sd_diff if sd_diff > 1e-12 else 0.0
    t_stat, t_p = stats.ttest_rel(x_ours, x_base, alternative="two-sided")
    try:
        _, w_p = stats.wilcoxon(x_ours, x_base, alternative="two-sided")
    except ValueError:
        w_p = 1.0
    win_rate = float(np.mean(diff > 0))
    return {
        "n": int(len(diff)),
        "ent_protdiff_mean": mean_ours,
        "baseline_mean": mean_base,
        "mean_diff": mean_diff,
        "t_stat": float(t_stat),
        "p_value_ttest": float(t_p),
        "p_value_wilcoxon": float(w_p),
        "cohens_d": float(cohens_d),
        "win_rate": win_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=str, default="data/processed/tonsil_split_seed42")
    parser.add_argument("--out-root", type=str, default="outputs")
    parser.add_argument("--ours-stem", type=str, default="diff_mlp")
    args = parser.parse_args()

    proc_dir = Path(args.processed_dir)
    out_root = Path(args.out_root)
    pred_dir = out_root / "predictions"
    metrics_dir = out_root / "metrics"

    data = load_processed_split(proc_dir)
    split_df = pd.read_csv(proc_dir / "split_cells.csv")
    arrays = np.load(proc_dir / "arrays.npz")
    test_ids = split_df.iloc[arrays["test_idx"]]["cell_id"].tolist()
    prot_names = data["meta"]["protein_names"]
    y_true = data["prot_test_clr"].astype(np.float64)

    ours_pred = load_pred(pred_dir, args.ours_stem, test_ids, prot_names)
    ours_prot_r = colwise_pearson(y_true, ours_pred)
    ours_cell_r = rowwise_pearson(y_true, ours_pred)

    rows = []
    for name, stem in BASELINES:
        base_pred = load_pred(pred_dir, stem, test_ids, prot_names)
        base_prot_r = colwise_pearson(y_true, base_pred)
        base_cell_r = rowwise_pearson(y_true, base_pred)

        st_prot = paired_stats(ours_prot_r, base_prot_r)
        st_cell = paired_stats(ours_cell_r, base_cell_r)
        rows.append({"comparison": f"ENT-ProtDiff vs. {name}", "level": "Per-Protein Pearson r", **st_prot})
        rows.append({"comparison": f"ENT-ProtDiff vs. {name}", "level": "Per-Cell Pearson r", **st_cell})

    df = pd.DataFrame(rows)
    out_csv = metrics_dir / "table_paired_significance.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved paired significance table to {out_csv}")


if __name__ == "__main__":
    main()
