#!/usr/bin/env python3
"""Within-cell-type surface protein prediction evaluation and Cell-Type Mean Oracle baseline.
Tests whether ENT-ProtDiff captures fine intra-subtype protein variation (e.g., PD-1 within CD8+ T cells)
beyond predicting cell-type averages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import load_processed_split


MODELS = [
    ("ENT-ProtDiff", "diff_mlp"),
    ("cVAE", "cvae"),
    ("MLP", "mlp"),
    ("totalVI", "totalvi"),
    ("Seurat v4", "seurat_v4"),
    ("sciPENN", "scipenn"),
]

# Focal lineage definitions (matching Tonsil 17-class fine_label) and requested key markers
LINEAGE_SPECS = [
    ("CD8 T", ["CD8 T", "Naive CD8 T"], ["CD279-(PD-1)", "CD8", "CD45RA", "CD45RO"]),
    ("CD8 T (effector/mem only)", ["CD8 T"], ["CD279-(PD-1)", "CD8", "CD45RA", "CD45RO"]),
    ("CD4 T", ["CD4 T", "Naive CD4 T"], ["CD4", "CD278-(ICOS)", "CD279-(PD-1)", "CD45RA", "CD45RO"]),
    ("CD4 T (non-naive only)", ["CD4 T"], ["CD4", "CD278-(ICOS)", "CD279-(PD-1)", "CD45RA", "CD45RO"]),
    ("B cells (NBC+GCBC+MBC)", ["NBC", "GCBC", "MBC", "Activated NBC"], ["CD19", "CD20", "CD27", "CD38"]),
    ("GCBC (single subtype)", ["GCBC"], ["CD19", "CD20", "CD27", "CD38"]),
    ("Plasma Cells (PC)", ["PC"], ["CD38", "CD19", "CD27"]),
    ("Myeloid (Mono/Macro+DC)", ["Mono/Macro", "DC"], ["CD14", "HLA-DR", "CD11c"]),
]


def load_pred(pred_dir: Path, stem: str, test_ids: list[str], prot_names: list[str]) -> np.ndarray:
    npy = pred_dir / f"{stem}.npy"
    if npy.exists():
        return np.load(npy).astype(np.float64)
    df = pd.read_csv(pred_dir / f"{stem}.csv", index_col=0)
    return df.loc[test_ids, prot_names].to_numpy(dtype=np.float64)


def safe_corr(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
    if len(yt) < 5 or np.std(yt) < 1e-8 or np.std(yp) < 1e-8:
        return 0.0, 0.0
    r, _ = stats.pearsonr(yt, yp)
    rho, _ = stats.spearmanr(yt, yp)
    return float(r if np.isfinite(r) else 0.0), float(rho if np.isfinite(rho) else 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=str, default="data/processed/tonsil_split_seed42")
    parser.add_argument("--out-root", type=str, default="outputs")
    args = parser.parse_args()

    proc_dir = Path(args.processed_dir)
    out_root = Path(args.out_root)
    pred_dir = out_root / "predictions"
    metrics_dir = out_root / "metrics"

    data = load_processed_split(proc_dir)
    split_df = pd.read_csv(proc_dir / "split_cells.csv")
    arrays = np.load(proc_dir / "arrays.npz")
    tr_idx, te_idx = arrays["train_idx"], arrays["test_idx"]
    y_tr_lbl = split_df.iloc[tr_idx]["fine_label"].astype(str).to_numpy()
    y_te_lbl = split_df.iloc[te_idx]["fine_label"].astype(str).to_numpy()
    test_ids = split_df.iloc[te_idx]["cell_id"].tolist()

    prot_names = data["meta"]["protein_names"]
    p2i = {p: i for i, p in enumerate(prot_names)}
    y_true_tr = data["prot_train_clr"].astype(np.float64)
    y_true_te = data["prot_test_clr"].astype(np.float64)

    # Construct Oracle Cell-Type Mean Baseline (uses true fine_label of each test cell -> training class mean)
    global_mean = y_true_tr.mean(axis=0)
    class_means = {c: y_true_tr[y_tr_lbl == c].mean(axis=0) for c in np.unique(y_tr_lbl)}
    ct_mean_pred = np.vstack([class_means.get(c, global_mean) for c in y_te_lbl])

    preds_map = {"Cell-Type Mean (Oracle Label)": ct_mean_pred}
    for name, stem in MODELS:
        preds_map[name] = load_pred(pred_dir, stem, test_ids, prot_names)

    # 1. Global comparison including Cell-Type Mean Baseline (All 188 + Canonical 19 + Within-17-Subtype Macro Mean)
    canonical = [
        p for p in [
            "CD3", "CD4", "CD8", "CD19", "CD20", "CD38", "CD45RA", "CD45RO",
            "CD279-(PD-1)", "CD278-(ICOS)", "HLA-DR", "CD5", "CD2", "CD21",
            "CD10", "CD138-(Syndecan-1)", "TCR-alpha-beta", "CD40", "CD27",
        ] if p in p2i
    ]
    can_idx = [p2i[p] for p in canonical]

    # Major subtypes with >= 30 test cells for stable within-single-subtype correlation
    vc = pd.Series(y_te_lbl).value_counts()
    eval_subtypes = [c for c, cnt in vc.items() if cnt >= 30]
    print(f"Test subtypes with >=30 cells ({len(eval_subtypes)}): { {c: int(vc[c]) for c in eval_subtypes} }")

    global_rows = []
    for mname, pred in preds_map.items():
        all_r = [safe_corr(y_true_te[:, j], pred[:, j])[0] for j in range(len(prot_names))]
        can_r = [all_r[j] for j in can_idx]
        rmse = float(np.sqrt(np.mean((y_true_te - pred) ** 2)))

        # Strictly within each single fine_label (where Cell-Type Mean is constant -> r = 0!)
        within_all_r, within_can_r, within_can_rho = [], [], []
        for c in eval_subtypes:
            m = y_te_lbl == c
            sub_r = [safe_corr(y_true_te[m, j], pred[m, j])[0] for j in range(len(prot_names))]
            sub_can_r = [safe_corr(y_true_te[m, j], pred[m, j])[0] for j in can_idx]
            sub_can_rho = [safe_corr(y_true_te[m, j], pred[m, j])[1] for j in can_idx]
            within_all_r.append(np.mean(sub_r))
            within_can_r.append(np.mean(sub_can_r))
            within_can_rho.append(np.mean(sub_can_rho))

        global_rows.append(
            {
                "model": mname,
                "global_all188_r": float(np.mean(all_r)),
                "global_can19_r": float(np.mean(can_r)),
                "global_rmse": rmse,
                "within_subtype_all188_r": float(np.mean(within_all_r)),
                "within_subtype_can19_r": float(np.mean(within_can_r)),
                "within_subtype_can19_rho": float(np.mean(within_can_rho)),
            }
        )
    gdf = pd.DataFrame(global_rows)
    gdf.to_csv(metrics_dir / "table_within_celltype_summary.csv", index=False)
    print("\n=== Global vs. Strictly Within-Subtype Protein Prediction (vs. Oracle Cell-Type Mean) ===")
    print(gdf.to_string(index=False))

    # 2. Detailed focal lineage x marker table
    detail_rows = []
    for lineage_name, fine_list, markers in LINEAGE_SPECS:
        mask = np.isin(y_te_lbl, fine_list)
        n_sub = int(mask.sum())
        for prot in markers:
            if prot not in p2i:
                continue
            j = p2i[prot]
            row = {"lineage": lineage_name, "n_cells": n_sub, "protein": prot}
            for mname, pred in preds_map.items():
                r, rho = safe_corr(y_true_te[mask, j], pred[mask, j])
                row[f"{mname}_r"] = r
                row[f"{mname}_rho"] = rho
            detail_rows.append(row)
    ddf = pd.DataFrame(detail_rows)
    ddf.to_csv(metrics_dir / "table_within_celltype_markers.csv", index=False)
    print("\n=== Focal Within-Lineage Marker Pearson r ===")
    r_cols = ["lineage", "n_cells", "protein"] + [f"{m}_r" for m in preds_map.keys()]
    print(ddf[r_cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
