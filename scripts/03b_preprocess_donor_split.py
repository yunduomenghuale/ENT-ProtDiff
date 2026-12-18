#!/usr/bin/env python3
"""Create a strict Donor-Held-Out (cross-donor generalization) split if multiple donors exist."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
from scipy import io as sp_io
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.transforms import StandardScalerClip, clr_normalize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-processed-dir", type=str, default="data/processed/tonsil_split_seed42")
    parser.add_argument("--exported-dir", type=str, default="data/processed/exported")
    parser.add_argument("--out-dir", type=str, default="data/processed/tonsil_donor_heldout")
    parser.add_argument("--config", type=str, default="configs/tonsil_default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_dir = Path(args.base_processed_dir)
    exp_dir = Path(args.exported_dir)
    out_dir = Path(args.out_dir)

    split_df = pd.read_csv(base_dir / "split_cells.csv")
    with open(base_dir / "metadata.json", "r", encoding="utf-8") as f:
        base_meta = json.load(f)

    donor_vc = split_df["donor"].value_counts()
    if len(donor_vc) < 3:
        print(f"Only {len(donor_vc)} unique donor/batch values ({donor_vc.to_dict()}); skipping donor-held-out split.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    # Pick a donor with ~15-30% of cells as test donor, and next smallest as val donor
    donors_sorted = donor_vc.index.tolist()
    total_cells = len(split_df)
    target_n = 0.20 * total_cells
    test_donor = min(donors_sorted, key=lambda d: abs(donor_vc[d] - target_n))
    remaining = [d for d in donors_sorted if d != test_donor]
    val_donor = min(remaining, key=lambda d: abs(donor_vc[d] - 0.12 * total_cells))
    train_donors = [d for d in remaining if d != val_donor]

    print(f"Donor-held-out split -> test_donor={test_donor} ({donor_vc[test_donor]} cells) | "
          f"val_donor={val_donor} ({donor_vc[val_donor]} cells) | "
          f"train_donors={train_donors} ({sum(donor_vc[d] for d in train_donors)} cells)")

    # Reload full raw exported matrices aligned to kept cells & proteins
    rna_csr = sp_io.mmread(exp_dir / "rna_counts.mtx").T.tocsr().astype(np.float32)
    adt_csr = sp_io.mmread(exp_dir / "adt_counts.mtx").T.tocsr().astype(np.float32)
    all_genes = [line.strip() for line in open(exp_dir / "rna_genes.txt", encoding="utf-8") if line.strip()]
    all_prots = [line.strip() for line in open(exp_dir / "adt_proteins.txt", encoding="utf-8") if line.strip()]
    all_cells = [line.strip() for line in open(exp_dir / "cell_ids.txt", encoding="utf-8") if line.strip()]

    cell_to_pos = {c: i for i, c in enumerate(all_cells)}
    prot_to_pos = {p: i for i, p in enumerate(all_prots)}
    kept_cell_pos = np.array([cell_to_pos[c] for c in split_df["cell_id"]], dtype=np.int64)
    kept_prot_pos = np.array([prot_to_pos[p] for p in base_meta["protein_names"]], dtype=np.int64)

    rna_csr = rna_csr[kept_cell_pos]
    adt_dense = adt_csr[kept_cell_pos].toarray()[:, kept_prot_pos]
    adt_clr = clr_normalize(adt_dense)

    train_idx = np.where(split_df["donor"].isin(train_donors).to_numpy())[0]
    val_idx = np.where((split_df["donor"] == val_donor).to_numpy())[0]
    test_idx = np.where((split_df["donor"] == test_donor).to_numpy())[0]

    # Strict train-donor-only HVG selection & scaling
    adata_tr = ad.AnnData(X=rna_csr[train_idx].copy())
    adata_tr.var_names = all_genes
    sc.pp.normalize_total(adata_tr, target_sum=1e4)
    sc.pp.log1p(adata_tr)
    sc.pp.highly_variable_genes(adata_tr, n_top_genes=int(cfg["data"]["n_hvgs"]), flavor="seurat")
    hvg_mask = adata_tr.var["highly_variable"].to_numpy()
    hvg_genes = [g for g, m in zip(all_genes, hvg_mask) if m]

    def norm_log_hvg(mat: sparse.csr_matrix) -> np.ndarray:
        sub = ad.AnnData(X=mat.copy())
        sc.pp.normalize_total(sub, target_sum=1e4)
        sc.pp.log1p(sub)
        return np.asarray(sub.X[:, hvg_mask].toarray(), dtype=np.float32)

    rna_tr_log = norm_log_hvg(rna_csr[train_idx])
    rna_va_log = norm_log_hvg(rna_csr[val_idx])
    rna_te_log = norm_log_hvg(rna_csr[test_idx])

    rna_scaler = StandardScalerClip(clip_val=float(cfg["data"].get("clip_rna_z", 10.0))).fit(rna_tr_log)
    rna_train = rna_scaler.transform(rna_tr_log)
    rna_val = rna_scaler.transform(rna_va_log)
    rna_test = rna_scaler.transform(rna_te_log)

    prot_train_clr, prot_val_clr, prot_test_clr = adt_clr[train_idx], adt_clr[val_idx], adt_clr[test_idx]
    prot_scaler = StandardScalerClip(clip_val=None).fit(prot_train_clr)

    np.savez_compressed(
        out_dir / "arrays.npz",
        rna_train=rna_train,
        rna_val=rna_val,
        rna_test=rna_test,
        prot_train_scaled=prot_scaler.transform(prot_train_clr),
        prot_val_scaled=prot_scaler.transform(prot_val_clr),
        prot_test_scaled=prot_scaler.transform(prot_test_clr),
        prot_train_clr=prot_train_clr,
        prot_val_clr=prot_val_clr,
        prot_test_clr=prot_test_clr,
        prot_mean=prot_scaler.mean_,
        prot_std=prot_scaler.std_,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    new_split = split_df.copy()
    new_split["split"] = "unassigned"
    new_split.iloc[train_idx, new_split.columns.get_loc("split")] = "train"
    new_split.iloc[val_idx, new_split.columns.get_loc("split")] = "val"
    new_split.iloc[test_idx, new_split.columns.get_loc("split")] = "test"
    new_split.to_csv(out_dir / "split_cells.csv", index=False)

    new_meta = dict(base_meta)
    new_meta.update(
        {
            "split_type": "donor_held_out",
            "train_donors": train_donors,
            "val_donor": val_donor,
            "test_donor": test_donor,
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "hvg_genes": hvg_genes,
        }
    )
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(new_meta, f, indent=2)
    print("Saved donor-held-out split to:", out_dir)


if __name__ == "__main__":
    main()
