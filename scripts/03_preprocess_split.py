#!/usr/bin/env python3
"""Leakage-free preprocessing and splitting for Human Tonsil Atlas CITE-seq."""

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
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.transforms import StandardScalerClip, clr_normalize


ISOTYPE_KEYWORDS = ("isotype", "igg1", "igg2a", "igg2b", "igg2c", "igm-ctrl", "mouse-igg", "rat-igg")


def pick_annotation_columns(meta: pd.DataFrame) -> tuple[str, str, str | None]:
    """Heuristically identify fine-grained annotation, coarse annotation, and donor column."""
    cols = list(meta.columns)
    lower = {c.lower(): c for c in cols}

    fine_candidates = [
        "annotation_20230508",
        "annotation_20220215",
        "annotation_level_2",
        "cell_type_fine",
        "subpopulation",
        "predicted.celltype.l2",
        "cell_type",
        "annotation_level_1",
    ]
    coarse_candidates = [
        "annotation_level_1",
        "annotation_figure_1",
        "cell_type_coarse",
        "predicted.celltype.l1",
        "lineage",
    ]
    donor_candidates = [
        "donor_id",
        "donor",
        "patient",
        "sample_id",
        "gem_id",
        "library_name",
        "orig.ident",
    ]

    fine_col = next((lower[c] for c in fine_candidates if c in lower), None)
    coarse_col = next((lower[c] for c in coarse_candidates if c in lower), None)
    donor_col = next((lower[c] for c in donor_candidates if c in lower), None)

    if fine_col is None:
        # Fallback: categorical column with 5..100 unique values
        for c in cols:
            if c == "cell_id":
                continue
            nunq = meta[c].nunique(dropna=True)
            if 5 <= nunq <= 120 and meta[c].dtype == object:
                fine_col = c
                break
    if coarse_col is None:
        coarse_col = fine_col
    assert fine_col is not None, f"Could not identify cell-type annotation column in {cols}"
    return fine_col, coarse_col, donor_col


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/tonsil_default.yaml")
    parser.add_argument("--fine-col", type=str, default=None)
    parser.add_argument("--coarse-col", type=str, default=None)
    parser.add_argument("--donor-col", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    exp_dir = Path(cfg["data"]["exported_dir"])
    out_dir = Path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading exported matrices from:", exp_dir)
    # Matrix Market files from R are (features x cells); transpose to (cells x features)
    rna_csr = sp_io.mmread(exp_dir / "rna_counts.mtx").T.tocsr().astype(np.float32)
    adt_csr = sp_io.mmread(exp_dir / "adt_counts.mtx").T.tocsr().astype(np.float32)
    genes = [line.strip() for line in open(exp_dir / "rna_genes.txt", encoding="utf-8") if line.strip()]
    proteins = [line.strip() for line in open(exp_dir / "adt_proteins.txt", encoding="utf-8") if line.strip()]
    cell_ids = [line.strip() for line in open(exp_dir / "cell_ids.txt", encoding="utf-8") if line.strip()]
    meta = pd.read_csv(exp_dir / "cell_metadata.csv")
    assert len(cell_ids) == rna_csr.shape[0] == adt_csr.shape[0] == len(meta)

    fine_col, coarse_col, donor_col = pick_annotation_columns(meta)
    if args.fine_col:
        fine_col = args.fine_col
    if args.coarse_col:
        coarse_col = args.coarse_col
    if args.donor_col:
        donor_col = args.donor_col
    print(f"Annotation columns -> fine: {fine_col} ({meta[fine_col].nunique()} classes) | "
          f"coarse: {coarse_col} ({meta[coarse_col].nunique()} classes) | donor: {donor_col}")

    # Verify CLR equivalence against Seurat output before filtering proteins
    adt_dense_all = adt_csr.toarray()
    adt_clr_all = clr_normalize(adt_dense_all)
    check_file = exp_dir / "seurat_clr_check100.csv"
    if check_file.exists():
        seu_clr = pd.read_csv(check_file, index_col=0).to_numpy(dtype=np.float32)
        max_diff = float(np.max(np.abs(adt_clr_all[: seu_clr.shape[0]] - seu_clr)))
        print(f"Seurat vs Python CLR max absolute diff (100 cells): {max_diff:.6e}")

    # Filter out cells with missing fine labels or ultra-rare classes (< min_cells_per_class)
    fine_series = meta[fine_col].astype(str).fillna("NA")
    min_cells = int(cfg["data"].get("min_cells_per_class", 30))
    vc = fine_series.value_counts()
    valid_labels = set(vc[vc >= min_cells].index) - {"NA", "nan", "None"}
    cell_mask = fine_series.isin(valid_labels).to_numpy()
    print(f"Retaining {cell_mask.sum()}/{len(cell_mask)} cells across {len(valid_labels)} fine immune subtypes "
          f"(min_cells={min_cells}).")

    rna_csr = rna_csr[cell_mask]
    adt_dense = adt_dense_all[cell_mask]
    meta = meta.loc[cell_mask].reset_index(drop=True)
    cell_ids = [c for c, m in zip(cell_ids, cell_mask) if m]

    # Filter isotype controls if configured
    prot_keep = np.ones(len(proteins), dtype=bool)
    if cfg["data"].get("filter_isotypes", True):
        for i, p in enumerate(proteins):
            pl = p.lower()
            if any(k in pl for k in ISOTYPE_KEYWORDS):
                prot_keep[i] = False
    # Also remove zero-variance proteins
    prot_std_raw = adt_dense.std(axis=0)
    prot_keep &= prot_std_raw > 1e-6
    removed_prots = [p for p, k in zip(proteins, prot_keep) if not k]
    proteins = [p for p, k in zip(proteins, prot_keep) if k]
    adt_dense = adt_dense[:, prot_keep]
    print(f"Retained {len(proteins)} surface proteins (removed {len(removed_prots)}: {removed_prots[:10]})")

    # Compute leakage-free within-cell CLR on kept proteins
    adt_clr = clr_normalize(adt_dense)

    # Stratified train / val / test split by fine immune subpopulation
    fine_labels = meta[fine_col].astype(str).to_numpy()
    coarse_labels = meta[coarse_col].astype(str).to_numpy()
    val_ratio = float(cfg["data"]["val_ratio"])
    test_ratio = float(cfg["data"]["test_ratio"])

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    train_idx, temp_idx = next(sss1.split(np.zeros(len(fine_labels)), fine_labels))
    rel_test = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
    val_rel, test_rel = next(sss2.split(np.zeros(len(temp_idx)), fine_labels[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    print(f"Split sizes -> train: {len(train_idx)} | val: {len(val_idx)} | test: {len(test_idx)}")

    # Strict train-only RNA preprocessing: normalize_total(1e4) -> log1p -> Top 2000 HVGs -> train-fit Z-score
    adata_train = ad.AnnData(X=rna_csr[train_idx].copy())
    adata_train.var_names = genes
    sc.pp.normalize_total(adata_train, target_sum=1e4)
    sc.pp.log1p(adata_train)
    n_hvgs = int(cfg["data"]["n_hvgs"])
    sc.pp.highly_variable_genes(adata_train, n_top_genes=n_hvgs, flavor="seurat")
    hvg_mask = adata_train.var["highly_variable"].to_numpy()
    hvg_genes = [g for g, m in zip(genes, hvg_mask) if m]
    print(f"Selected {len(hvg_genes)} HVGs strictly on training cells.")

    def norm_log1p_hvg(csr_mat: sparse.csr_matrix) -> np.ndarray:
        sub_ad = ad.AnnData(X=csr_mat.copy())
        sc.pp.normalize_total(sub_ad, target_sum=1e4)
        sc.pp.log1p(sub_ad)
        return np.asarray(sub_ad.X[:, hvg_mask].toarray(), dtype=np.float32)

    rna_train_log = norm_log1p_hvg(rna_csr[train_idx])
    rna_val_log = norm_log1p_hvg(rna_csr[val_idx])
    rna_test_log = norm_log1p_hvg(rna_csr[test_idx])

    rna_scaler = StandardScalerClip(clip_val=float(cfg["data"].get("clip_rna_z", 10.0))).fit(rna_train_log)
    rna_train = rna_scaler.transform(rna_train_log)
    rna_val = rna_scaler.transform(rna_val_log)
    rna_test = rna_scaler.transform(rna_test_log)

    # Protein internal standardization fit strictly on training CLR values
    prot_train_clr = adt_clr[train_idx]
    prot_val_clr = adt_clr[val_idx]
    prot_test_clr = adt_clr[test_idx]
    prot_scaler = StandardScalerClip(clip_val=None).fit(prot_train_clr)
    prot_train_scaled = prot_scaler.transform(prot_train_clr)
    prot_val_scaled = prot_scaler.transform(prot_val_clr)
    prot_test_scaled = prot_scaler.transform(prot_test_clr)

    # Save numpy arrays for PyTorch models
    np.savez_compressed(
        out_dir / "arrays.npz",
        rna_train=rna_train,
        rna_val=rna_val,
        rna_test=rna_test,
        prot_train_scaled=prot_train_scaled,
        prot_val_scaled=prot_val_scaled,
        prot_test_scaled=prot_test_scaled,
        prot_train_clr=prot_train_clr,
        prot_val_clr=prot_val_clr,
        prot_test_clr=prot_test_clr,
        prot_mean=prot_scaler.mean_,
        prot_std=prot_scaler.std_,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    # Save unified split CSV for Seurat v4 & downstream analysis
    split_tag = np.full(len(cell_ids), "unassigned", dtype=object)
    split_tag[train_idx] = "train"
    split_tag[val_idx] = "val"
    split_tag[test_idx] = "test"
    # Merge optional ultra-fine CD4 T-cell annotations (annotation_figure_2) if present
    cd4_meta_path = exp_dir / "cd4_t_metadata.csv"
    cd4_fine_map: dict[str, str] = {}
    if cd4_meta_path.exists():
        cd4_df = pd.read_csv(cd4_meta_path)
        if "cell_id" in cd4_df.columns and "annotation_figure_2" in cd4_df.columns:
            cd4_fine_map = dict(zip(cd4_df["cell_id"].astype(str), cd4_df["annotation_figure_2"].astype(str)))

    split_df = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "split": split_tag,
            "fine_label": fine_labels,
            "coarse_label": coarse_labels,
            "cd4_fine_label": [cd4_fine_map.get(c, "NA") for c in cell_ids],
            "donor": meta[donor_col].astype(str).to_numpy() if donor_col else "donor_0",
        }
    )
    split_df.to_csv(out_dir / "split_cells.csv", index=False)

    # Save compact H5AD with raw HVG RNA counts + raw ADT counts + CLR + split for totalVI / sciPENN
    adata_raw = ad.AnnData(
        X=rna_csr[:, hvg_mask].tocsr(),
        obs=split_df.set_index("cell_id"),
        var=pd.DataFrame(index=hvg_genes),
    )
    adata_raw.obsm["protein_counts"] = adt_dense.astype(np.float32)
    adata_raw.obsm["protein_clr"] = adt_clr.astype(np.float32)
    adata_raw.uns["protein_names"] = proteins
    adata_raw.write_h5ad(out_dir / "tonsil_hvg_raw.h5ad")

    # Save metadata json
    donor_counts = split_df["donor"].value_counts().to_dict()
    metadata = {
        "seed": seed,
        "n_cells_total": len(cell_ids),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "n_hvgs": len(hvg_genes),
        "n_proteins": len(proteins),
        "hvg_genes": hvg_genes,
        "protein_names": proteins,
        "fine_col": fine_col,
        "coarse_col": coarse_col,
        "donor_col": donor_col,
        "donor_counts": donor_counts,
        "fine_label_counts": split_df["fine_label"].value_counts().to_dict(),
        "coarse_label_counts": split_df["coarse_label"].value_counts().to_dict(),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Saved processed split successfully to:", out_dir)
    print("Donor distribution:", donor_counts)


if __name__ == "__main__":
    main()
