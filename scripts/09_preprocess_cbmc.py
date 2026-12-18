#!/usr/bin/env python3
"""Preprocess classic CBMC 8K CITE-seq (GSE100866, Stoeckius et al. Nat Methods 2017)
into the exact format used by ENT-ProtDiff and all 5 baselines (MLP, cVAE, totalVI, sciPENN, Seurat v4)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io as sp_io
from scipy import sparse
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.transforms import StandardScalerClip, clr_normalize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=str, default="data/raw_aux/cbmc")
    parser.add_argument("--out-dir", type=str, default="data/processed/cbmc_split_seed42")
    parser.add_argument("--exported-dir", type=str, default="data/processed/exported_cbmc")
    parser.add_argument("--n-hvgs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    exp_dir = Path(args.exported_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("Loading GSE100866 CBMC RNA & ADT matrices...")
    rna_df = pd.read_csv(raw_dir / "GSE100866_CBMC_8K_13AB_10X-RNA_umi.csv.gz", index_col=0)
    adt_df = pd.read_csv(raw_dir / "GSE100866_CBMC_8K_13AB_10X-ADT_umi.csv.gz", index_col=0)

    # Align cells
    common_cells = rna_df.columns.intersection(adt_df.columns)
    rna_df = rna_df[common_cells]
    adt_df = adt_df[common_cells]
    print(f"Raw aligned shape: RNA={rna_df.shape} (genes x cells), ADT={adt_df.shape} (prots x cells)")

    # Filter out mouse 3T3 spike-in cells (standard Stoeckius/Seurat CBMC protocol: >=90% human UMI)
    is_human_gene = rna_df.index.str.startswith("HUMAN_")
    is_mouse_gene = rna_df.index.str.startswith("MOUSE_")
    if is_human_gene.sum() > 1000 and is_mouse_gene.sum() > 1000:
        human_umi = rna_df.loc[is_human_gene].sum(axis=0).to_numpy()
        mouse_umi = rna_df.loc[is_mouse_gene].sum(axis=0).to_numpy()
        human_frac = human_umi / np.maximum(human_umi + mouse_umi, 1.0)
        keep_cells = human_frac >= 0.90
        rna_df = rna_df.loc[is_human_gene, keep_cells].copy()
        rna_df.index = rna_df.index.str.replace("^HUMAN_", "", regex=True)
        adt_df = adt_df.loc[:, keep_cells].copy()
        print(f"Retained {int(keep_cells.sum())} human CBMC cells (removed {int((~keep_cells).sum())} mouse/doublet cells)")

    # Keep proteins with non-zero variance (all 13 human antibodies in CBMC)
    adt_mat = adt_df.to_numpy(dtype=np.float32).T  # (N_cells, P)
    prot_names = list(adt_df.index.astype(str))
    keep_p = adt_mat.std(axis=0) > 1e-6
    adt_mat = adt_mat[:, keep_p]
    prot_names = [p for p, k in zip(prot_names, keep_p) if k]

    # Filter genes expressed in at least 3 cells
    rna_csc = sparse.csc_matrix(rna_df.to_numpy(dtype=np.float32))  # (G, N)
    gene_nnz = np.diff(rna_csc.tocsr().indptr)
    keep_g = gene_nnz >= 3
    rna_genes = [g for g, k in zip(rna_df.index.astype(str), keep_g) if k]
    rna_gx_c = rna_csc.tocsr()[keep_g, :].tocsc()  # (G_kept, N)
    rna_csr = rna_gx_c.T.tocsr().astype(np.float32)  # (N, G_kept)
    cell_ids = list(rna_df.columns.astype(str))
    print(f"Cleaned CBMC: {len(cell_ids)} cells, {len(rna_genes)} human genes, {len(prot_names)} proteins: {prot_names}")

    # Assign reproducible RNA Leiden immune cluster labels for stratified split & bio-fidelity eval
    ad_clust = ad.AnnData(X=rna_csr.copy())
    sc.pp.normalize_total(ad_clust, target_sum=1e4)
    sc.pp.log1p(ad_clust)
    sc.pp.highly_variable_genes(ad_clust, n_top_genes=2000, flavor="seurat")
    ad_clust = ad_clust[:, ad_clust.var["highly_variable"]].copy()
    sc.pp.scale(ad_clust, max_value=10.0)
    sc.tl.pca(ad_clust, n_comps=30, random_state=args.seed)
    sc.pp.neighbors(ad_clust, n_neighbors=15, random_state=args.seed)
    sc.tl.leiden(ad_clust, resolution=0.6, random_state=args.seed, key_added="cluster")
    labels = np.array([f"Cluster_{c}" for c in ad_clust.obs["cluster"].astype(str)])

    # Drop tiny clusters (<30 cells) for clean stratified splitting
    vc = pd.Series(labels).value_counts()
    valid_lbls = set(vc[vc >= 30].index)
    keep_c = np.array([l in valid_lbls for l in labels])
    rna_csr = rna_csr[keep_c]
    adt_mat = adt_mat[keep_c]
    cell_ids = [c for c, k in zip(cell_ids, keep_c) if k]
    labels = labels[keep_c]
    print(f"After cluster >=30 filter: {len(cell_ids)} cells across {len(valid_lbls)} immune clusters")

    # Export raw counts in MatrixMarket format for Seurat v4
    sp_io.mmwrite(exp_dir / "rna_counts.mtx", rna_csr.T.tocsc())
    sp_io.mmwrite(exp_dir / "adt_counts.mtx", sparse.csc_matrix(adt_mat.T))
    (exp_dir / "rna_genes.txt").write_text("\n".join(rna_genes) + "\n", encoding="utf-8")
    (exp_dir / "adt_proteins.txt").write_text("\n".join(prot_names) + "\n", encoding="utf-8")
    (exp_dir / "cell_ids.txt").write_text("\n".join(cell_ids) + "\n", encoding="utf-8")

    # Stratified 80 / 10 / 10 split
    idx_all = np.arange(len(cell_ids))
    train_idx, tmp_idx = train_test_split(idx_all, test_size=0.20, stratify=labels, random_state=args.seed)
    val_idx, test_idx = train_test_split(tmp_idx, test_size=0.50, stratify=labels[tmp_idx], random_state=args.seed)

    # Strict train-only HVG selection & scaling
    ad_tr = ad.AnnData(X=rna_csr[train_idx].copy())
    ad_tr.var_names = rna_genes
    sc.pp.normalize_total(ad_tr, target_sum=1e4)
    sc.pp.log1p(ad_tr)
    sc.pp.highly_variable_genes(ad_tr, n_top_genes=args.n_hvgs, flavor="seurat")
    hvg_mask = ad_tr.var["highly_variable"].to_numpy()
    hvg_genes = [g for g, m in zip(rna_genes, hvg_mask) if m]

    def norm_log_hvg(mat: sparse.csr_matrix) -> np.ndarray:
        sub = ad.AnnData(X=mat.copy())
        sc.pp.normalize_total(sub, target_sum=1e4)
        sc.pp.log1p(sub)
        return np.asarray(sub.X[:, hvg_mask].toarray(), dtype=np.float32)

    rna_tr_log = norm_log_hvg(rna_csr[train_idx])
    rna_va_log = norm_log_hvg(rna_csr[val_idx])
    rna_te_log = norm_log_hvg(rna_csr[test_idx])

    rna_scaler = StandardScalerClip(clip_val=10.0).fit(rna_tr_log)
    rna_train = rna_scaler.transform(rna_tr_log)
    rna_val = rna_scaler.transform(rna_va_log)
    rna_test = rna_scaler.transform(rna_te_log)

    adt_clr = clr_normalize(adt_mat)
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

    split_arr = np.full(len(cell_ids), "unassigned", dtype=object)
    split_arr[train_idx] = "train"
    split_arr[val_idx] = "val"
    split_arr[test_idx] = "test"
    split_df = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "fine_label": labels,
            "coarse_label": labels,
            "donor": "CBMC_8K",
            "split": split_arr,
        }
    )
    split_df.to_csv(out_dir / "split_cells.csv", index=False)

    # Save raw HVG AnnData for totalVI & sciPENN (standard filename tonsil_hvg_raw.h5ad)
    obs = split_df.set_index("cell_id").copy()
    for col in obs.columns:
        obs[col] = obs[col].astype(str)
    ad_raw = ad.AnnData(X=rna_csr[:, hvg_mask].copy(), obs=obs, var=pd.DataFrame(index=hvg_genes))
    ad_raw.obsm["protein_counts"] = adt_mat.astype(np.float32)
    ad_raw.obsm["protein_clr"] = adt_clr.astype(np.float32)
    ad_raw.uns["protein_names"] = prot_names
    ad_raw.write_h5ad(out_dir / "tonsil_hvg_raw.h5ad")

    meta = {
        "dataset": "CBMC_8K_GSE100866",
        "n_cells": int(len(cell_ids)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "n_hvgs": int(len(hvg_genes)),
        "n_proteins": int(len(prot_names)),
        "hvg_genes": hvg_genes,
        "protein_names": prot_names,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"CBMC split ready at {out_dir}: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")


if __name__ == "__main__":
    main()
