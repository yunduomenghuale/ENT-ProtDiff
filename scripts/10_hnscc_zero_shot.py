#!/usr/bin/env python3
"""Zero-shot otolaryngology clinical translation case study:
Apply Tonsil-trained ENT-ProtDiff directly to public HNSCC TIL scRNA-seq (GSE139324, Cillo et al. Immunity 2020)
to impute missing surface proteins (CD3, CD4, CD8, CD19, CD279/PD-1, CD45RA, CD45RO, HLA-DR, CD38),
quantify cognate mRNA-protein biological concordance, and generate publication Fig 6."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import torch
from scipy import io as sp_io
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_helpers import build_backbone_from_ckpt
from src.data.transforms import StandardScalerClip

sns.set_theme(style="white", context="paper", font_scale=1.15)


def load_10x_sample(sample_dir: Path, sample_name: str) -> ad.AnnData:
    with gzip.open(sample_dir / "barcodes.tsv.gz", "rt") as f:
        barcodes = [f"{sample_name}_{l.strip()}" for l in f if l.strip()]
    with gzip.open(sample_dir / "genes.tsv.gz", "rt") as f:
        rows = [l.strip().split("\t") for l in f if l.strip()]
    gene_names = [r[1] if len(r) > 1 else r[0] for r in rows]
    with gzip.open(sample_dir / "matrix.mtx.gz", "rb") as f:
        mat = sp_io.mmread(f).T.tocsr().astype(np.float32)  # (cells, genes)
    adata = ad.AnnData(X=mat, obs=pd.DataFrame({"sample": sample_name}, index=barcodes), var=pd.DataFrame(index=gene_names))
    adata.var_names_make_unique()
    return adata


def reconstruct_tonsil_rna_scaler(tonsil_proc_dir: Path) -> tuple[StandardScalerClip, list[str], list[str], np.ndarray, np.ndarray]:
    """Reconstruct exact training-set RNA StandardScalerClip & protein scaler from tonsil_split_seed42."""
    raw_ad = ad.read_h5ad(tonsil_proc_dir / "tonsil_hvg_raw.h5ad")
    arrays = np.load(tonsil_proc_dir / "arrays.npz")
    meta = json.load(open(tonsil_proc_dir / "metadata.json", encoding="utf-8"))
    train_idx = arrays["train_idx"]

    ad_tr = ad.AnnData(X=raw_ad.X[train_idx].copy())
    sc.pp.normalize_total(ad_tr, target_sum=1e4)
    sc.pp.log1p(ad_tr)
    x_tr = ad_tr.X.toarray() if sparse.issparse(ad_tr.X) else np.asarray(ad_tr.X, dtype=np.float32)
    rna_scaler = StandardScalerClip(clip_val=10.0).fit(x_tr)
    return rna_scaler, list(meta["hvg_genes"]), list(meta["protein_names"]), arrays["prot_mean"], arrays["prot_std"]


def annotate_hnscc_tils(adata: ad.AnnData) -> np.ndarray:
    """Assign clean immune cell types to HNSCC TIL Leiden clusters using canonical markers."""
    marker_sets = {
        "CD8+ T / Exhausted TIL": ["CD3D", "CD3E", "CD8A", "CD8B", "GZMB", "PDCD1", "LAG3", "NKG7"],
        "CD4+ T / Treg": ["CD3D", "CD3E", "CD4", "IL7R", "FOXP3", "IL2RA", "CTLA4"],
        "NK / Cytotoxic NKT": ["GNLY", "KLRD1", "KLRF1", "NKG7", "NCAM1", "PRF1"],
        "B Cells": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1"],
        "Plasma Cells": ["MZB1", "SDC1", "IGHG1", "JCHAIN", "XBP1"],
        "Myeloid / Macrophage": ["LYZ", "CD14", "CD68", "C1QA", "CST3", "S100A8", "FCGR3A", "HLA-DRA"],
    }
    # Score each cluster by mean z-scored marker expression
    x_log = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    g2i = {g: i for i, g in enumerate(adata.var_names)}
    clusters = adata.obs["leiden"].astype(str).to_numpy()
    unique_c = sorted(set(clusters), key=lambda s: int(s))

    # Pre-standardize all markers globally
    all_m = sorted({g for gs in marker_sets.values() for g in gs if g in g2i})
    m_z = {}
    for g in all_m:
        v = x_log[:, g2i[g]].astype(np.float64)
        s = v.std()
        m_z[g] = (v - v.mean()) / (s if s > 1e-6 else 1.0)

    c_to_lbl = {}
    for c in unique_c:
        mask = clusters == c
        best_lbl, best_score = "Other Immune", -1e9
        scores = {}
        for lbl, gs in marker_sets.items():
            present = [g for g in gs if g in m_z]
            sc_val = float(np.mean([m_z[g][mask].mean() for g in present])) if present else -1e9
            scores[lbl] = sc_val
            if sc_val > best_score:
                best_score = sc_val
                best_lbl = lbl
        # Disambiguate NK/NKT vs CD8 T by CD3D/CD3E presence
        if best_lbl == "NK / Cytotoxic NKT" and "CD3D" in m_z and m_z["CD3D"][mask].mean() > 0.3:
            best_lbl = "CD8+ T / Exhausted TIL"
        c_to_lbl[c] = best_lbl
        print(f"  Cluster {c:>2s} (n={mask.sum():4d}) -> {best_lbl:22s} | top scores: " +
              ", ".join(f"{k.split()[0]}={v:.2f}" for k, v in sorted(scores.items(), key=lambda t: -t[1])[:3]))

    return np.array([c_to_lbl[c] for c in clusters])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hnscc-dir", type=str, default="data/raw_aux/hnscc")
    parser.add_argument("--tonsil-dir", type=str, default="data/processed/tonsil_split_seed42")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/diff_mlp.pt")
    parser.add_argument("--out-dir", type=str, default="outputs_hnscc")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    # 1. Load HNSCC TIL samples
    sample_dirs = sorted([p for p in Path(args.hnscc_dir).iterdir() if p.is_dir() and (p / "matrix.mtx.gz").exists()])
    print(f"Loading {len(sample_dirs)} HNSCC TIL patients from {args.hnscc_dir}...")
    ads = [load_10x_sample(sd, sd.name) for sd in sample_dirs]
    adata = ad.concat(ads, join="inner", label="patient", keys=[sd.name for sd in sample_dirs])
    print(f"Concatenated HNSCC TIL raw matrix: {adata.shape}")

    # Standard QC (keep real immune cells: >=200 genes, <=20% mito)
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    keep = (adata.obs["n_genes_by_counts"] >= 200) & (adata.obs["pct_counts_mt"] <= 20.0)
    adata = adata[keep].copy()
    print(f"After QC (>=200 genes, <=20% MT): {adata.shape[0]} HNSCC TIL cells across {len(sample_dirs)} patients")

    # Normalize full transcriptome (exact same target_sum=1e4 + log1p as Tonsil training)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # 2. Align to Tonsil 2,000 HVGs & apply exact Tonsil training RNA scaler
    rna_scaler, tonsil_hvgs, prot_names, prot_mean, prot_std = reconstruct_tonsil_rna_scaler(Path(args.tonsil_dir))
    g2i = {g: i for i, g in enumerate(adata.var_names)}
    matched = sum(1 for g in tonsil_hvgs if g in g2i)
    print(f"Gene overlap with Tonsil 2,000 HVGs: {matched} / {len(tonsil_hvgs)} ({100.0*matched/len(tonsil_hvgs):.1f}%)")

    x_full = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    x_hvg = np.zeros((adata.shape[0], len(tonsil_hvgs)), dtype=np.float32)
    for j, g in enumerate(tonsil_hvgs):
        if g in g2i:
            x_hvg[:, j] = x_full[:, g2i[g]]
    x_scaled = rna_scaler.transform(x_hvg)

    # 3. Zero-shot single-step surface protein prediction with Tonsil-trained ENT-ProtDiff
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    backbone, diffusion = build_backbone_from_ckpt(ckpt, device)
    backbone.eval()

    t0 = time.perf_counter()
    preds_scaled = []
    with torch.no_grad():
        for i in range(0, len(x_scaled), 1024):
            rb = torch.as_tensor(x_scaled[i : i + 1024], dtype=torch.float32, device=device)
            out = diffusion.sample_single_step(rb, init="zero", model_override=backbone)
            preds_scaled.append(out.cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    pred_clr = np.concatenate(preds_scaled, axis=0) * prot_std + prot_mean
    print(f"Zero-shot predicted {pred_clr.shape[1]} surface proteins for {pred_clr.shape[0]} HNSCC TIL cells in {elapsed:.3f}s!")

    # 4. UMAP & immune cell-type annotation on HNSCC TIL transcriptome (pure sklearn + umap + igraph/leidenalg)
    ad_vis = adata.copy()
    sc.pp.highly_variable_genes(ad_vis, n_top_genes=2000, flavor="seurat")
    x_vis = ad_vis[:, ad_vis.var["highly_variable"]].X
    x_vis = x_vis.toarray() if sparse.issparse(x_vis) else np.asarray(x_vis, dtype=np.float32)
    x_vis = np.clip((x_vis - x_vis.mean(axis=0, keepdims=True)) / np.maximum(x_vis.std(axis=0, keepdims=True), 1e-6), -10.0, 10.0)

    from sklearn.decomposition import PCA
    from sklearn.neighbors import kneighbors_graph
    import igraph as ig
    import leidenalg
    import umap

    x_pca = PCA(n_components=30, random_state=args.seed).fit_transform(x_vis)
    xy_umap = umap.UMAP(n_neighbors=15, min_dist=0.35, random_state=args.seed).fit_transform(x_pca)
    knn = kneighbors_graph(x_pca, n_neighbors=15, mode="connectivity", include_self=False)
    knn = sparse.csr_matrix(knn)
    knn_sym = (knn + knn.T)
    knn_sym.data[:] = 1.0
    rows, cols = sparse.triu(knn_sym, k=1).nonzero()
    g = ig.Graph(n=len(x_pca), edges=list(zip(rows.tolist(), cols.tolist())), directed=False)
    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, resolution_parameter=0.5, seed=args.seed)

    adata.obsm["X_umap"] = xy_umap
    adata.obs["leiden"] = np.array([str(c) for c in part.membership])
    adata.obs["cell_type"] = annotate_hnscc_tils(adata)

    # 5. Quantitative biological validation: cognate mRNA vs zero-shot predicted surface protein correlation
    p2i = {p: i for i, p in enumerate(prot_names)}
    cognate_pairs = [
        ("CD3", "CD3D", "Pan-T cell marker"),
        ("CD4", "CD4", "Helper T cell marker"),
        ("CD8", "CD8A", "Cytotoxic T cell marker"),
        ("CD19", "MS4A1", "B cell lineage marker"),
        ("CD279-(PD-1)", "PDCD1", "Immune checkpoint / exhaustion"),
        ("CD278-(ICOS)", "ICOS", "T cell activation / Treg"),
        ("HLA-DR", "HLA-DRA", "Antigen presentation (MHC-II)"),
        ("CD38", "CD38", "Plasma / activated immune"),
        ("CD27", "CD27", "Memory T/B marker"),
        ("CD45RO", "PTPRC", "Memory/effector isoform (CD45RO)"),
        ("CD45RA", "CCR7", "Naive/central memory state"),
    ]
    val_rows = []
    import math
    n_cells = len(pred_clr)
    df_deg = n_cells - 2
    for pname, gname, role in cognate_pairs:
        if pname in p2i and gname in g2i:
            pv = pred_clr[:, p2i[pname]].astype(np.float64)
            gv = x_full[:, g2i[gname]].astype(np.float64)
            r, _ = stats.pearsonr(pv, gv)
            rho, _ = stats.spearmanr(pv, gv)
            t_val = float(r) * math.sqrt(df_deg / max(1.0 - float(r) ** 2, 1e-15))
            log10_p = (math.log(2.0) + float(stats.t.logsf(abs(t_val), df_deg))) / math.log(10.0)
            if log10_p < -300:
                p_str = "< 1e-300"
                p_num = 0.0
            else:
                exp = math.floor(log10_p)
                mant = 10.0 ** (log10_p - exp)
                p_str = f"{mant:.2f}e{exp:+d}"
                p_num = 10.0 ** log10_p
            val_rows.append(
                {
                    "predicted_protein": pname,
                    "cognate_mRNA": gname,
                    "biological_role": role,
                    "pearson_r": float(r),
                    "spearman_rho": float(rho),
                    "t_stat": float(t_val),
                    "log10_p": float(log10_p),
                    "p_value": float(p_num),
                    "p_exact_str": p_str,
                    "mean_pred_clr": float(pv.mean()),
                    "p95_pred_clr": float(np.percentile(pv, 95)),
                }
            )
    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(out_dir / "metrics" / "hnscc_cognate_validation.csv", index=False)
    print("\n=== HNSCC Zero-Shot Predicted Protein vs. Cognate mRNA Validation ===")
    print(val_df.to_string(index=False))

    # Mean predicted protein by HNSCC TIL immune cell type
    key_prots = [p for p in ["CD3", "CD4", "CD8", "CD19", "CD279-(PD-1)", "CD45RO", "CD45RA", "HLA-DR", "CD38"] if p in p2i]
    ct_df = pd.DataFrame({p: pred_clr[:, p2i[p]] for p in key_prots})
    ct_df["cell_type"] = adata.obs["cell_type"].to_numpy()
    ct_summary = ct_df.groupby("cell_type").mean()
    ct_summary["n_cells"] = ct_df.groupby("cell_type").size()
    ct_summary.to_csv(out_dir / "metrics" / "hnscc_celltype_protein_means.csv")
    print("\n=== Mean Zero-Shot Predicted Surface Protein CLR by HNSCC TIL Subtype ===")
    print(ct_summary.round(3).to_string())

    # 6. Publication Fig 6: 2 x 4 UMAP panel (Cell Types + 7 key imputed surface proteins)
    plot_prots = [
        ("CD3", "Predicted CD3 (Pan-T)"),
        ("CD8", "Predicted CD8 (Cytotoxic TIL)"),
        ("CD4", "Predicted CD4 (Helper T / Treg)"),
        ("CD19", "Predicted CD19 (Tumor-Infiltrating B)"),
        ("CD279-(PD-1)", "Predicted PD-1 / CD279 (Exhaustion)"),
        ("CD45RO", "Predicted CD45RO (Effector/Memory)"),
        ("CD45RA", "Predicted CD45RA (Naive State)"),
    ]
    plot_prots = [(p, t) for p, t in plot_prots if p in p2i]

    xy = adata.obsm["X_umap"]
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.8), dpi=240)
    axes = axes.ravel()

    # Panel 0: Cell Type Annotation
    ax0 = axes[0]
    ct_palette = {
        "CD8+ T / Exhausted TIL": "#D62728",
        "CD4+ T / Treg": "#1F77B4",
        "NK / Cytotoxic NKT": "#9467BD",
        "B Cells": "#2CA02C",
        "Plasma Cells": "#8C564B",
        "Myeloid / Macrophage": "#FF7F0E",
        "Other Immune": "#7F7F7F",
    }
    cts = adata.obs["cell_type"].to_numpy()
    for ct in sorted(set(cts)):
        m = cts == ct
        ax0.scatter(xy[m, 0], xy[m, 1], s=2.2, alpha=0.72, color=ct_palette.get(ct, "#7F7F7F"),
                    label=f"{ct} ({m.sum():,})", rasterized=True)
    ax0.set_title(f"HNSCC TIL Microenvironment (n={len(cts):,}, 6 Patients)", fontweight="bold", fontsize=10.5)
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.set_xlabel("UMAP 1")
    ax0.set_ylabel("UMAP 2")
    ax0.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.88, markerscale=3.2)

    # Panels 1..7: Zero-shot predicted surface proteins
    for ax, (pname, title) in zip(axes[1:], plot_prots):
        vals = pred_clr[:, p2i[pname]]
        vmin, vmax = np.percentile(vals, 2), np.percentile(vals, 98)
        order = np.argsort(vals)
        sc_m = ax.scatter(xy[order, 0], xy[order, 1], c=vals[order], cmap="viridis",
                          s=2.2, alpha=0.85, vmin=vmin, vmax=vmax, rasterized=True)
        cbar = plt.colorbar(sc_m, ax=ax, fraction=0.042, pad=0.02)
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label("Pred CLR", fontsize=7.5)
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")

    fig.suptitle(
        "Zero-Shot Surface Protein Imputation on Head & Neck Squamous Cell Carcinoma TILs (GSE139324) via Tonsil-Trained ENT-ProtDiff",
        fontweight="bold",
        fontsize=12.5,
        y=1.01,
    )
    plt.tight_layout()
    out_fig = out_dir / "figures" / "fig6_hnscc_translation.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved HNSCC clinical translation figure to {out_fig}")


if __name__ == "__main__":
    main()
