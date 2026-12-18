#!/usr/bin/env python3
"""Zero-Shot Validation on Real HNSCC Paired scRNA-seq + BD AbSeq Surface Proteins (GSE140042).
Applies Tonsil-trained ENT-ProtDiff, cVAE, and MLP zero-shot (zero fine-tuning) to 5 independent HNSCC patients
with real measured AbSeq surface protein UMI counts, and benchmarks against real cognate mRNA."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import torch
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_helpers import build_backbone_from_ckpt
from src.data.transforms import StandardScalerClip, clr_normalize
from src.models.baselines import ConditionalVAE, MLPRegressor

sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)


# Explicit 1-to-1 antibody mapping: AbSeq prefix -> Tonsil 188 TotalSeq protein name
ABSEQ_TO_TONSIL = {
    "CD3": "CD3",
    "CD4": "CD4",
    "CD8": "CD8",
    "CD19": "CD19",
    "CD20": "CD20",
    "CD21": "CD21",
    "CD24": "CD24",
    "CD25": "CD25",
    "CD27": "CD27",
    "CD28": "CD28",
    "CD31": "CD31",
    "CD33": "CD33",
    "CD34": "CD34",
    "CD38": "CD38",
    "CD39": "CD39",
    "CD40": "CD40",
    "CD45": "CD45",
    "CD45RA": "CD45RA",
    "CD45RO": "CD45RO",
    "CD49f": "CD49f",
    "CD5": "CD5",
    "CD54": "CD54",
    "CD56": "CD56-(NCAM)",
    "CD69": "CD69",
    "CD7": "CD7",
    "CD80": "CD80",
    "CD85j": "CD85j-(ILT2)",
    "CD86": "CD86",
    "CD90": "CD90-(Thy1)",
    "CD94": "CD94",
    "CD95": "CD95-(Fas)",
    "CD10": "CD10",
    "CD103": "CD103-(Integrin-alphaE)",
    "CD11b": "CD11b",
    "CD11c": "CD11c",
    "CD123": "CD123",
    "CD127": "CD127-(IL-7Ralpha)",
    "CD133": "CD133",
    "CD14": "CD14",
    "CD152": "CD152-(CTLA-4)",
    "CD154": "CD154",
    "CD16": "CD16",
    "CD161": "CD161",
    "CD178": "CD178-(Fas-L)",
    "CD185": "CD185-(CXCR5)",
    "CD194": "CD194-(CCR4)",
    "CD196": "CD196-(CCR6)",
    "CD197": "CD197-(CCR7)",
    "CD1c": "CD1c",
    "CD273": "CD273--(B7-DC--PD-L2)",
    "CD274": "CD274-(B7-H1--PD-L1)",
    "CD275": "CD275-(B7-H2--ICOSL)",
    "CD278": "CD278-(ICOS)",
    "CD279": "CD279-(PD-1)",
    "CD326": "CD326-(Ep-CAM)",
    "IgD": "IgD",
    "PDPN": "Podoplanin",
    "TCRgd": "TCR-gamma-delta",
    "Tim3": "CD366-(Tim-3)",
}


def load_10x_h5(h5_path: Path) -> ad.AnnData:
    """Read CellRanger v2/v3 10x HDF5 matrix cleanly."""
    try:
        adata = sc.read_10x_h5(str(h5_path))
        adata.var_names_make_unique()
        return adata
    except Exception:
        with h5py.File(h5_path, "r") as f:
            top = list(f.keys())[0]
            g = f[top]
            data = g["data"][:]
            indices = g["indices"][:]
            indptr = g["indptr"][:]
            shape = tuple(g["shape"][:])
            barcodes = [b.decode("utf-8") for b in g["barcodes"][:]]
            if "features" in g and "name" in g["features"]:
                genes = [x.decode("utf-8") for x in g["features"]["name"][:]]
            else:
                genes = [x.decode("utf-8") for x in g["gene_names"][:]]
            mat = sparse.csc_matrix((data, indices, indptr), shape=shape).T.tocsr().astype(np.float32)
            adata = ad.AnnData(X=mat, obs=pd.DataFrame(index=barcodes), var=pd.DataFrame(index=genes))
            adata.var_names_make_unique()
            return adata


def reconstruct_tonsil_scalers(tonsil_dir: Path):
    raw_ad = ad.read_h5ad(tonsil_dir / "tonsil_hvg_raw.h5ad")
    arrays = np.load(tonsil_dir / "arrays.npz")
    meta = json.load(open(tonsil_dir / "metadata.json", encoding="utf-8"))
    tr = arrays["train_idx"]
    ad_tr = ad.AnnData(X=raw_ad.X[tr].copy())
    sc.pp.normalize_total(ad_tr, target_sum=1e4)
    sc.pp.log1p(ad_tr)
    x_tr = ad_tr.X.toarray() if sparse.issparse(ad_tr.X) else np.asarray(ad_tr.X, dtype=np.float32)
    rna_scaler = StandardScalerClip(clip_val=10.0).fit(x_tr)
    return rna_scaler, list(meta["hvg_genes"]), list(meta["protein_names"]), arrays["prot_mean"], arrays["prot_std"], arrays


def fit_or_load_tonsil_baselines(tonsil_dir: Path, arrays, device: torch.device) -> dict[str, torch.nn.Module]:
    """Train matched Tonsil MLP and cVAE baselines (Pure MSE / standard ELBO, ~15s each) for fair zero-shot HNSCC eval."""
    ckpt_dir = Path("outputs/checkpoints")
    rna_tr = torch.as_tensor(arrays["rna_train"], dtype=torch.float32)
    prot_tr = torch.as_tensor(arrays["prot_train_scaled"], dtype=torch.float32)
    rna_va = torch.as_tensor(arrays["rna_val"], dtype=torch.float32, device=device)
    prot_va_clr = arrays["prot_val_clr"]
    p_mean, p_std = arrays["prot_mean"], arrays["prot_std"]
    rna_dim, prot_dim = rna_tr.shape[1], prot_tr.shape[1]

    models = {}
    for name in ["mlp", "cvae"]:
        p = ckpt_dir / f"{name}_zeroshot_ref.pt"
        if name == "mlp":
            net = MLPRegressor(rna_dim=rna_dim, prot_dim=prot_dim, hidden_dims=(512, 256, 128), dropout=0.15).to(device)
        else:
            net = ConditionalVAE(rna_dim=rna_dim, prot_dim=prot_dim, cond_dim=128, latent_dim=64, hidden_dim=512, dropout=0.1).to(device)
        if p.exists():
            net.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            net.eval()
            models[name] = net
            continue

        torch.manual_seed(42)
        ds = torch.utils.data.TensorDataset(rna_tr, prot_tr)
        dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True, drop_last=True)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        best_r, best_st = -1.0, None
        for ep in range(1, 61):
            net.train()
            for rb, pb in dl:
                rb, pb = rb.to(device), pb.to(device)
                opt.zero_grad(set_to_none=True)
                if name == "mlp":
                    loss = torch.nn.functional.mse_loss(net(rb), pb)
                else:
                    loss, _ = net.loss(rb, pb, beta=0.05 * min(1.0, ep / 10.0), lambda_corr=0.25)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                vp = net(rna_va) if name == "mlp" else net.predict(rna_va)
                vp_clr = vp.cpu().numpy() * p_std + p_mean
                rs = [stats.pearsonr(prot_va_clr[:, j], vp_clr[:, j])[0] for j in range(prot_dim) if np.std(prot_va_clr[:, j]) > 1e-6]
                mr = float(np.nanmean(rs))
                if mr > best_r:
                    best_r = mr
                    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_st)
        torch.save(best_st, p)
        net.eval()
        models[name] = net
        print(f"Trained & cached Tonsil reference {name} for zero-shot HNSCC eval (val_r={best_r:.4f})")
    return models


def safe_corr(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
    if len(yt) < 10 or np.std(yt) < 1e-8 or np.std(yp) < 1e-8:
        return np.nan, np.nan
    r, _ = stats.pearsonr(yt, yp)
    rho, _ = stats.spearmanr(yt, yp)
    return float(r), float(rho)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gse-dir", type=str, default="data/raw_aux/gse140042")
    parser.add_argument("--tonsil-dir", type=str, default="data/processed/tonsil_split_seed42")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/diff_mlp.pt")
    parser.add_argument("--out-dir", type=str, default="outputs_hnscc_abseq")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rna_scaler, tonsil_hvgs, tonsil_prots, prot_mean, prot_std, arrays = reconstruct_tonsil_scalers(Path(args.tonsil_dir))
    t_p2i = {p: i for i, p in enumerate(tonsil_prots)}

    # Load Tonsil-trained ENT-ProtDiff + reference MLP & cVAE
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    backbone, diffusion = build_backbone_from_ckpt(ckpt, device)
    backbone.eval()
    ref_baselines = fit_or_load_tonsil_baselines(Path(args.tonsil_dir), arrays, device)

    sample_dirs = sorted([p for p in Path(args.gse_dir).iterdir() if p.is_dir() and (p / "abseq.csv.gz").exists()])
    print(f"Found {len(sample_dirs)} paired HNSCC RNA+AbSeq patients in {args.gse_dir}")

    patient_rows = []
    protein_rows = []
    pooled_obs: dict[str, list[np.ndarray]] = {}
    pooled_pred: dict[str, list[np.ndarray]] = {}

    for sd in sample_dirs:
        sname = sd.name
        adata = load_10x_h5(sd / "rna.h5")
        ab_df = pd.read_csv(sd / "abseq.csv.gz", index_col=0).fillna(0.0)
        # Align barcodes (handle optional -1 suffix differences)
        common_bc = adata.obs_names.intersection(ab_df.index)
        if len(common_bc) == 0:
            adata.obs_names = pd.Index([b.split("-")[0] for b in adata.obs_names])
            ab_df.index = pd.Index([str(b).split("-")[0] for b in ab_df.index])
            common_bc = adata.obs_names.intersection(ab_df.index)
        adata = adata[common_bc].copy()
        ab_df = ab_df.loc[common_bc].copy()

        # Standard QC
        adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
        keep = (adata.obs["n_genes_by_counts"] >= 200) & (adata.obs["pct_counts_mt"] <= 20.0)
        adata = adata[keep].copy()
        ab_df = ab_df.loc[adata.obs_names].copy()

        # Normalize RNA identically to Tonsil training
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        x_full = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
        g2i = {g: i for i, g in enumerate(adata.var_names)}
        hvg_overlap = sum(1 for g in tonsil_hvgs if g in g2i)

        x_hvg = np.zeros((adata.shape[0], len(tonsil_hvgs)), dtype=np.float32)
        for j, g in enumerate(tonsil_hvgs):
            if g in g2i:
                x_hvg[:, j] = x_full[:, g2i[g]]
        x_scaled = rna_scaler.transform(x_hvg)

        # Ground-truth AbSeq CLR (exact Seurat margin=2 over full AbSeq panel of this patient)
        ab_raw = np.maximum(ab_df.to_numpy(dtype=np.float32), 0.0)
        ab_clr = clr_normalize(ab_raw)

        # Map shared antibodies between this patient's AbSeq panel and Tonsil 188-protein panel
        shared = []
        seen_tonsil = set()
        for col_idx, col_name in enumerate(ab_df.columns):
            parts = str(col_name).split("|")
            ab_short = parts[0]
            ab_gene = parts[1] if len(parts) > 1 else ab_short
            t_name = ABSEQ_TO_TONSIL.get(ab_short)
            if t_name and t_name in t_p2i and t_name not in seen_tonsil:
                seen_tonsil.add(t_name)
                shared.append((ab_short, ab_gene, t_name, col_idx, t_p2i[t_name]))

        # Zero-shot predictions from all 3 Tonsil-trained neural models
        preds_all = {}
        with torch.no_grad():
            for mname in ["ENT-ProtDiff", "cVAE", "MLP"]:
                outs = []
                for i in range(0, len(x_scaled), 1024):
                    rb = torch.as_tensor(x_scaled[i : i + 1024], dtype=torch.float32, device=device)
                    if mname == "ENT-ProtDiff":
                        o = diffusion.sample_single_step(rb, init="zero", model_override=backbone)
                    elif mname == "cVAE":
                        o = ref_baselines["cvae"].predict(rb)
                    else:
                        o = ref_baselines["mlp"](rb)
                    outs.append(o.cpu().numpy())
                preds_all[mname] = np.concatenate(outs, axis=0) * prot_std + prot_mean

        # Evaluate each model & Cognate mRNA against REAL measured AbSeq surface proteins
        per_model_r = {m: [] for m in ["ENT-ProtDiff", "cVAE", "MLP", "Cognate mRNA"]}
        per_model_rho = {m: [] for m in ["ENT-ProtDiff", "cVAE", "MLP", "Cognate mRNA"]}

        for ab_short, ab_gene, t_name, ab_j, t_j in shared:
            y_obs = ab_clr[:, ab_j].astype(np.float64)
            # Filter out totally dead antibodies in this sample
            if np.std(y_obs) < 1e-5:
                continue
            r_ent, rho_ent = safe_corr(y_obs, preds_all["ENT-ProtDiff"][:, t_j].astype(np.float64))
            r_cvae, rho_cvae = safe_corr(y_obs, preds_all["cVAE"][:, t_j].astype(np.float64))
            r_mlp, rho_mlp = safe_corr(y_obs, preds_all["MLP"][:, t_j].astype(np.float64))
            if ab_gene in g2i:
                r_mrna, rho_mrna = safe_corr(y_obs, x_full[:, g2i[ab_gene]].astype(np.float64))
            else:
                r_mrna, rho_mrna = np.nan, np.nan

            for m, rv, rhov in [
                ("ENT-ProtDiff", r_ent, rho_ent),
                ("cVAE", r_cvae, rho_cvae),
                ("MLP", r_mlp, rho_mlp),
                ("Cognate mRNA", r_mrna, rho_mrna),
            ]:
                if np.isfinite(rv):
                    per_model_r[m].append(rv)
                    per_model_rho[m].append(rhov)

            protein_rows.append(
                {
                    "patient": sname,
                    "n_cells": int(adata.shape[0]),
                    "abseq_marker": ab_short,
                    "cognate_gene": ab_gene,
                    "tonsil_protein": t_name,
                    "abseq_p95_umi": float(np.percentile(ab_raw[:, ab_j], 95)),
                    "ENT_ProtDiff_r": r_ent,
                    "ENT_ProtDiff_rho": rho_ent,
                    "cVAE_r": r_cvae,
                    "cVAE_rho": rho_cvae,
                    "MLP_r": r_mlp,
                    "MLP_rho": rho_mlp,
                    "Cognate_mRNA_r": r_mrna,
                    "Cognate_mRNA_rho": rho_mrna,
                }
            )
            pooled_obs.setdefault(ab_short, []).append(y_obs)
            pooled_pred.setdefault(ab_short, []).append(preds_all["ENT-ProtDiff"][:, t_j].astype(np.float64))

        prow = {
            "patient": sname,
            "n_cells": int(adata.shape[0]),
            "hvg_overlap": hvg_overlap,
            "n_shared_proteins": len(shared),
        }
        for m in ["ENT-ProtDiff", "cVAE", "MLP", "Cognate mRNA"]:
            prow[f"{m}_mean_r"] = float(np.nanmean(per_model_r[m]))
            prow[f"{m}_mean_rho"] = float(np.nanmean(per_model_rho[m]))
        patient_rows.append(prow)
        print(
            f"  [{sname:15s}] n={adata.shape[0]:4d} | HVGs={hvg_overlap}/2000 | shared={len(shared):2d} | "
            f"ENT-ProtDiff r={prow['ENT-ProtDiff_mean_r']:.4f} (rho={prow['ENT-ProtDiff_mean_rho']:.4f}) | "
            f"cVAE r={prow['cVAE_mean_r']:.4f} | MLP r={prow['MLP_mean_r']:.4f} | mRNA r={prow['Cognate mRNA_mean_r']:.4f}"
        )

    pat_df = pd.DataFrame(patient_rows)
    prot_df = pd.DataFrame(protein_rows)
    pat_df.to_csv(out_dir / "metrics" / "gse140042_per_patient_zeroshot.csv", index=False)
    prot_df.to_csv(out_dir / "metrics" / "gse140042_per_protein_zeroshot.csv", index=False)

    # Aggregated per-protein mean across all patients where measured
    agg_prot = (
        prot_df.groupby(["abseq_marker", "cognate_gene", "tonsil_protein"], as_index=False)
        .agg(
            n_patients=("patient", "count"),
            ENT_ProtDiff_r=("ENT_ProtDiff_r", "mean"),
            ENT_ProtDiff_rho=("ENT_ProtDiff_rho", "mean"),
            cVAE_r=("cVAE_r", "mean"),
            MLP_r=("MLP_r", "mean"),
            Cognate_mRNA_r=("Cognate_mRNA_r", "mean"),
            Cognate_mRNA_rho=("Cognate_mRNA_rho", "mean"),
        )
        .sort_values("ENT_ProtDiff_r", ascending=False)
    )
    agg_prot.to_csv(out_dir / "metrics" / "gse140042_protein_summary.csv", index=False)

    print("\n=== TRUE ZERO-SHOT VALIDATION ON REAL HNSCC AbSeq PROTEINS (5 Patients Mean +/- SD) ===")
    for m in ["ENT-ProtDiff", "cVAE", "MLP", "Cognate mRNA"]:
        mr = pat_df[f"{m}_mean_r"].mean()
        sr = pat_df[f"{m}_mean_r"].std(ddof=1)
        mrho = pat_df[f"{m}_mean_rho"].mean()
        srho = pat_df[f"{m}_mean_rho"].std(ddof=1)
        print(f"  {m:15s}: Pearson r = {mr:.4f} +/- {sr:.4f} | Spearman rho = {mrho:.4f} +/- {srho:.4f}")

    print("\n=== Top 20 Shared HNSCC AbSeq Surface Proteins (True Observed AbSeq vs. Zero-Shot Predicted) ===")
    print(agg_prot.head(20).round(4).to_string(index=False))

    # Plot Publication Figure: True Zero-Shot Validation on Real HNSCC AbSeq Proteins
    fig = plt.figure(figsize=(16.5, 8.2), dpi=240)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.25, 1, 1, 1], wspace=0.32, hspace=0.36)

    # Left column (spanning 2 rows): Per-patient zero-shot Pearson r bar comparison
    ax_bar = fig.add_subplot(gs[:, 0])
    x_idx = np.arange(len(pat_df))
    width = 0.20
    colors = {"ENT-ProtDiff": "#D62728", "cVAE": "#4C72B0", "MLP": "#55A868", "Cognate mRNA": "#8C8C8C"}
    for k, m in enumerate(["ENT-ProtDiff", "cVAE", "MLP", "Cognate mRNA"]):
        vals = pat_df[f"{m}_mean_r"].to_numpy()
        ax_bar.bar(x_idx + (k - 1.5) * width, vals, width=width, label=m, color=colors[m], edgecolor="black", linewidth=0.4)
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels([p.replace("_M_", "\n") for p in pat_df["patient"]], fontsize=8.5)
    ax_bar.set_ylim(0.0, max(0.56, float(pat_df["ENT-ProtDiff_mean_r"].max()) * 1.24))
    ax_bar.set_ylabel("Mean Pearson r vs. Real AbSeq Protein")
    ax_bar.set_title("True Zero-Shot HNSCC Validation\n(5 Patients, Real AbSeq Ground Truth)", fontweight="bold", fontsize=10.5)
    ax_bar.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True, framealpha=0.92)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Right 6 panels: Observed Real HNSCC AbSeq vs. Zero-Shot ENT-ProtDiff hexbin scatters
    show_markers = ["CD3", "CD4", "CD8", "CD19", "CD279", "CD38"]
    show_markers = [m for m in show_markers if m in pooled_obs]
    if len(show_markers) < 6:
        for m in agg_prot["abseq_marker"]:
            if m not in show_markers and m in pooled_obs:
                show_markers.append(m)
            if len(show_markers) >= 6:
                break

    for idx, mk in enumerate(show_markers[:6]):
        ax = fig.add_subplot(gs[idx // 3, 1 + (idx % 3)])
        yo = np.concatenate(pooled_obs[mk])
        yp = np.concatenate(pooled_pred[mk])
        r_pool, rho_pool = safe_corr(yo, yp)
        ax.hexbin(yo, yp, gridsize=32, cmap="magma", mincnt=1, bins="log")
        ax.set_title(f"HNSCC {mk} (r={r_pool:.3f}, ρ={rho_pool:.3f})", fontweight="bold", fontsize=10)
        ax.set_xlabel("Observed Real AbSeq CLR")
        ax.set_ylabel("Zero-Shot Predicted CLR")

    fig.suptitle(
        "True Zero-Shot Surface Protein Validation on Real Paired HNSCC scRNA-seq + AbSeq Cohort (GSE140042)",
        fontweight="bold",
        fontsize=12.5,
        y=0.99,
    )
    out_fig = out_dir / "figures" / "fig6_hnscc_abseq_zeroshot.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved true zero-shot HNSCC AbSeq validation figure to {out_fig}")


if __name__ == "__main__":
    main()
