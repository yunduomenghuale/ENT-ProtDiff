#!/usr/bin/env python3
"""Shared-Panel CLR Sensitivity Analysis for GSE140042 HNSCC AbSeq Zero-Shot Validation.

Tests 3 protocols across all 5 GSE140042 patients (16,072 cells):
  1. Original Full-Panel CLR (Tonsil 188-CLR model vs. GSE140042 36-50-CLR)
  2. Shared-Panel Re-centered Evaluation (Tonsil 188-CLR model vs. GSE140042 CLR
     recomputed strictly on the exact shared 33/43 antibodies, both direct and re-centered)
  3. Exact Matched-Panel Retraining (Tonsil raw ADT counts in obsm['protein_counts']
     re-normalized strictly on the exact shared 43-protein panel for 44/50-plex patients
     and 33-protein panel for 7239_M_36plex, retraining ENT-ProtDiff, cVAE, and MLP so
     training & HNSCC test share 100% identical CLR panel denominators!).
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_helpers import build_backbone_from_ckpt
from src.data.transforms import StandardScalerClip, clr_normalize
from src.eval.metrics import safe_pearson, safe_spearman
from src.models.baselines import ConditionalVAE, MLPRegressor
from src.models.diff_mlp import DiffMLPNet
from src.models.diffusion import ConditionalGaussianDiffusion


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_matched_models(
    x_tr: np.ndarray,
    y_tr_clr: np.ndarray,
    x_va: np.ndarray,
    y_va_clr: np.ndarray,
    device: torch.device,
) -> tuple[ConditionalGaussianDiffusion, ConditionalVAE, MLPRegressor, np.ndarray, np.ndarray]:
    scaler = StandardScalerClip(clip_val=None).fit(y_tr_clr)
    y_tr_z = scaler.transform(y_tr_clr)
    y_mean, y_std = scaler.mean_, scaler.std_
    rna_dim, prot_dim = x_tr.shape[1], y_tr_clr.shape[1]
    dl = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_z)), batch_size=512, shuffle=True)
    x_va_t = torch.from_numpy(x_va).to(device)

    # 1. ENT-ProtDiff (Pure MSE)
    set_seed(42)
    net = DiffMLPNet(
        rna_dim=rna_dim, prot_dim=prot_dim, d_model=128, n_layers=4,
        dropout=0.15, rna_hidden_dim=512, prot_hidden_dim=256, mlp_dim=320, rna_input_dropout=0.25,
    ).to(device)
    diff = ConditionalGaussianDiffusion(
        model=net, prot_dim=prot_dim, timesteps=1000, schedule="cosine",
        pred_type="x0", lambda_corr=0.0, prior_frac=0.50,
    ).to(device)
    ema = copy.deepcopy(diff).eval()
    opt = torch.optim.AdamW(diff.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)
    best_r, best_st, wait = -1e9, None, 0
    for ep in range(1, 81):
        diff.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss, _ = diff.training_loss(xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diff.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), diff.parameters()):
                    pe.mul_(0.999).add_(pm, alpha=0.001)
        sched.step()
        if ep % 2 == 0 or ep == 80:
            ema.eval()
            with torch.no_grad():
                yh = ema.sample_single_step(x_va_t, init="zero").cpu().numpy() * y_std + y_mean
            rv = float(np.mean([safe_pearson(y_va_clr[:, j], yh[:, j]) for j in range(prot_dim)]))
            if rv > best_r:
                best_r, best_st, wait = rv, copy.deepcopy(ema.state_dict()), 0
            else:
                wait += 2
                if wait >= 16:
                    break
    ema.load_state_dict(best_st)

    # 2. cVAE
    set_seed(42)
    cvae = ConditionalVAE(rna_dim, prot_dim).to(device)
    opt = torch.optim.AdamW(cvae.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)
    best_r, best_st, wait = -1e9, None, 0
    for ep in range(1, 81):
        cvae.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss, _ = cvae.loss(xb, yb, beta=min(0.05, 0.05 * ep / 15.0), lambda_corr=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cvae.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 2 == 0 or ep == 80:
            cvae.eval()
            with torch.no_grad():
                yh = cvae.predict(x_va_t, n_samples=1).cpu().numpy() * y_std + y_mean
            rv = float(np.mean([safe_pearson(y_va_clr[:, j], yh[:, j]) for j in range(prot_dim)]))
            if rv > best_r:
                best_r, best_st, wait = rv, copy.deepcopy(cvae.state_dict()), 0
            else:
                wait += 2
                if wait >= 16:
                    break
    cvae.load_state_dict(best_st)

    # 3. MLP
    set_seed(42)
    mlp = MLPRegressor(rna_dim, prot_dim).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)
    best_r, best_st, wait = -1e9, None, 0
    for ep in range(1, 81):
        mlp.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(mlp(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 2 == 0 or ep == 80:
            mlp.eval()
            with torch.no_grad():
                yh = mlp(x_va_t).cpu().numpy() * y_std + y_mean
            rv = float(np.mean([safe_pearson(y_va_clr[:, j], yh[:, j]) for j in range(prot_dim)]))
            if rv > best_r:
                best_r, best_st, wait = rv, copy.deepcopy(mlp.state_dict()), 0
            else:
                wait += 2
                if wait >= 16:
                    break
    mlp.load_state_dict(best_st)
    return ema, cvae, mlp, y_mean, y_std


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tonsil_dir = PROJECT_ROOT / "data" / "processed" / "tonsil_split_seed42"
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"

    spec = importlib.util.spec_from_file_location("s14", PROJECT_ROOT / "scripts" / "14_hnscc_gse140042_zeroshot.py")
    s14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s14)

    rna_scaler, tonsil_hvgs, tonsil_prots, prot_mean_188, prot_std_188, arrays = s14.reconstruct_tonsil_scalers(tonsil_dir)
    t_p2i = {p: i for i, p in enumerate(tonsil_prots)}

    raw_ad = ad.read_h5ad(tonsil_dir / "tonsil_hvg_raw.h5ad")
    prot_counts_all = np.asarray(raw_ad.obsm["protein_counts"], dtype=np.float32)
    adt_tr_raw = prot_counts_all[arrays["train_idx"]]
    adt_va_raw = prot_counts_all[arrays["val_idx"]]
    x_tr = arrays["rna_train"].astype(np.float32)
    x_va = arrays["rna_val"].astype(np.float32)
    print(f"Loaded Tonsil raw ADT counts from obsm['protein_counts']: train={adt_tr_raw.shape}, val={adt_va_raw.shape}")

    ent_ckpt = torch.load(ckpt_dir / "diff_mlp.pt", map_location=device, weights_only=False)
    backbone188, diff188 = build_backbone_from_ckpt(ent_ckpt, device)
    backbone188.eval()

    gse_dir = PROJECT_ROOT / "data" / "raw_aux" / "gse140042"
    sample_dirs = sorted([p for p in gse_dir.iterdir() if p.is_dir() and (p / "abseq.csv.gz").exists()])

    matched_cache: dict[tuple[int, ...], tuple] = {}
    rows = []

    for sd in sample_dirs:
        sname = sd.name
        adata = s14.load_10x_h5(sd / "rna.h5")
        ab_df = pd.read_csv(sd / "abseq.csv.gz", index_col=0).fillna(0.0)
        common_bc = adata.obs_names.intersection(ab_df.index)
        if len(common_bc) == 0:
            adata.obs_names = pd.Index([b.split("-")[0] for b in adata.obs_names])
            ab_df.index = pd.Index([str(b).split("-")[0] for b in ab_df.index])
            common_bc = adata.obs_names.intersection(ab_df.index)
        adata = adata[common_bc].copy()
        ab_df = ab_df.loc[common_bc].copy()

        adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
        keep = (adata.obs["n_genes_by_counts"] >= 200) & (adata.obs["pct_counts_mt"] <= 20.0)
        adata = adata[keep].copy()
        ab_df = ab_df.loc[adata.obs_names].copy()

        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        x_full = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
        g2i = {g: i for i, g in enumerate(adata.var_names)}
        x_hvg = np.zeros((adata.shape[0], len(tonsil_hvgs)), dtype=np.float32)
        for j, g in enumerate(tonsil_hvgs):
            if g in g2i:
                x_hvg[:, j] = x_full[:, g2i[g]]
        x_scaled = rna_scaler.transform(x_hvg)
        x_t = torch.from_numpy(x_scaled).to(device)

        shared = []
        seen_t = set()
        for col_idx, col_name in enumerate(ab_df.columns):
            parts = str(col_name).split("|")
            ab_short = parts[0]
            ab_gene = parts[1] if len(parts) > 1 else ab_short
            t_name = s14.ABSEQ_TO_TONSIL.get(ab_short)
            if t_name and t_name in t_p2i and t_name not in seen_t:
                seen_t.add(t_name)
                shared.append((col_idx, t_p2i[t_name], ab_short, ab_gene))
        ab_cols_idx = [s[0] for s in shared]
        tonsil_cols_idx = tuple(s[1] for s in shared)

        raw_ab_full = np.maximum(ab_df.to_numpy(dtype=np.float32), 0.0)
        y_true_full_clr = clr_normalize(raw_ab_full)[:, ab_cols_idx]
        y_true_shared_clr = clr_normalize(raw_ab_full[:, ab_cols_idx])

        mrna_rs = []
        for k, (_, _, _, ab_gene) in enumerate(shared):
            if ab_gene in g2i:
                mrna_rs.append(safe_pearson(y_true_shared_clr[:, k], x_full[:, g2i[ab_gene]]))

        with torch.no_grad():
            pred188 = diff188.sample_single_step(x_t, init="zero", model_override=backbone188).cpu().numpy() * prot_std_188 + prot_mean_188
        pred188_sub = pred188[:, list(tonsil_cols_idx)]
        pred188_rec = pred188_sub - pred188_sub.mean(axis=1, keepdims=True)

        r_orig = float(np.mean([safe_pearson(y_true_full_clr[:, k], pred188_sub[:, k]) for k in range(len(shared))]))
        r_shared_direct = float(np.mean([safe_pearson(y_true_shared_clr[:, k], pred188_sub[:, k]) for k in range(len(shared))]))
        r_shared_rec = float(np.mean([safe_pearson(y_true_shared_clr[:, k], pred188_rec[:, k]) for k in range(len(shared))]))

        if tonsil_cols_idx not in matched_cache:
            print(f"  Training matched-panel ({len(tonsil_cols_idx)} proteins) models on Tonsil...")
            y_tr_matched = clr_normalize(adt_tr_raw[:, list(tonsil_cols_idx)])
            y_va_matched = clr_normalize(adt_va_raw[:, list(tonsil_cols_idx)])
            matched_cache[tonsil_cols_idx] = train_matched_models(x_tr, y_tr_matched, x_va, y_va_matched, device)
        m_ent, m_cvae, m_mlp, ym, ys = matched_cache[tonsil_cols_idx]
        with torch.no_grad():
            p_ent = m_ent.sample_single_step(x_t, init="zero").cpu().numpy() * ys + ym
            p_cvae = m_cvae.predict(x_t, n_samples=1).cpu().numpy() * ys + ym
            p_mlp = m_mlp(x_t).cpu().numpy() * ys + ym

        r_matched_ent = float(np.mean([safe_pearson(y_true_shared_clr[:, k], p_ent[:, k]) for k in range(len(shared))]))
        rho_matched_ent = float(np.mean([safe_spearman(y_true_shared_clr[:, k], p_ent[:, k]) for k in range(len(shared))]))
        r_matched_cvae = float(np.mean([safe_pearson(y_true_shared_clr[:, k], p_cvae[:, k]) for k in range(len(shared))]))
        r_matched_mlp = float(np.mean([safe_pearson(y_true_shared_clr[:, k], p_mlp[:, k]) for k in range(len(shared))]))
        r_matched_mrna = float(np.mean(mrna_rs))

        row = {
            "patient": sname,
            "n_cells": adata.shape[0],
            "n_shared": len(shared),
            "orig_188_vs_fullAbSeq_r": r_orig,
            "orig_188_vs_sharedCLR_r": r_shared_direct,
            "recentered_188_vs_sharedCLR_r": r_shared_rec,
            "matchedPanel_ENT_r": r_matched_ent,
            "matchedPanel_ENT_rho": rho_matched_ent,
            "matchedPanel_cVAE_r": r_matched_cvae,
            "matchedPanel_MLP_r": r_matched_mlp,
            "sharedCLR_Cognate_mRNA_r": r_matched_mrna,
        }
        rows.append(row)
        print(
            f"  [{sname:15s}] n={adata.shape[0]:4d} | shared={len(shared):2d} | "
            f"Orig(188->Full)={r_orig:.4f} | 188->SharedCLR={r_shared_direct:.4f} | Recentered={r_shared_rec:.4f} | "
            f"MatchedPanel: ENT={r_matched_ent:.4f} (rho={rho_matched_ent:.4f}) vs cVAE={r_matched_cvae:.4f} vs MLP={r_matched_mlp:.4f} vs mRNA={r_matched_mrna:.4f}"
        )

    df = pd.DataFrame(rows)
    print("\n=== 5-Patient Mean +/- SD (Shared-Panel CLR Sensitivity Analysis) ===")
    for col in [
        "orig_188_vs_fullAbSeq_r",
        "orig_188_vs_sharedCLR_r",
        "recentered_188_vs_sharedCLR_r",
        "matchedPanel_ENT_r",
        "matchedPanel_cVAE_r",
        "matchedPanel_MLP_r",
        "sharedCLR_Cognate_mRNA_r",
    ]:
        print(f"  {col:32s}: {df[col].mean():.4f} +/- {df[col].std(ddof=1):.4f}")

    out_csv = PROJECT_ROOT / "outputs_hnscc_abseq" / "metrics" / "gse140042_shared_panel_clr_sensitivity.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved shared-panel CLR sensitivity analysis to {out_csv}")


if __name__ == "__main__":
    main()
