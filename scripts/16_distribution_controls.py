#!/usr/bin/env python3
"""Rigorous distribution generation control benchmark on Human Tonsil Atlas test set (4,289 x 188).

Compares ENT-ProtDiff DDIM-10 / DDPM-1000 against explicit generative and stochastic controls:
  1. ENT-ProtDiff (Mode A: single_step_zero) — posterior mean
  2. MLP (Deterministic) — deterministic regression
  3. cVAE (Posterior Mean) — deterministic prior mean decode
  4. cVAE (Prior Sampling z ~ p(z|c)) — conditional probabilistic generative sampling
  5. MLP + Calibrated Gaussian Noise — additive per-protein N(0, sigma_j^2) fitted on val residuals
  6. MLP + Indep Residual Sampling — per-protein independent bootstrap of val residuals
  7. MLP + Joint Residual Sampling — whole-cell residual vector bootstrap from val set
  8. ENT-ProtDiff (Mode B: DDIM-10 K=1) — Mode B distribution sampling
  9. ENT-ProtDiff (DDPM-1000 K=1) — full DDPM sampling
 10. MCD (ICLR 2026, Heun-18 K=1) — EDM diffusion competitor single sample
 11. scDM-reimpl (JMB 2024, DDIM-50 K=1) — standard DDPM competitor single sample
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp, wasserstein_distance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_helpers import build_backbone_from_ckpt
from src.eval.metrics import safe_pearson
from src.models.baselines import ConditionalVAE, MLPRegressor


def compute_distribution_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ct_te: np.ndarray,
) -> dict[str, float]:
    n_cells, n_prots = y_true.shape
    rs = [safe_pearson(y_true[:, j], y_pred[:, j]) for j in range(n_prots)]
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    sd_true = y_true.std(axis=0)
    sd_pred = y_pred.std(axis=0)
    valid = sd_true > 1e-6
    sd_rec = float(np.mean(sd_pred[valid] / sd_true[valid]))
    var_rec = float(np.mean((sd_pred[valid] ** 2) / (sd_true[valid] ** 2)))

    w1 = float(np.mean([wasserstein_distance(y_true[:, j], y_pred[:, j]) for j in range(n_prots)]))
    ks = float(np.mean([ks_2samp(y_true[:, j], y_pred[:, j]).statistic for j in range(n_prots)]))

    cov_true = np.cov(y_true, rowvar=False)
    cov_pred = np.cov(y_pred, rowvar=False)
    cov_frob = float(np.linalg.norm(cov_pred - cov_true, ord="fro"))

    corr_true = np.nan_to_num(np.corrcoef(y_true, rowvar=False), nan=0.0)
    corr_pred = np.nan_to_num(np.corrcoef(y_pred, rowvar=False), nan=0.0)
    off_diag = ~np.eye(n_prots, dtype=bool)
    corr_mae = float(np.mean(np.abs(corr_pred[off_diag] - corr_true[off_diag])))

    counts = pd.Series(ct_te).value_counts()
    valid_cts = [c for c, cnt in counts.items() if cnt >= 30]
    sub_sd_recs = []
    true_sub_sds = []
    pred_sub_sds = []
    for ct in valid_cts:
        m = ct_te == ct
        st = y_true[m].std(axis=0)
        sp = y_pred[m].std(axis=0)
        v = st > 1e-4
        sub_sd_recs.append(float(np.mean(sp[v] / st[v])))
        true_sub_sds.append(st[v])
        pred_sub_sds.append(sp[v])
    cond_sd_rec = float(np.mean(sub_sd_recs))
    hetero_r = safe_pearson(np.concatenate(true_sub_sds), np.concatenate(pred_sub_sds))

    return {
        "pearson_r": float(np.mean(rs)),
        "rmse": rmse,
        "sd_recovery": sd_rec,
        "var_recovery": var_rec,
        "wasserstein_1d": w1,
        "ks_1d": ks,
        "cov_frob_err": cov_frob,
        "corr_mat_mae": corr_mae,
        "within_ct_sd_rec": cond_sd_rec,
        "heterosced_r": hetero_r,
    }


def main() -> None:
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proc_dir = PROJECT_ROOT / "data" / "processed" / "tonsil_split_seed42"
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    pred_dir = PROJECT_ROOT / "outputs" / "predictions"

    arrays = np.load(proc_dir / "arrays.npz", allow_pickle=True)
    split_df = pd.read_csv(proc_dir / "split_cells.csv")
    x_va = arrays["rna_val"].astype(np.float32)
    x_te = arrays["rna_test"].astype(np.float32)
    y_va = arrays["prot_val_clr"].astype(np.float32)
    y_te = arrays["prot_test_clr"].astype(np.float32)
    y_mean = arrays["prot_mean"].astype(np.float32)
    y_std = arrays["prot_std"].astype(np.float32)
    ct_te = split_df.iloc[arrays["test_idx"]]["fine_label"].astype(str).to_numpy()

    rna_dim, prot_dim = x_te.shape[1], y_te.shape[1]
    x_va_t = torch.from_numpy(x_va).to(device)
    x_te_t = torch.from_numpy(x_te).to(device)

    # 1. Load MLP checkpoint
    mlp_path = ckpt_dir / "mlp_mse.pt" if (ckpt_dir / "mlp_mse.pt").exists() else ckpt_dir / "mlp.pt"
    mlp_ckpt = torch.load(mlp_path, map_location=device, weights_only=False)
    mlp = MLPRegressor(rna_dim, prot_dim).to(device)
    mlp_sd = mlp_ckpt.get("model_state", mlp_ckpt.get("model_state_dict", mlp_ckpt)) if isinstance(mlp_ckpt, dict) else mlp_ckpt
    mlp.load_state_dict(mlp_sd)
    mlp.eval()
    with torch.no_grad():
        mlp_va = mlp(x_va_t).cpu().numpy() * y_std + y_mean
        mlp_te = mlp(x_te_t).cpu().numpy() * y_std + y_mean
    res_va = y_va - mlp_va
    res_sd = res_va.std(axis=0, keepdims=True)

    rng = np.random.default_rng(42)
    mlp_gauss = mlp_te + rng.normal(0.0, 1.0, size=mlp_te.shape).astype(np.float32) * res_sd
    mlp_indep_res = mlp_te.copy()
    for j in range(prot_dim):
        idx = rng.integers(0, len(res_va), size=len(mlp_te))
        mlp_indep_res[:, j] += res_va[idx, j]
    joint_idx = rng.integers(0, len(res_va), size=len(mlp_te))
    mlp_joint_res = mlp_te + res_va[joint_idx]

    # 2. Load cVAE checkpoint and run genuine conditional prior sampling z ~ p(z | c)
    cvae_ckpt = torch.load(ckpt_dir / "cvae.pt", map_location=device, weights_only=False)
    cvae = ConditionalVAE(rna_dim, prot_dim).to(device)
    cvae_sd = cvae_ckpt.get("model_state", cvae_ckpt.get("model_state_dict", cvae_ckpt)) if isinstance(cvae_ckpt, dict) else cvae_ckpt
    cvae.load_state_dict(cvae_sd)
    cvae.eval()
    with torch.no_grad():
        c = cvae.cond_encoder(x_te_t)
        p_mu, p_logvar = cvae._split_gauss(cvae.prior_net(c))
        z_samp = p_mu + torch.exp(0.5 * p_logvar) * torch.randn_like(p_mu)
        cvae_samp = cvae.decoder(torch.cat([z_samp, c], dim=-1)).cpu().numpy() * y_std + y_mean
        cvae_mean = cvae.decoder(torch.cat([p_mu, c], dim=-1)).cpu().numpy() * y_std + y_mean

    # 3. Load ENT-ProtDiff default Pure MSE checkpoint
    ent_ckpt = torch.load(ckpt_dir / "diff_mlp.pt", map_location=device, weights_only=False)
    backbone, diff = build_backbone_from_ckpt(ent_ckpt, device)
    backbone.eval()
    with torch.no_grad():
        ent_step1 = diff.sample_single_step(x_te_t, init="zero", model_override=backbone).cpu().numpy() * y_std + y_mean
        ent_ddim10 = diff.sample_ddim(x_te_t, steps=10, model_override=backbone).cpu().numpy() * y_std + y_mean
        ent_ddpm = diff.sample_ddpm(x_te_t, model_override=backbone).cpu().numpy() * y_std + y_mean

    candidates = [
        ("ENT-ProtDiff (Mode A: single_step_zero)", ent_step1),
        ("MLP (Deterministic)", mlp_te),
        ("cVAE (Posterior Mean)", cvae_mean),
        ("cVAE (Prior Sampling z~p(z|c))", cvae_samp),
        ("MLP + Calibrated Gaussian Noise", mlp_gauss),
        ("MLP + Indep Residual Sampling", mlp_indep_res),
        ("MLP + Joint Residual Sampling", mlp_joint_res),
        ("ENT-ProtDiff (Mode B: DDIM-10 K=1)", ent_ddim10),
        ("ENT-ProtDiff (DDPM-1000 K=1)", ent_ddpm),
    ]

    for label, fname in [
        ("MCD (ICLR 2026, Heun-18 K=1)", "MCD_k1.npy"),
        ("scDM-reimpl (JMB 2024, DDIM-50 K=1)", "scDM_reimpl_k1.npy"),
    ]:
        fp = pred_dir / fname
        if fp.exists():
            candidates.append((label, np.load(fp)))

    rows = []
    print("\n=== Distribution Generation Controls Benchmark (Tonsil Test 4,289 x 188) ===")
    for name, yp in candidates:
        m = compute_distribution_metrics(y_te, yp, ct_te)
        m["method"] = name
        rows.append(m)
        print(
            f"  {name:40s} | r={m['pearson_r']:.4f} | RMSE={m['rmse']:.4f} | "
            f"SD_rec={m['sd_recovery']:.3f} | Var_rec={m['var_recovery']:.3f} | "
            f"W1={m['wasserstein_1d']:.4f} | KS={m['ks_1d']:.4f} | "
            f"CovFrob={m['cov_frob_err']:.2f} | CorrMAE={m['corr_mat_mae']:.4f} | "
            f"CondSD={m['within_ct_sd_rec']:.3f} | Hetero_r={m['heterosced_r']:.4f}"
        )

    df = pd.DataFrame(rows)
    cols = [
        "method", "pearson_r", "rmse", "sd_recovery", "var_recovery",
        "wasserstein_1d", "ks_1d", "cov_frob_err", "corr_mat_mae",
        "within_ct_sd_rec", "heterosced_r",
    ]
    df = df[cols]
    out_csv = PROJECT_ROOT / "outputs" / "metrics" / "table_distribution_controls.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved distribution controls table to {out_csv}")


if __name__ == "__main__":
    main()
