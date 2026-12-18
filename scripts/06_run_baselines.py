#!/usr/bin/env python3
"""Run deep learning & bioinformatics baselines: MLP, cVAE, and totalVI (scvi-tools)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import CITESeqDataset, load_processed_split
from src.data.transforms import clr_normalize
from src.eval.metrics import compute_numerical_metrics
from src.models.baselines import ConditionalVAE, MLPRegressor
from src.models.diffusion import per_protein_pearson_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_mlp(data: dict, cfg: dict, device: torch.device, out_root: Path, lambda_corr: float, run_name: str) -> None:
    set_seed(int(cfg["seed"]))
    rna_dim = data["rna_train"].shape[1]
    prot_dim = data["prot_train_scaled"].shape[1]

    train_loader = DataLoader(
        CITESeqDataset(data["rna_train"], data["prot_train_scaled"]),
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = MLPRegressor(rna_dim, prot_dim, hidden_dims=(512, 256, 128), dropout=0.15).to(device)
    epochs = int(cfg["training"]["epochs"])
    patience = int(cfg["training"]["patience"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_r = -1.0
    best_state = None
    no_imp = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for rb, pb in train_loader:
            rb, pb = rb.to(device, non_blocking=True), pb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(rb)
            loss = F.mse_loss(pred, pb)
            if lambda_corr > 0:
                loss = loss + lambda_corr * per_protein_pearson_loss(pred, pb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_preds = []
            for i in range(0, len(data["rna_val"]), 1024):
                rb = torch.as_tensor(data["rna_val"][i : i + 1024], device=device)
                val_preds.append(model(rb).cpu().numpy())
            val_clr = data["prot_scaler"].inverse_transform(np.concatenate(val_preds, axis=0))
            val_m, _ = compute_numerical_metrics(data["prot_val_clr"], val_clr)
        if val_m["pearson_mean"] > best_r + 1e-5:
            best_r = val_m["pearson_mean"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if ep == 1 or ep % 20 == 0 or no_imp == 0:
            print(f"[{run_name}] Ep {ep:03d} | val_r={val_m['pearson_mean']:.4f} | val_rmse={val_m['rmse']:.4f}")
        if no_imp >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = []
        for i in range(0, len(data["rna_test"]), 1024):
            rb = torch.as_tensor(data["rna_test"][i : i + 1024], device=device)
            test_preds.append(model(rb).cpu().numpy())
        test_clr = data["prot_scaler"].inverse_transform(np.concatenate(test_preds, axis=0))

    summary, _ = compute_numerical_metrics(data["prot_test_clr"], test_clr, data["meta"]["protein_names"])
    print(f"[{run_name}] TEST r={summary['pearson_mean']:.4f} | rho={summary['spearman_mean']:.4f} | "
          f"RMSE={summary['rmse']:.4f} | time={time.perf_counter()-t0:.1f}s")
    np.save(out_root / "predictions" / f"{run_name}.npy", test_clr.astype(np.float32))
    torch.save(best_state, out_root / "checkpoints" / f"{run_name}.pt")


def run_cvae(data: dict, cfg: dict, device: torch.device, out_root: Path, run_name: str = "cvae") -> None:
    set_seed(int(cfg["seed"]))
    rna_dim = data["rna_train"].shape[1]
    prot_dim = data["prot_train_scaled"].shape[1]

    train_loader = DataLoader(
        CITESeqDataset(data["rna_train"], data["prot_train_scaled"]),
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = ConditionalVAE(rna_dim, prot_dim, cond_dim=128, latent_dim=64, hidden_dim=512, dropout=0.1).to(device)
    epochs = int(cfg["training"]["epochs"])
    patience = int(cfg["training"]["patience"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_r = -1.0
    best_state = None
    no_imp = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        # KL warmup over first 20 epochs
        beta = min(0.1, 0.1 * ep / 20.0)
        for rb, pb in train_loader:
            rb, pb = rb.to(device, non_blocking=True), pb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss, _ = model.loss(rb, pb, beta=beta, lambda_corr=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_preds = []
            for i in range(0, len(data["rna_val"]), 1024):
                rb = torch.as_tensor(data["rna_val"][i : i + 1024], device=device)
                val_preds.append(model.predict(rb, n_samples=1).cpu().numpy())
            val_clr = data["prot_scaler"].inverse_transform(np.concatenate(val_preds, axis=0))
            val_m, _ = compute_numerical_metrics(data["prot_val_clr"], val_clr)
        if val_m["pearson_mean"] > best_r + 1e-5:
            best_r = val_m["pearson_mean"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if ep == 1 or ep % 20 == 0 or no_imp == 0:
            print(f"[{run_name}] Ep {ep:03d} | val_r={val_m['pearson_mean']:.4f} | val_rmse={val_m['rmse']:.4f}")
        if no_imp >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = []
        for i in range(0, len(data["rna_test"]), 1024):
            rb = torch.as_tensor(data["rna_test"][i : i + 1024], device=device)
            test_preds.append(model.predict(rb, n_samples=1).cpu().numpy())
        test_clr = data["prot_scaler"].inverse_transform(np.concatenate(test_preds, axis=0))

    summary, _ = compute_numerical_metrics(data["prot_test_clr"], test_clr, data["meta"]["protein_names"])
    print(f"[{run_name}] TEST r={summary['pearson_mean']:.4f} | rho={summary['spearman_mean']:.4f} | "
          f"RMSE={summary['rmse']:.4f} | time={time.perf_counter()-t0:.1f}s")
    np.save(out_root / "predictions" / f"{run_name}.npy", test_clr.astype(np.float32))
    torch.save(best_state, out_root / "checkpoints" / f"{run_name}.pt")


def run_totalvi(processed_dir: Path, cfg: dict, out_root: Path, run_name: str = "totalvi") -> None:
    import scvi

    scvi.settings.seed = int(cfg["seed"])
    t0 = time.perf_counter()

    adata = ad.read_h5ad(processed_dir / "tonsil_hvg_raw.h5ad")
    prot_names = list(adata.uns["protein_names"])

    # Combine train + val as observed reference (or train only for strict comparability with deep models)
    # Use strict train-only reference (matching ENT-ProtDiff training cells) and mask test ADT to all zeros!
    is_train = (adata.obs["split"] == "train").to_numpy()
    is_test = (adata.obs["split"] == "test").to_numpy()
    keep = is_train | is_test
    sub = adata[keep].copy()

    prot_counts = sub.obsm["protein_counts"].copy()
    test_mask_sub = (sub.obs["split"] == "test").to_numpy()
    # Zero-mask test proteins so totalVI treats test cells as RNA-only query cells
    prot_counts[test_mask_sub, :] = 0.0
    sub.obsm["protein_expression"] = pd.DataFrame(prot_counts, index=sub.obs_names, columns=prot_names)
    sub.obs["modality_batch"] = np.where(test_mask_sub, "query_rna_only", "ref_citeseq")

    # Ensure raw integer-like counts in X
    if hasattr(sub.X, "toarray"):
        sub.X = sub.X.tocsr()

    scvi.model.TOTALVI.setup_anndata(
        sub,
        batch_key="modality_batch",
        protein_expression_obsm_key="protein_expression",
    )
    vae = scvi.model.TOTALVI(sub, n_latent=20)
    vae.train(
        max_epochs=200,
        early_stopping=True,
        batch_size=256,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
    )

    test_indices = np.where(test_mask_sub)[0]
    _, prot_pred_df = vae.get_normalized_expression(
        indices=test_indices,
        n_samples=25,
        return_mean=True,
        transform_batch=["ref_citeseq"],
    )
    prot_pred_raw = prot_pred_df.to_numpy(dtype=np.float32)

    # Align totalVI denoised protein counts into identical within-cell CLR space
    prot_pred_clr = clr_normalize(prot_pred_raw)

    # Ground-truth test CLR ordered identically to arrays.npz (preserve exact test_idx order)
    arrays = np.load(processed_dir / "arrays.npz")
    test_idx = arrays["test_idx"]
    expected_test_ids = adata.obs_names[test_idx]
    pred_df_aligned = pd.DataFrame(prot_pred_clr, index=sub.obs_names[test_indices], columns=prot_names)
    prot_pred_clr_aligned = pred_df_aligned.loc[expected_test_ids].to_numpy(dtype=np.float32)
    prot_test_clr = arrays["prot_test_clr"]

    summary, _ = compute_numerical_metrics(prot_test_clr, prot_pred_clr_aligned, prot_names)
    print(f"[{run_name}] TEST (CLR) r={summary['pearson_mean']:.4f} | rho={summary['spearman_mean']:.4f} | "
          f"RMSE={summary['rmse']:.4f} | time={time.perf_counter()-t0:.1f}s")

    np.save(out_root / "predictions" / f"{run_name}.npy", prot_pred_clr_aligned)
    with open(out_root / "metrics" / f"{run_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/tonsil_default.yaml")
    parser.add_argument("--models", type=str, default="mlp,mlp_mse,cvae,totalvi")
    parser.add_argument("--processed-dir", type=str, default=None)
    parser.add_argument("--out-root", type=str, default="outputs")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(args.processed_dir or cfg["data"]["processed_dir"])
    out_root = Path(args.out_root)
    (out_root / "predictions").mkdir(parents=True, exist_ok=True)
    (out_root / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_root / "metrics").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_processed_split(proc_dir)
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]

    if "mlp" in wanted:
        run_mlp(data, cfg, device, out_root, lambda_corr=0.5, run_name="mlp")
    if "mlp_mse" in wanted:
        run_mlp(data, cfg, device, out_root, lambda_corr=0.0, run_name="mlp_mse")
    if "cvae" in wanted:
        run_cvae(data, cfg, device, out_root, run_name="cvae")
    if "totalvi" in wanted:
        run_totalvi(proc_dir, cfg, out_root, run_name="totalvi")


if __name__ == "__main__":
    main()
