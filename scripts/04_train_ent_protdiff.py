#!/usr/bin/env python3
"""Train ENT-ProtDiff (diff_mlp), the legacy Transformer, or an ablation."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import CITESeqDataset, load_processed_split
from src.eval.metrics import compute_numerical_metrics
from src.models.diff_mlp import DiffMLPNet
from src.models.diffusion import ConditionalGaussianDiffusion, EMA
from src.models.ent_protdiff import ENTProtDiffNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_backbone(arch: str, rna_dim: int, prot_dim: int, cfg_model: dict) -> torch.nn.Module:
    if arch == "ent_protdiff":
        return ENTProtDiffNet(
            rna_dim=rna_dim,
            prot_dim=prot_dim,
            d_model=int(cfg_model["d_model"]),
            n_layers=int(cfg_model["n_layers"]),
            n_heads=int(cfg_model["n_heads"]),
            d_ff=int(cfg_model["d_ff"]),
            dropout=float(cfg_model["dropout"]),
            rna_hidden_dim=int(cfg_model["rna_hidden_dim"]),
            prot_hidden_dim=int(cfg_model["prot_hidden_dim"]),
            n_rna_tokens=int(cfg_model.get("n_rna_tokens", 16)),
            n_prot_tokens=int(cfg_model.get("n_prot_tokens", 4)),
            n_global_rna=int(cfg_model.get("n_global_rna", 2)),
            rna_input_dropout=float(cfg_model.get("rna_input_dropout", 0.25)),
        )
    if arch == "diff_mlp":
        return DiffMLPNet(
            rna_dim=rna_dim,
            prot_dim=prot_dim,
            d_model=int(cfg_model["d_model"]),
            n_layers=int(cfg_model["n_layers"]),
            dropout=float(cfg_model["dropout"]),
            rna_hidden_dim=int(cfg_model["rna_hidden_dim"]),
            prot_hidden_dim=int(cfg_model["prot_hidden_dim"]),
            mlp_dim=int(cfg_model.get("mlp_dim", 320)),
            rna_input_dropout=float(cfg_model.get("rna_input_dropout", 0.25)),
        )
    raise ValueError(f"Unknown arch: {arch}")


@torch.no_grad()
def evaluate_val_fast(
    diffusion: ConditionalGaussianDiffusion,
    ema_model: torch.nn.Module,
    rna_val: np.ndarray,
    prot_val_clr: np.ndarray,
    prot_scaler,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:
    ema_model.eval()
    preds_scaled = []
    for i in range(0, len(rna_val), batch_size):
        rb = torch.as_tensor(rna_val[i : i + batch_size], dtype=torch.float32, device=device)
        if diffusion.pred_type == "x0":
            out = diffusion.sample_single_step(rb, init="zero", model_override=ema_model)
        else:
            out = diffusion.sample_ddim(rb, steps=20, eta=0.0, n_samples=1, model_override=ema_model)
        preds_scaled.append(out.cpu().numpy())
    preds_clr = prot_scaler.inverse_transform(np.concatenate(preds_scaled, axis=0))
    summary, _ = compute_numerical_metrics(prot_val_clr, preds_clr)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/tonsil_default.yaml")
    parser.add_argument("--arch", type=str, default="diff_mlp", choices=["diff_mlp", "ent_protdiff"],
                        help="diff_mlp: ENT-ProtDiff (paper default). ent_protdiff: legacy Transformer.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--schedule", type=str, default=None, choices=["cosine", "linear"])
    parser.add_argument("--pred-type", type=str, default=None, choices=["x0", "eps", "v"])
    parser.add_argument("--lambda-corr", type=float, default=None)
    parser.add_argument("--prior-frac", type=float, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-rna-tokens", type=int, default=None)
    parser.add_argument("--n-prot-tokens", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--processed-dir", type=str, default=None)
    parser.add_argument("--out-root", type=str, default="outputs")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.schedule is not None:
        cfg["diffusion"]["schedule"] = args.schedule
    if args.pred_type is not None:
        cfg["diffusion"]["pred_type"] = args.pred_type
    if args.lambda_corr is not None:
        cfg["diffusion"]["lambda_corr"] = args.lambda_corr
    if args.prior_frac is not None:
        cfg["diffusion"]["prior_frac"] = args.prior_frac
    if args.n_layers is not None:
        cfg["model"]["n_layers"] = args.n_layers
    if args.n_rna_tokens is not None:
        cfg["model"]["n_rna_tokens"] = args.n_rna_tokens
    if args.n_prot_tokens is not None:
        cfg["model"]["n_prot_tokens"] = args.n_prot_tokens
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.processed_dir is not None:
        cfg["data"]["processed_dir"] = args.processed_dir

    run_name = args.run_name or args.arch
    if run_name in {"diff_mlp", "ent_protdiff"} and run_name != args.arch:
        parser.error("Reserved run names must match their architecture")
    seed = int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        free_b, tot_b = torch.cuda.mem_get_info(0)
        print(f"Using GPU: {torch.cuda.get_device_name(0)} (free {free_b/1e9:.2f}GB / {tot_b/1e9:.2f}GB)")

    data = load_processed_split(cfg["data"]["processed_dir"])
    rna_dim = data["rna_train"].shape[1]
    prot_dim = data["prot_train_scaled"].shape[1]

    train_loader = DataLoader(
        CITESeqDataset(data["rna_train"], data["prot_train_scaled"]),
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["training"].get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    backbone = build_backbone(args.arch, rna_dim, prot_dim, cfg["model"]).to(device)
    n_params = sum(p.numel() for p in backbone.parameters())
    print(f"[{run_name}] Architecture={args.arch} | Params={n_params:,} | "
          f"schedule={cfg['diffusion']['schedule']} | pred={cfg['diffusion']['pred_type']} | "
          f"lambda_corr={cfg['diffusion']['lambda_corr']}")

    diffusion = ConditionalGaussianDiffusion(
        model=backbone,
        prot_dim=prot_dim,
        timesteps=int(cfg["diffusion"]["timesteps"]),
        schedule=cfg["diffusion"]["schedule"],
        pred_type=cfg["diffusion"]["pred_type"],
        lambda_corr=float(cfg["diffusion"]["lambda_corr"]),
        cosine_s=float(cfg["diffusion"].get("cosine_s", 0.008)),
        prior_frac=float(cfg["diffusion"].get("prior_frac", 0.50)),
    ).to(device)
    ema = EMA(backbone, decay=float(cfg["training"].get("ema_decay", 0.999)))

    epochs = int(cfg["training"]["epochs"])
    optimizer = torch.optim.AdamW(
        backbone.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    grad_clip = float(cfg["training"].get("grad_clip", 1.0))
    patience = int(cfg["training"].get("patience", 20))

    ckpt_dir = Path(args.out_root) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"

    best_val_pearson = -1.0
    best_epoch = -1
    no_improve = 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        backbone.train()
        loss_acc, mse_acc, corr_acc, steps = 0.0, 0.0, 0.0, 0
        for rna_b, prot_b in train_loader:
            rna_b = rna_b.to(device, non_blocking=True)
            prot_b = prot_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss, stats = diffusion.training_loss(rna_b, prot_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), grad_clip)
            optimizer.step()
            ema.update(backbone)

            loss_acc += stats["loss"]
            mse_acc += stats["mse"]
            corr_acc += stats["corr_loss"]
            steps += 1

        scheduler.step()
        val_metrics = evaluate_val_fast(
            diffusion,
            ema.shadow,
            data["rna_val"],
            data["prot_val_clr"],
            data["prot_scaler"],
            device=device,
        )
        vp = val_metrics["pearson_mean"]
        vr = val_metrics["rmse"]

        rec = {
            "epoch": epoch,
            "train_loss": loss_acc / max(steps, 1),
            "train_mse": mse_acc / max(steps, 1),
            "train_corr_loss": corr_acc / max(steps, 1),
            "val_pearson": vp,
            "val_spearman": val_metrics["spearman_mean"],
            "val_rmse": vr,
        }
        history.append(rec)

        if vp > best_val_pearson + 1e-5:
            best_val_pearson = vp
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "run_name": run_name,
                    "arch": args.arch,
                    "config": cfg,
                    "rna_dim": rna_dim,
                    "prot_dim": prot_dim,
                    "n_params": n_params,
                    "best_epoch": best_epoch,
                    "best_val_pearson": best_val_pearson,
                    "model_state": backbone.state_dict(),
                    "ema_state": ema.shadow.state_dict(),
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        if epoch == 1 or epoch % 10 == 0 or no_improve == 0:
            print(
                f"[{run_name}] Ep {epoch:03d}/{epochs} | loss={rec['train_loss']:.4f} "
                f"(mse={rec['train_mse']:.4f}, corr={rec['train_corr_loss']:.4f}) | "
                f"val_r={vp:.4f} | val_rmse={vr:.4f} | best={best_val_pearson:.4f}@ep{best_epoch}"
            )

        if no_improve >= patience:
            print(f"[{run_name}] Early stopping at epoch {epoch} (best ep {best_epoch}, val_r={best_val_pearson:.4f})")
            break

    elapsed = time.perf_counter() - t0
    metrics_dir = Path(args.out_root) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / f"train_history_{run_name}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": run_name,
                "arch": args.arch,
                "n_params": n_params,
                "best_epoch": best_epoch,
                "best_val_pearson": best_val_pearson,
                "train_seconds": elapsed,
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"[{run_name}] Finished in {elapsed:.1f}s. Best checkpoint saved to {ckpt_path}")


if __name__ == "__main__":
    main()
