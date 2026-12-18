#!/usr/bin/env python3
"""Step 3: Efficient inference & sampling ablation (1-step vs DDIM vs full DDPM) on test set."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import load_processed_split
from src.eval.metrics import compute_numerical_metrics
from src.models.diffusion import ConditionalGaussianDiffusion
from scripts.train_helpers import build_backbone_from_ckpt


@torch.no_grad()
def run_sampler(
    diffusion: ConditionalGaussianDiffusion,
    model: torch.nn.Module,
    rna_test: np.ndarray,
    mode_cfg: dict,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, float]:
    model.eval()
    method = mode_cfg["method"]
    n_samples = int(mode_cfg.get("n_samples", 1))
    preds = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i in range(0, len(rna_test), batch_size):
        rb = torch.as_tensor(rna_test[i : i + batch_size], dtype=torch.float32, device=device)
        if method == "single_step":
            out = diffusion.sample_single_step(
                rb,
                init=mode_cfg.get("init", "zero"),
                n_samples=n_samples,
                model_override=model,
            )
        elif method == "ddim":
            out = diffusion.sample_ddim(
                rb,
                steps=int(mode_cfg.get("steps", 20)),
                eta=float(mode_cfg.get("eta", 0.0)),
                n_samples=n_samples,
                model_override=model,
            )
        elif method == "ddpm":
            out = diffusion.sample_ddpm(
                rb,
                n_samples=n_samples,
                model_override=model,
            )
        else:
            raise ValueError(f"Unknown sampling method: {method}")
        preds.append(out.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return np.concatenate(preds, axis=0), elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/tonsil_default.yaml")
    parser.add_argument("--modes", type=str, default="all", help="all | fast | comma-separated names")
    parser.add_argument("--save-best-as", type=str, default=None)
    parser.add_argument("--out-root", type=str, default="outputs")
    parser.add_argument("--processed-dir", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    proc_dir = args.processed_dir or ckpt["config"]["data"]["processed_dir"]
    data = load_processed_split(proc_dir)

    backbone, diffusion = build_backbone_from_ckpt(ckpt, device)
    modes = cfg["sampling"]["ablation_modes"]
    if args.modes == "fast":
        modes = [m for m in modes if m["method"] != "ddpm"]
    elif args.modes != "all":
        wanted = set(args.modes.split(","))
        modes = [m for m in modes if m["name"] in wanted]

    if not modes:
        parser.error("No configured sampler matched --modes")
    if args.save_best_as == "diff_mlp" and ckpt["run_name"] != "diff_mlp":
        parser.error("The diff_mlp prediction is reserved for the paper run")
    eval_bs = int(cfg["sampling"].get("eval_batch_size", 1024))
    n_test = len(data["rna_test"])
    prot_names = data["meta"]["protein_names"]

    _ = diffusion.sample_single_step(
        torch.zeros((32, data["rna_test"].shape[1]), device=device),
        init="zero",
        model_override=backbone,
    )

    rows = []
    best_pearson = -float("inf")
    best_pred_clr = None
    best_name = None

    pred_dir = Path(args.out_root) / "predictions"
    metrics_dir = Path(args.out_root) / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    run_name = ckpt["run_name"]
    paper_run = run_name == "diff_mlp" and args.save_best_as in (None, "diff_mlp")
    if paper_run and ckpt["arch"] != "diff_mlp":
        parser.error("The paper run requires a diff_mlp checkpoint")
    for m in modes:
        torch.manual_seed(int(cfg["seed"]))
        preds_scaled, elapsed = run_sampler(diffusion, backbone, data["rna_test"], m, device, batch_size=eval_bs)
        preds_clr = data["prot_scaler"].inverse_transform(preds_scaled)
        summary, _ = compute_numerical_metrics(data["prot_test_clr"], preds_clr, protein_names=prot_names)

        sec_per_10k = elapsed * (10000.0 / n_test)
        row = {
            "run_name": run_name,
            "sampler": m["name"],
            "method": m["method"],
            "steps": m.get("steps", 1),
            "n_samples": m.get("n_samples", 1),
            "pearson_mean": summary["pearson_mean"],
            "pearson_median": summary["pearson_median"],
            "spearman_mean": summary["spearman_mean"],
            "spearman_median": summary["spearman_median"],
            "cell_pearson_mean": summary["cell_pearson_mean"],
            "rmse": summary["rmse"],
            "mae": summary["mae"],
            "elapsed_sec": elapsed,
            "sec_per_10k_cells": sec_per_10k,
        }
        rows.append(row)
        print(
            f"[{run_name} | {m['name']:20s}] r={summary['pearson_mean']:.4f} | "
            f"rho={summary['spearman_mean']:.4f} | RMSE={summary['rmse']:.4f} | "
            f"time={elapsed:.2f}s ({sec_per_10k:.2f}s/10k)"
        )

        if run_name in {"ent_protdiff", "diff_mlp"}:
            np.save(pred_dir / f"{run_name}_{m['name']}.npy", preds_clr.astype(np.float32))

        # The main comparison uses the pre-specified estimator, never the test-set winner.
        if paper_run and m["name"] != cfg["sampling"]["default_mode"]:
            continue
        if summary["pearson_mean"] > best_pearson:
            best_pearson = summary["pearson_mean"]
            best_pred_clr = preds_clr.astype(np.float32)
            best_name = m["name"]

    df = pd.DataFrame(rows)
    df.to_csv(metrics_dir / f"sampling_ablation_{run_name}.csv", index=False)

    if best_pred_clr is not None:
        save_stem = args.save_best_as or run_name
        np.save(pred_dir / f"{save_stem}.npy", best_pred_clr)
        print(f"Saved selected prediction ({best_name}, r={best_pearson:.4f}) to {pred_dir / (save_stem + '.npy')}")


if __name__ == "__main__":
    main()
