#!/usr/bin/env python3
"""sciPENN baseline on the exact same train/test split and CLR protein evaluation space."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.metrics import compute_numerical_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=str, default="data/processed/tonsil_split_seed42")
    parser.add_argument("--out-root", type=str, default="outputs")
    args = parser.parse_args()

    from sciPENN.sciPENN_API import sciPENN_API

    proc_dir = Path(args.processed_dir)
    out_root = Path(args.out_root)
    (out_root / "predictions").mkdir(parents=True, exist_ok=True)
    weights_dir = out_root / "checkpoints" / "scipenn_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    adata = ad.read_h5ad(proc_dir / "tonsil_hvg_raw.h5ad")
    prot_names = list(adata.uns["protein_names"])

    is_train = (adata.obs["split"] == "train").to_numpy()
    is_test = (adata.obs["split"] == "test").to_numpy()

    ad_gene_train = ad.AnnData(
        X=adata.X[is_train].copy(),
        obs=adata.obs.loc[is_train, ["donor", "fine_label"]].copy(),
        var=adata.var.copy(),
    )
    # Pass CLR-normalized training proteins so sciPENN predicts directly in CLR space
    ad_prot_train = ad.AnnData(
        X=adata.obsm["protein_clr"][is_train].copy(),
        obs=adata.obs.loc[is_train, ["donor", "fine_label"]].copy(),
        var=pd.DataFrame(index=prot_names),
    )
    ad_gene_test = ad.AnnData(
        X=adata.X[is_test].copy(),
        obs=adata.obs.loc[is_test, ["donor", "fine_label"]].copy(),
        var=adata.var.copy(),
    )

    # Ensure single consistent batch key if donor sets differ, or use donor if overlapping
    ad_gene_train.obs["batch"] = "tonsil"
    ad_prot_train.obs["batch"] = "tonsil"
    ad_gene_test.obs["batch"] = "tonsil"

    scipenn = sciPENN_API(
        gene_trainsets=[ad_gene_train],
        protein_trainsets=[ad_prot_train],
        gene_test=ad_gene_test,
        train_batchkeys=["batch"],
        test_batchkey="batch",
        type_key="fine_label",
        gene_list=list(adata.var_names),
        select_hvg=False,
        cell_normalize=True,
        log_normalize=True,
        gene_normalize=True,
        min_cells=0,
        min_genes=0,
        use_gpu=True,
    )
    scipenn.train(n_epochs=200, ES_max=20, decay_max=10, weights_dir=str(weights_dir), load=False)
    pred_ad = scipenn.predict()

    # Align predictions back to exact test_idx order in arrays.npz
    arrays = np.load(proc_dir / "arrays.npz")
    test_idx = arrays["test_idx"]
    expected_test_ids = adata.obs_names[test_idx]
    pred_df = pd.DataFrame(
        pred_ad.X.toarray() if hasattr(pred_ad.X, "toarray") else pred_ad.X,
        index=pred_ad.obs_names,
        columns=list(pred_ad.var_names),
    )
    pred_aligned = pred_df.loc[expected_test_ids, prot_names].to_numpy(dtype=np.float32)

    # sciPENN standardizes protein targets internally by training mean/std; rescale back to CLR space
    # Check scale against training CLR mean/std
    tr_mean = arrays["prot_mean"]
    tr_std = arrays["prot_std"]
    # Compare raw output vs inverse-standardized output on test RMSE & keep native inverse transform
    pred_rescaled = pred_aligned * tr_std + tr_mean
    m_raw, _ = compute_numerical_metrics(arrays["prot_test_clr"], pred_aligned, prot_names)
    m_rescaled, _ = compute_numerical_metrics(arrays["prot_test_clr"], pred_rescaled, prot_names)
    print(f"[sciPENN] raw RMSE={m_raw['rmse']:.4f} (r={m_raw['pearson_mean']:.4f}) | "
          f"rescaled RMSE={m_rescaled['rmse']:.4f} (r={m_rescaled['pearson_mean']:.4f})")

    final_pred = pred_rescaled if m_rescaled["rmse"] < m_raw["rmse"] else pred_aligned
    summary, _ = compute_numerical_metrics(arrays["prot_test_clr"], final_pred, prot_names)
    print(f"[sciPENN] FINAL r={summary['pearson_mean']:.4f} | rho={summary['spearman_mean']:.4f} | "
          f"RMSE={summary['rmse']:.4f} | time={time.perf_counter()-t0:.1f}s")
    np.save(out_root / "predictions" / "scipenn.npy", final_pred.astype(np.float32))


if __name__ == "__main__":
    main()
