#!/usr/bin/env python3
"""Add MCD (ICLR 2026, Heun-18 K=5) and totalVI across ALL 5 held-out Tonsil donors
so Table 7A/7B provides full 6-model coverage across all 5 unseen patients."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import torch
from scipy import io as sp_io
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import StandardScalerClip, clr_normalize
from src.eval.bio_fidelity import evaluate_reference_classifier
from src.eval.metrics import compute_numerical_metrics
from src.eval.multidonor import write_tables

# Reuse exact 5-donor split builder from script 13 & MCD implementation from script 15
spec13 = importlib.util.spec_from_file_location("s13", PROJECT_ROOT / "scripts" / "13_multi_donor_benchmark.py")
s13 = importlib.util.module_from_spec(spec13)
spec13.loader.exec_module(s13)

spec15 = importlib.util.spec_from_file_location("s15", PROJECT_ROOT / "scripts" / "15_diffusion_competitors.py")
s15 = importlib.util.module_from_spec(spec15)
spec15.loader.exec_module(s15)


def run_totalvi_on_donor(
    rna_csr: sparse.csr_matrix,
    adt_raw: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    hvg_mask: np.ndarray,
    prot_names: list[str],
    seed: int = 42,
) -> np.ndarray:
    """Train totalVI strictly on train donors with test-donor proteins zeroed out (zero leakage)."""
    scvi.settings.seed = seed
    comb_idx = np.concatenate([tr_idx, te_idx])
    x_rna = rna_csr[comb_idx][:, hvg_mask].toarray().astype(np.float32)
    x_adt = adt_raw[comb_idx].copy().astype(np.float32)
    n_tr = len(tr_idx)
    x_adt[n_tr:, :] = 0.0  # mask test proteins completely

    adata = ad.AnnData(X=x_rna)
    adata.obs["batch"] = ["train"] * n_tr + ["test"] * len(te_idx)
    adata.obsm["protein_expression"] = pd.DataFrame(
        x_adt, index=adata.obs_names, columns=prot_names
    )
    scvi.model.TOTALVI.setup_anndata(
        adata, batch_key="batch", protein_expression_obsm_key="protein_expression"
    )
    model = scvi.model.TOTALVI(adata, n_latent=20)
    model.train(max_epochs=150, batch_size=256, early_stopping=True, early_stopping_patience=15, plan_kwargs={"lr": 4e-3})
    _, prot_pred = model.get_normalized_expression(
        adata[n_tr:], n_samples=15, return_mean=True, transform_batch="train"
    )
    return clr_normalize(np.maximum(prot_pred.to_numpy(dtype=np.float32), 0.0))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = PROJECT_ROOT / "data" / "processed" / "exported"
    split_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "tonsil_split_seed42" / "split_cells.csv")
    all_genes = [line.strip() for line in open(exp_dir / "rna_genes.txt", encoding="utf-8") if line.strip()]
    all_prots = [line.strip() for line in open(exp_dir / "adt_proteins.txt", encoding="utf-8") if line.strip()]

    # Align exported matrices to split_cells.csv cell_ids and 188 non-isotype proteins
    cell_ids_exp = [line.strip() for line in open(exp_dir / "cell_ids.txt", encoding="utf-8") if line.strip()]
    c2i = {c: i for i, c in enumerate(cell_ids_exp)}
    row_idx = np.array([c2i[c] for c in split_df["cell_id"].astype(str)], dtype=np.int64)

    meta_main = pd.read_json(PROJECT_ROOT / "data" / "processed" / "tonsil_split_seed42" / "metadata.json", typ="series")
    prot_names = list(meta_main["protein_names"])
    p2i = {p: i for i, p in enumerate(all_prots)}
    col_p = np.array([p2i[p] for p in prot_names], dtype=np.int64)

    print("Loading exported Tonsil RNA & ADT matrices...")
    rna_csr = sp_io.mmread(exp_dir / "rna_counts.mtx").T.tocsr()[row_idx]
    adt_raw = sp_io.mmread(exp_dir / "adt_counts.mtx").T.tocsr()[row_idx][:, col_p].toarray().astype(np.float32)
    adt_clr = clr_normalize(adt_raw)
    print(f"Loaded aligned matrices: RNA={rna_csr.shape}, ADT={adt_raw.shape}")

    out_csv = PROJECT_ROOT / "outputs_multidonor" / "metrics" / "multidonor_5_mcd_totalvi.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        existing_df = pd.read_csv(out_csv)
        rows = existing_df.to_dict("records")
        done = {(r["donor"], r["model"]) for r in rows}
        print(f"Resuming from {out_csv}: {len(done)} (donor, model) pairs already done.")
    else:
        rows = []
        done = set()

    for test_donor in s13.TARGET_DONORS:
        need_mcd = (test_donor, "MCD (ICLR 2026, K=5)") not in done
        need_tvi = (test_donor, "totalVI") not in done
        if not need_mcd and not need_tvi:
            print(f"\n[Skip] {test_donor}: both MCD and totalVI already completed.")
            continue
        t0 = time.perf_counter()
        print(f"\n==================== Held-out Donor: {test_donor} ====================")
        donor_vc = split_df["donor"].value_counts()
        rem = [d for d in donor_vc.index if d != test_donor]
        val_donor = min(rem, key=lambda d: abs(donor_vc[d] - 1000))
        train_donors = [d for d in rem if d != val_donor]

        tr_idx = np.where(split_df["donor"].isin(train_donors).to_numpy())[0]
        va_idx = np.where((split_df["donor"] == val_donor).to_numpy())[0]
        te_idx = np.where((split_df["donor"] == test_donor).to_numpy())[0]

        ad_tr = ad.AnnData(X=rna_csr[tr_idx].copy())
        ad_tr.var_names = all_genes
        sc.pp.normalize_total(ad_tr, target_sum=1e4)
        sc.pp.log1p(ad_tr)
        sc.pp.highly_variable_genes(ad_tr, n_top_genes=2000, flavor="seurat")
        hvg_mask = ad_tr.var["highly_variable"].to_numpy()

        def norm_hvg(idx):
            sub = ad.AnnData(X=rna_csr[idx].copy())
            sc.pp.normalize_total(sub, target_sum=1e4)
            sc.pp.log1p(sub)
            return np.asarray(sub.X[:, hvg_mask].toarray(), dtype=np.float32)

        x_tr_log, x_va_log, x_te_log = norm_hvg(tr_idx), norm_hvg(va_idx), norm_hvg(te_idx)
        rna_scaler = StandardScalerClip(clip_val=10.0).fit(x_tr_log)
        x_tr = rna_scaler.transform(x_tr_log)
        x_va = rna_scaler.transform(x_va_log)
        x_te = rna_scaler.transform(x_te_log)

        y_tr_clr, y_va_clr, y_te_clr = adt_clr[tr_idx], adt_clr[va_idx], adt_clr[te_idx]
        prot_scaler = StandardScalerClip(clip_val=None).fit(y_tr_clr)
        y_tr_z = prot_scaler.transform(y_tr_clr)
        ct_tr = split_df.iloc[tr_idx]["fine_label"].astype(str).to_numpy()
        ct_te = split_df.iloc[te_idx]["fine_label"].astype(str).to_numpy()

        # 1. MCD (ICLR 2026, Heun-18 K=5)
        if need_mcd:
            mcd = s15.train_mcd(x_tr, y_tr_z, x_va, y_va_clr, prot_scaler.mean_, prot_scaler.std_, device, batch_size=512, epochs=100, patience=20)
            raw_mcd, _ = s15.predict_batched(lambda xb: mcd.sample_heun(xb, 18, n_samples=5), x_te, device)
            y_mcd = raw_mcd * prot_scaler.std_ + prot_scaler.mean_
            summ_m, _ = compute_numerical_metrics(y_te_clr, y_mcd, prot_names)
            bio_m = evaluate_reference_classifier(y_tr_clr, ct_tr, y_mcd, ct_te, seed=42)
            rows.append({
                "donor": test_donor,
                "model": "MCD (ICLR 2026, K=5)",
                "n_test_cells": len(te_idx),
                "pearson_all188": summ_m["pearson_mean"],
                "spearman_all188": summ_m["spearman_mean"],
                "cell_pearson": summ_m["cell_pearson_mean"],
                "rmse": summ_m["rmse"],
                "ref_acc": bio_m["ref_cls_acc"],
                "ref_macro_f1": bio_m["ref_cls_macro_f1"],
            })
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"  MCD     | r={summ_m['pearson_mean']:.4f} | rho={summ_m['spearman_mean']:.4f} | cell_r={summ_m['cell_pearson_mean']:.4f} | RMSE={summ_m['rmse']:.4f} | Acc={bio_m['ref_cls_acc']:.4f} | MF1={bio_m['ref_cls_macro_f1']:.4f}")

        # 2. totalVI
        if need_tvi:
            y_tvi = run_totalvi_on_donor(rna_csr, adt_raw, tr_idx, te_idx, hvg_mask, prot_names, seed=42)
            summ_t, _ = compute_numerical_metrics(y_te_clr, y_tvi, prot_names)
            bio_t = evaluate_reference_classifier(y_tr_clr, ct_tr, y_tvi, ct_te, seed=42)
            rows.append({
                "donor": test_donor,
                "model": "totalVI",
                "n_test_cells": len(te_idx),
                "pearson_all188": summ_t["pearson_mean"],
                "spearman_all188": summ_t["spearman_mean"],
                "cell_pearson": summ_t["cell_pearson_mean"],
                "rmse": summ_t["rmse"],
                "ref_acc": bio_t["ref_cls_acc"],
                "ref_macro_f1": bio_t["ref_cls_macro_f1"],
            })
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"  totalVI | r={summ_t['pearson_mean']:.4f} | rho={summ_t['spearman_mean']:.4f} | cell_r={summ_t['cell_pearson_mean']:.4f} | RMSE={summ_t['rmse']:.4f} | Acc={bio_t['ref_cls_acc']:.4f} | MF1={bio_t['ref_cls_macro_f1']:.4f} | ({time.perf_counter()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    print("\n=== 5-Donor Summary: MCD & totalVI (Mean +/- SD) ===")
    for mname, grp in df.groupby("model"):
        print(
            f"  {mname:22s} | r={grp['pearson_all188'].mean():.4f}+/-{grp['pearson_all188'].std(ddof=1):.4f} | "
            f"rho={grp['spearman_all188'].mean():.4f}+/-{grp['spearman_all188'].std(ddof=1):.4f} | "
            f"cell_r={grp['cell_pearson'].mean():.4f}+/-{grp['cell_pearson'].std(ddof=1):.4f} | "
            f"RMSE={grp['rmse'].mean():.4f}+/-{grp['rmse'].std(ddof=1):.4f} | "
            f"Acc={grp['ref_acc'].mean():.4f}+/-{grp['ref_acc'].std(ddof=1):.4f} | "
            f"MF1={grp['ref_macro_f1'].mean():.4f}+/-{grp['ref_macro_f1'].std(ddof=1):.4f}"
        )
    raw = out_csv.parent / "multidonor_5x3_raw.csv"
    if raw.exists():
        write_tables(pd.read_csv(raw), out_csv.parent)
    print(f"Saved to {out_csv}")


if __name__ == "__main__":
    main()
