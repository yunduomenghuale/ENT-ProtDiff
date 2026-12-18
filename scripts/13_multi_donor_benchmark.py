#!/usr/bin/env python3
"""Multi-Donor x Multi-Seed Cross-Patient Generalization Benchmark (5 Held-Out Donors x 3 Seeds).
Evaluates ENT-ProtDiff, cVAE, MLP, and Seurat v4 across 5 distinct unseen Tonsil donors with strict
train-donor-only HVG selection and scaling, reporting Mean +/- SD and per-donor win rates."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import yaml
from scipy import io as sp_io
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.transforms import StandardScalerClip, clr_normalize
from src.eval.bio_fidelity import evaluate_biological_fidelity
from src.eval.metrics import compute_numerical_metrics
from src.eval.multidonor import canonical_pearson, write_tables
from src.models.baselines import ConditionalVAE, MLPRegressor
from src.models.diff_mlp import DiffMLPNet
from src.models.diffusion import ConditionalGaussianDiffusion, EMA


# Top 5 largest independent donors spanning multiple cohorts/batches in Human Tonsil Atlas
TARGET_DONORS = [
    "BCLL-15-T",                 # 17,343 cells
    "BCLL-9-T",                  # 14,408 cells
    "BCLL-8-T",                  # 5,332 cells
    "rdFRFhrU_ZdYeOZlf_donor2",  # 1,049 cells (independent batch)
    "B20O1bh7_VmM99YZJ_donor0",  # 932 cells (independent batch)
]
SEEDS = [42, 123, 2024]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_donor_split(
    test_donor: str,
    split_df: pd.DataFrame,
    rna_csr: sparse.csr_matrix,
    adt_clr: np.ndarray,
    all_genes: list[str],
    prot_names: list[str],
    out_dir: Path,
) -> dict:
    """Create strict leakage-free donor-held-out split (train donors -> val donor -> test donor)."""
    donor_vc = split_df["donor"].value_counts()
    rem = [d for d in donor_vc.index if d != test_donor]
    # Pick a medium donor (~900-1100 cells) as val donor so train set retains ~85%+ cells
    val_donor = min(rem, key=lambda d: abs(donor_vc[d] - 1000))
    train_donors = [d for d in rem if d != val_donor]

    tr_idx = np.where(split_df["donor"].isin(train_donors).to_numpy())[0]
    va_idx = np.where((split_df["donor"] == val_donor).to_numpy())[0]
    te_idx = np.where((split_df["donor"] == test_donor).to_numpy())[0]

    # Strict train-only HVG selection
    ad_tr = ad.AnnData(X=rna_csr[tr_idx].copy())
    ad_tr.var_names = all_genes
    sc.pp.normalize_total(ad_tr, target_sum=1e4)
    sc.pp.log1p(ad_tr)
    sc.pp.highly_variable_genes(ad_tr, n_top_genes=2000, flavor="seurat")
    hvg_mask = ad_tr.var["highly_variable"].to_numpy()
    hvg_genes = [g for g, m in zip(all_genes, hvg_mask) if m]

    def norm_log_hvg(mat: sparse.csr_matrix) -> np.ndarray:
        sub = ad.AnnData(X=mat.copy())
        sc.pp.normalize_total(sub, target_sum=1e4)
        sc.pp.log1p(sub)
        return np.asarray(sub.X[:, hvg_mask].toarray(), dtype=np.float32)

    rna_tr_log = norm_log_hvg(rna_csr[tr_idx])
    rna_va_log = norm_log_hvg(rna_csr[va_idx])
    rna_te_log = norm_log_hvg(rna_csr[te_idx])

    rna_scaler = StandardScalerClip(clip_val=10.0).fit(rna_tr_log)
    rna_train = rna_scaler.transform(rna_tr_log)
    rna_val = rna_scaler.transform(rna_va_log)
    rna_test = rna_scaler.transform(rna_te_log)

    prot_train_clr, prot_val_clr, prot_test_clr = adt_clr[tr_idx], adt_clr[va_idx], adt_clr[te_idx]
    prot_scaler = StandardScalerClip(clip_val=None).fit(prot_train_clr)

    # Save minimal metadata & split_cells.csv for Seurat v4 R script
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = split_df.copy()
    sp["split"] = "unassigned"
    sp.iloc[tr_idx, sp.columns.get_loc("split")] = "train"
    sp.iloc[va_idx, sp.columns.get_loc("split")] = "val"
    sp.iloc[te_idx, sp.columns.get_loc("split")] = "test"
    sp.to_csv(out_dir / "split_cells.csv", index=False)
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"hvg_genes": hvg_genes, "protein_names": prot_names, "test_donor": test_donor}, f)

    return {
        "rna_train": rna_train,
        "rna_val": rna_val,
        "rna_test": rna_test,
        "prot_train_scaled": prot_scaler.transform(prot_train_clr),
        "prot_val_clr": prot_val_clr,
        "prot_test_clr": prot_test_clr,
        "prot_train_clr": prot_train_clr,
        "prot_scaler": prot_scaler,
        "y_train": split_df.iloc[tr_idx]["fine_label"].astype(str).to_numpy(),
        "y_test": split_df.iloc[te_idx]["fine_label"].astype(str).to_numpy(),
        "test_ids": split_df.iloc[te_idx]["cell_id"].tolist(),
        "n_train": len(tr_idx),
        "n_val": len(va_idx),
        "n_test": len(te_idx),
    }


def train_and_predict_neural(model_type: str, split: dict, seed: int, device: torch.device) -> np.ndarray:
    set_seed(seed)
    rna_dim = split["rna_train"].shape[1]
    prot_dim = split["prot_train_scaled"].shape[1]
    ds = torch.utils.data.TensorDataset(
        torch.as_tensor(split["rna_train"], dtype=torch.float32),
        torch.as_tensor(split["prot_train_scaled"], dtype=torch.float32),
    )
    dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    rna_va = torch.as_tensor(split["rna_val"], dtype=torch.float32, device=device)
    rna_te = torch.as_tensor(split["rna_test"], dtype=torch.float32, device=device)
    prot_va_clr = split["prot_val_clr"]
    p_scaler = split["prot_scaler"]

    if model_type == "ENT-ProtDiff":
        net = DiffMLPNet(
            rna_dim=rna_dim, prot_dim=prot_dim, d_model=128, n_layers=4, dropout=0.15,
            rna_hidden_dim=512, prot_hidden_dim=256, mlp_dim=320, rna_input_dropout=0.25,
        ).to(device)
        diff = ConditionalGaussianDiffusion(
            model=net, prot_dim=prot_dim, timesteps=1000, schedule="cosine",
            pred_type="x0", lambda_corr=0.0, cosine_s=0.008, prior_frac=0.50,
        ).to(device)
        ema = EMA(net, decay=0.999)
        epochs = 120
    elif model_type == "MLP":
        net = MLPRegressor(rna_dim=rna_dim, prot_dim=prot_dim, hidden_dims=(512, 256, 128), dropout=0.15).to(device)
        epochs = 80
    elif model_type == "cVAE":
        net = ConditionalVAE(rna_dim=rna_dim, prot_dim=prot_dim, cond_dim=128, latent_dim=64, hidden_dim=512, dropout=0.1).to(device)
        epochs = 80
    else:
        raise ValueError(model_type)

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_r, best_pred_te, no_imp = -1.0, None, 0
    for ep in range(1, epochs + 1):
        net.train()
        for rb, pb in dl:
            rb, pb = rb.to(device, non_blocking=True), pb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if model_type == "ENT-ProtDiff":
                loss, _ = diff.training_loss(rb, pb)
            elif model_type == "MLP":
                loss = torch.nn.functional.mse_loss(net(rb), pb)
            else:
                loss, _ = net.loss(rb, pb, beta=0.05 * min(1.0, ep / 10.0), lambda_corr=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if model_type == "ENT-ProtDiff":
                ema.update(net)
        sched.step()

        # Fast validation
        with torch.no_grad():
            if model_type == "ENT-ProtDiff":
                ema.shadow.eval()
                vp = diff.sample_single_step(rna_va, init="zero", model_override=ema.shadow).cpu().numpy()
            elif model_type == "MLP":
                net.eval()
                vp = net(rna_va).cpu().numpy()
            else:
                net.eval()
                vp = net.predict(rna_va).cpu().numpy()
        vp_clr = p_scaler.inverse_transform(vp)
        nm, _ = compute_numerical_metrics(prot_va_clr, vp_clr)
        vr = nm["pearson_mean"]
        if vr > best_r + 1e-5:
            best_r = vr
            no_imp = 0
            with torch.no_grad():
                preds = []
                for i in range(0, len(rna_te), 1024):
                    rb = rna_te[i : i + 1024]
                    if model_type == "ENT-ProtDiff":
                        o = diff.sample_single_step(rb, init="zero", model_override=ema.shadow)
                    elif model_type == "MLP":
                        o = net(rb)
                    else:
                        o = net.predict(rb)
                    preds.append(o.cpu().numpy())
                best_pred_te = p_scaler.inverse_transform(np.concatenate(preds, axis=0))
        else:
            no_imp += 1
            if no_imp >= 18:
                break
    return best_pred_te.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="outputs_multidonor")
    parser.add_argument("--rscript-bin", type=str, default="/home/user/miniconda3/envs/bio_r/bin/Rscript")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load full Tonsil raw matrix ONCE in RAM
    base_dir = Path("data/processed/tonsil_split_seed42")
    exp_dir = Path("data/processed/exported")
    split_df = pd.read_csv(base_dir / "split_cells.csv")
    base_meta = json.load(open(base_dir / "metadata.json", encoding="utf-8"))
    prot_names = list(base_meta["protein_names"])

    all_genes = [l.strip() for l in open(exp_dir / "rna_genes.txt", encoding="utf-8") if l.strip()]
    all_prots = [l.strip() for l in open(exp_dir / "adt_proteins.txt", encoding="utf-8") if l.strip()]
    all_cells = [l.strip() for l in open(exp_dir / "cell_ids.txt", encoding="utf-8") if l.strip()]

    c_map = {c: i for i, c in enumerate(all_cells)}
    p_map = {p: i for i, p in enumerate(all_prots)}
    kept_c = np.array([c_map[c] for c in split_df["cell_id"]], dtype=np.int64)
    kept_p = np.array([p_map[p] for p in prot_names], dtype=np.int64)

    rna_csr = sp_io.mmread(exp_dir / "rna_counts.mtx").T.tocsr().astype(np.float32)[kept_c]
    adt_dense = sp_io.mmread(exp_dir / "adt_counts.mtx").T.tocsr().astype(np.float32)[kept_c].toarray()[:, kept_p]
    adt_clr = clr_normalize(adt_dense)
    print(f"Loaded full Tonsil corpus: {rna_csr.shape[0]} cells x {len(all_genes)} genes x {len(prot_names)} proteins")

    all_rows = []
    for donor in TARGET_DONORS:
        t_d = time.perf_counter()
        d_slug = donor.replace("/", "_")
        split_dir = out_dir / "splits" / d_slug
        print(f"\n================ HELD-OUT DONOR: {donor} ================")
        split = prepare_donor_split(donor, split_df, rna_csr, adt_clr, all_genes, prot_names, split_dir)
        print(f"Split ready: train={split['n_train']} | val={split['n_val']} | test={split['n_test']}")

        # Fit shared reference LogisticRegression on ground-truth train proteins ONCE per donor
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        ref_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=42))
        ref_clf.fit(split["prot_train_clr"], split["y_train"])

        def eval_pred(model_name: str, seed: int, pred: np.ndarray):
            nm, pp = compute_numerical_metrics(split["prot_test_clr"], pred, prot_names)
            can_r = canonical_pearson(pp)
            pp.assign(donor=donor, model=model_name, seed=seed).to_csv(
                split_dir / f"per_protein_{model_name}_{seed}.csv", index=False
            )
            y_hat = ref_clf.predict(pred)
            acc = float(accuracy_score(split["y_test"], y_hat))
            mf1 = float(f1_score(split["y_test"], y_hat, average="macro", zero_division=0))
            wf1 = float(f1_score(split["y_test"], y_hat, average="weighted", zero_division=0))
            row = {
                "donor": donor,
                "n_test_cells": split["n_test"],
                "model": model_name,
                "seed": seed,
                "pearson_all188": nm["pearson_mean"],
                "pearson_can19": can_r,
                "can19_status": "computed_by_name",
                "spearman_all188": nm["spearman_mean"],
                "cell_pearson": nm["cell_pearson_mean"],
                "rmse": nm["rmse"],
                "ref_acc": acc,
                "ref_macro_f1": mf1,
                "ref_weighted_f1": wf1,
            }
            all_rows.append(row)
            print(
                f"  [{donor:24s} | {model_name:12s} | seed={seed}] "
                f"r={nm['pearson_mean']:.4f} | can19={can_r:.4f} | cell_r={nm['cell_pearson_mean']:.4f} | "
                f"RMSE={nm['rmse']:.4f} | Acc={acc:.4f} | MacroF1={mf1:.4f}"
            )

        # 1. Run 3 seeds for ENT-ProtDiff, cVAE, MLP
        for mname in ["ENT-ProtDiff", "cVAE", "MLP"]:
            for seed in SEEDS:
                pred = train_and_predict_neural(mname, split, seed, device)
                eval_pred(mname, seed, pred)

        # 2. Run Seurat v4 (deterministic PCA anchor transfer)
        seurat_csv = out_dir / "splits" / d_slug / "seurat_v4.csv"
        cmd = [args.rscript_bin, "scripts/06b_run_seurat_v4.R", str(exp_dir), str(split_dir), str(seurat_csv)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        s_df = pd.read_csv(seurat_csv, index_col=0)
        s_pred = s_df.loc[split["test_ids"], prot_names].to_numpy(dtype=np.float32)
        eval_pred("Seurat v4", 42, s_pred)
        print(f"Finished donor {donor} in {time.perf_counter() - t_d:.1f}s")

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(out_dir / "metrics" / "multidonor_5x3_raw.csv", index=False)

    sum_df = write_tables(raw_df, out_dir / "metrics")
    print("\n=== 5-DONOR x 3-SEED CROSS-PATIENT SUMMARY (Mean +/- SD across 5 Unseen Donors) ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
