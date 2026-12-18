#!/usr/bin/env python3
"""Master evaluation script: Dimension 1 (numerical) + Dimension 2 (biological fidelity) + paper figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import load_processed_split
from src.eval.bio_fidelity import evaluate_biological_fidelity
from src.eval.metrics import CANONICAL_ENT, compute_numerical_metrics
from src.eval.plotting import (
    plot_marker_scatters,
    plot_model_comparison_bar,
    plot_per_protein_boxplot,
    plot_sampling_tradeoff,
    plot_umap_comparison,
)


MODEL_REGISTRY = [
    ("ENT-ProtDiff", "diff_mlp"),
    ("MLP", "mlp"),
    ("cVAE", "cvae"),
    ("totalVI", "totalvi"),
    ("sciPENN", "scipenn"),
    ("Seurat v4", "seurat_v4"),
]

ABLATION_REGISTRY = [
    ("ENT-ProtDiff (Default: Cosine + x0 + Pure MSE)", "diff_mlp"),
    ("+ Corr Loss (lambda_corr=0.25, Clustering Variant)", "diffmlp_with_corr"),
    ("w/o Cosine Schedule (Linear)", "diffmlp_linear_mse"),
    ("w/o x0-pred (Fair Pure-MSE eps-pred, DDIM-20x5)", "diffmlp_eps_fair"),
    ("w/o Diffusion (MLP, Pure MSE)", "mlp_mse"),
    ("w/o Diffusion (MLP, MSE+Corr)", "mlp"),
]


def load_prediction(pred_dir: Path, stem: str, expected_test_ids: list[str], prot_names: list[str]) -> np.ndarray | None:
    npy_path = pred_dir / f"{stem}.npy"
    if npy_path.exists():
        return np.load(npy_path).astype(np.float32)
    csv_path = pred_dir / f"{stem}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col=0)
        return df.loc[expected_test_ids, prot_names].to_numpy(dtype=np.float32)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=str, default="data/processed/tonsil_split_seed42")
    parser.add_argument("--out-root", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    proc_dir = Path(args.processed_dir)
    out_root = Path(args.out_root)
    pred_dir = out_root / "predictions"
    metrics_dir = out_root / "metrics"
    fig_dir = out_root / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = load_processed_split(proc_dir)
    split_df = pd.read_csv(proc_dir / "split_cells.csv")
    arrays = np.load(proc_dir / "arrays.npz")
    train_idx = arrays["train_idx"]
    test_idx = arrays["test_idx"]

    y_train_fine = split_df.iloc[train_idx]["fine_label"].to_numpy()
    y_test_fine = split_df.iloc[test_idx]["fine_label"].to_numpy()
    y_train_coarse = split_df.iloc[train_idx]["coarse_label"].to_numpy()
    y_test_coarse = split_df.iloc[test_idx]["coarse_label"].to_numpy()
    has_cd4 = "cd4_fine_label" in split_df.columns
    if has_cd4:
        cd4_tr_lbl = split_df.iloc[train_idx]["cd4_fine_label"].astype(str).to_numpy()
        cd4_te_lbl = split_df.iloc[test_idx]["cd4_fine_label"].astype(str).to_numpy()
        cd4_tr_mask = (cd4_tr_lbl != "NA") & (cd4_tr_lbl != "nan")
        cd4_te_mask = (cd4_te_lbl != "NA") & (cd4_te_lbl != "nan")
        has_cd4 = bool(cd4_tr_mask.sum() >= 200 and cd4_te_mask.sum() >= 50)
    expected_test_ids = split_df.iloc[test_idx]["cell_id"].tolist()

    prot_names = data["meta"]["protein_names"]
    prot_train_clr = data["prot_train_clr"]
    prot_test_clr = data["prot_test_clr"]

    print(f"Evaluating on {len(test_idx)} test cells, {len(prot_names)} proteins, "
          f"{len(np.unique(y_test_fine))} fine immune subtypes...")

    # Reference bounds: True Protein (upper bound) and RNA-only (transcriptome baseline)
    print("Computing reference biological fidelity bounds (True Protein & RNA-only)...")
    bio_true_fine = evaluate_biological_fidelity(prot_train_clr, y_train_fine, prot_test_clr, y_test_fine, seed=args.seed)
    bio_rna_fine = evaluate_biological_fidelity(
        data["rna_train"], y_train_fine, data["rna_test"], y_test_fine, seed=args.seed, run_ref_clf=True
    )
    bio_true_coarse = evaluate_biological_fidelity(
        prot_train_clr, y_train_coarse, prot_test_clr, y_test_coarse, seed=args.seed
    )

    main_rows = []
    per_protein_map: dict[str, pd.DataFrame] = {}

    # Fit shared reference classifiers ONCE on ground-truth training data (identical math, 7x faster!)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fusion_train = np.concatenate([data["rna_train"], prot_train_clr], axis=1)
    fusion_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=args.seed))
    fusion_clf.fit(fusion_train, y_train_fine)

    for display_name, stem in MODEL_REGISTRY:
        pred = load_prediction(pred_dir, stem, expected_test_ids, prot_names)
        if pred is None:
            print(f"  [SKIP] Missing prediction for {display_name} ({stem})")
            continue
        num_m, pp_df = compute_numerical_metrics(prot_test_clr, pred, prot_names)
        bio_fine = evaluate_biological_fidelity(prot_train_clr, y_train_fine, pred, y_test_fine, seed=args.seed)
        bio_coarse = evaluate_biological_fidelity(prot_train_clr, y_train_coarse, pred, y_test_coarse, seed=args.seed)

        # Multimodal fusion (RNA + Predicted Protein) evaluated with the shared reference fusion classifier
        fusion_test = np.concatenate([data["rna_test"], pred], axis=1)
        f_preds = fusion_clf.predict(fusion_test)
        bio_fusion = {
            "ref_cls_acc": float(accuracy_score(y_test_fine, f_preds)),
            "ref_cls_macro_f1": float(f1_score(y_test_fine, f_preds, average="macro", zero_division=0)),
        }

        row = {"model": display_name, **num_m, **bio_fine}
        row["coarse_ref_acc"] = bio_coarse["ref_cls_acc"]
        row["coarse_ari"] = bio_coarse["leiden_ari_best"]
        row["fusion_ref_acc"] = bio_fusion["ref_cls_acc"]
        row["fusion_ref_macro_f1"] = bio_fusion["ref_cls_macro_f1"]
        if has_cd4:
            bio_cd4 = evaluate_biological_fidelity(
                prot_train_clr[cd4_tr_mask],
                cd4_tr_lbl[cd4_tr_mask],
                pred[cd4_te_mask],
                cd4_te_lbl[cd4_te_mask],
                seed=args.seed,
            )
            row["cd4_ref_acc"] = bio_cd4["ref_cls_acc"]
            row["cd4_ref_macro_f1"] = bio_cd4["ref_cls_macro_f1"]
            row["cd4_leiden_ari"] = bio_cd4["leiden_ari_best"]
        main_rows.append(row)
        per_protein_map[display_name] = pp_df
        pp_df.to_csv(metrics_dir / f"per_protein_{stem}.csv", index=False)

        print(
            f"  [{display_name:14s}] Pearson={num_m['pearson_mean']:.4f} | Spearman={num_m['spearman_mean']:.4f} | "
            f"RMSE={num_m['rmse']:.4f} | Fine-Acc={bio_fine['ref_cls_acc']:.4f} | "
            f"Macro-F1={bio_fine['ref_cls_macro_f1']:.4f} | ARI={bio_fine['leiden_ari_best']:.4f}"
        )

    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(metrics_dir / "table1_main_comparison.csv", index=False)

    # Table 1b: Stratified Protein Panel Comparison (All 188 vs Expressed vs Active vs Canonical ENT Immune Panel)
    raw_h5ad = proc_dir / "tonsil_hvg_raw.h5ad"
    if raw_h5ad.exists() and len(per_protein_map) > 0:
        import anndata as ad
        raw_ad = ad.read_h5ad(raw_h5ad)
        p99 = np.percentile(raw_ad.obsm["protein_counts"], 99, axis=0)
        p99_map = dict(zip(list(raw_ad.uns["protein_names"]), p99))
        canonical_set = CANONICAL_ENT | {"CD8a"}
        strat_rows = []
        for display_name, pp_df in per_protein_map.items():
            p99_col = pp_df["protein"].map(p99_map)
            m_exp = p99_col >= 20
            m_act = p99_col >= 50
            m_can = pp_df["protein"].isin(canonical_set)
            strat_rows.append(
                {
                    "model": display_name,
                    "all188_pearson": float(pp_df["pearson"].mean()),
                    "expressed87_pearson": float(pp_df.loc[m_exp, "pearson"].mean()),
                    "active32_pearson": float(pp_df.loc[m_act, "pearson"].mean()),
                    "canonical_ent_pearson": float(pp_df.loc[m_can, "pearson"].mean()),
                    "canonical_ent_spearman": float(pp_df.loc[m_can, "spearman"].mean()),
                    "n_canonical": int(m_can.sum()),
                }
            )
        strat_df = pd.DataFrame(strat_rows)
        strat_df.to_csv(metrics_dir / "table1b_protein_panel_stratified.csv", index=False)
        print("\n=== Stratified Protein Panel Pearson r ===")
        print(strat_df.to_string(index=False))

    bounds_rows = [
        {"modality": "True Surface Protein (Oracle)", **bio_true_fine, "coarse_ref_acc": bio_true_coarse["ref_cls_acc"], "coarse_ari": bio_true_coarse["leiden_ari_best"]},
        {"modality": "RNA-only (2000 HVGs)", **bio_rna_fine},
    ]
    if has_cd4:
        b_cd4_true = evaluate_biological_fidelity(
            prot_train_clr[cd4_tr_mask], cd4_tr_lbl[cd4_tr_mask], prot_test_clr[cd4_te_mask], cd4_te_lbl[cd4_te_mask], seed=args.seed
        )
        b_cd4_rna = evaluate_biological_fidelity(
            data["rna_train"][cd4_tr_mask], cd4_tr_lbl[cd4_tr_mask], data["rna_test"][cd4_te_mask], cd4_te_lbl[cd4_te_mask], seed=args.seed
        )
        bounds_rows[0].update({"cd4_ref_acc": b_cd4_true["ref_cls_acc"], "cd4_ref_macro_f1": b_cd4_true["ref_cls_macro_f1"], "cd4_leiden_ari": b_cd4_true["leiden_ari_best"]})
        bounds_rows[1].update({"cd4_ref_acc": b_cd4_rna["ref_cls_acc"], "cd4_ref_macro_f1": b_cd4_rna["ref_cls_macro_f1"], "cd4_leiden_ari": b_cd4_rna["leiden_ari_best"]})
    bounds_df = pd.DataFrame(bounds_rows)
    bounds_df.to_csv(metrics_dir / "biological_bounds.csv", index=False)

    # Component ablation table (both numerical and biological fidelity)
    ablation_rows = []
    for display_name, stem in ABLATION_REGISTRY:
        pred = load_prediction(pred_dir, stem, expected_test_ids, prot_names)
        if pred is None:
            continue
        num_m, _ = compute_numerical_metrics(prot_test_clr, pred, prot_names)
        bio_ab = evaluate_biological_fidelity(prot_train_clr, y_train_fine, pred, y_test_fine, seed=args.seed)
        ablation_rows.append(
            {
                "variant": display_name,
                **num_m,
                "ref_cls_acc": bio_ab["ref_cls_acc"],
                "ref_cls_macro_f1": bio_ab["ref_cls_macro_f1"],
                "leiden_ari_best": bio_ab["leiden_ari_best"],
            }
        )
    if ablation_rows:
        ablation_df = pd.DataFrame(ablation_rows)
        ablation_df.to_csv(metrics_dir / "table3_component_ablation.csv", index=False)

    # Generate publication figures
    if len(main_df) > 0:
        plot_model_comparison_bar(main_df, fig_dir / "fig1_model_comparison.png")
        plot_per_protein_boxplot(per_protein_map, fig_dir / "fig2_per_protein_boxplot.png")

    ent_pred = load_prediction(pred_dir, "diff_mlp", expected_test_ids, prot_names)
    if ent_pred is not None:
        plot_marker_scatters(prot_test_clr, ent_pred, prot_names, fig_dir / "fig3_marker_scatters.png")
        plot_umap_comparison(
            data["rna_test"], prot_test_clr, ent_pred, y_test_fine, fig_dir / "fig4_tonsil_umap.png", seed=args.seed
        )

    sampling_csv = metrics_dir / "sampling_ablation_diff_mlp.csv"
    if sampling_csv.exists():
        sampling_df = pd.read_csv(sampling_csv)
        plot_sampling_tradeoff(sampling_df, fig_dir / "fig5_sampling_tradeoff.png")

    print("\nAll tables and figures saved under:", out_root)


if __name__ == "__main__":
    main()
