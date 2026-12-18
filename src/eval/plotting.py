"""Publication-ready matplotlib/seaborn figures for ENT-ProtDiff."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns


sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def plot_model_comparison_bar(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Multi-panel comparison of numerical accuracy and biological fidelity across all models."""
    metrics = [
        ("pearson_mean", "Per-Protein Pearson r (↑)"),
        ("spearman_mean", "Per-Protein Spearman ρ (↑)"),
        ("rmse", "Overall RMSE (↓)"),
        ("ref_cls_macro_f1", "Immune Subtype Macro-F1 (↑)"),
        ("leiden_ari_best", "Leiden Clustering ARI (↑)"),
    ]
    available = [(k, lbl) for k, lbl in metrics if k in summary_df.columns]
    fig, axes = plt.subplots(1, len(available), figsize=(4.2 * len(available), 4.5), dpi=220)
    if len(available) == 1:
        axes = [axes]

    palette = [
        "#D62728" if "ENT-ProtDiff" in m else "#4C72B0"
        for m in summary_df["model"]
    ]

    for ax, (col, title) in zip(axes, available):
        vals = summary_df[col].to_numpy()
        y_pos = np.arange(len(summary_df))
        bars = ax.barh(y_pos, vals, color=palette, alpha=0.9, edgecolor="black", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(summary_df["model"])
        ax.invert_yaxis()
        ax.set_title(title, fontweight="bold")
        max_v = float(np.nanmax(vals)) if len(vals) > 0 else 1.0
        ax.set_xlim(0.0, max_v * 1.18 if max_v > 0 else 1.0)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(v + (0.015 * max_v if max_v > 0 else 0.01), bar.get_y() + bar.get_height() / 2,
                        f"{v:.3f}", va="center", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_protein_boxplot(per_protein_map: dict[str, pd.DataFrame], out_path: Path) -> None:
    """Distribution of per-protein Pearson r across models."""
    rows = []
    for name, df in per_protein_map.items():
        for v in df["pearson"].to_numpy():
            rows.append({"Model": name, "Pearson r": v})
    long_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    order = (
        long_df.groupby("Model")["Pearson r"].mean().sort_values(ascending=False).index.tolist()
    )
    palette = {m: ("#D62728" if "ENT-ProtDiff" in m else "#5DA5DA") for m in order}
    sns.boxplot(data=long_df, x="Model", y="Pearson r", order=order, palette=palette, width=0.55, fliersize=2.5, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.set_title("Per-Protein Pearson Correlation Distribution (Human Tonsil CITE-seq)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Per-Protein Pearson r")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sampling_tradeoff(sampling_df: pd.DataFrame, out_path: Path) -> None:
    """Accuracy vs inference speed trade-off across 1-step, DDIM, and DDPM."""
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=220)

    family_meta = {
        "single_step": ("Single-Step x0 (Default)", "#D62728"),
        "ddim": ("DDIM Fast Sampling", "#1F77B4"),
        "ddpm": ("Full DDPM (1000 steps)", "#2CA02C"),
    }
    plotted_methods: set[str] = set()
    for _, row in sampling_df.iterrows():
        m = str(row["method"])
        lbl, col = family_meta.get(m, (m, "#555555"))
        ax.scatter(
            row["sec_per_10k_cells"],
            row["pearson_mean"],
            s=125,
            c=col,
            edgecolor="black",
            linewidth=0.9,
            zorder=5,
            label=lbl if m not in plotted_methods else None,
        )
        plotted_methods.add(m)

    # Non-overlapping label offsets keyed by sampler name
    offsets = {
        "single_step_zero": (14, 14, "left"),
        "single_step_noise_k1": (14, -18, "left"),
        "single_step_noise_k5": (14, 0, "left"),
        "ddim_20_k5": (12, 2, "left"),
        "ddim_10": (-8, 18, "center"),
        "ddim_20": (12, -16, "left"),
        "ddim_50": (0, 22, "center"),
        "ddpm_1000": (-10, 18, "right"),
    }
    for _, row in sampling_df.iterrows():
        sname = str(row["sampler"])
        dx, dy, ha = offsets.get(sname, (10, 6, "left"))
        ax.annotate(
            f"{sname} (r={row['pearson_mean']:.4f})",
            xy=(row["sec_per_10k_cells"], row["pearson_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.75, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    ax.set_xscale("log")
    x_min = float(sampling_df["sec_per_10k_cells"].min())
    x_max = float(sampling_df["sec_per_10k_cells"].max())
    y_min = float(sampling_df["pearson_mean"].min())
    y_max = float(sampling_df["pearson_mean"].max())
    ax.set_xlim(x_min * 0.45, x_max * 2.8)
    ax.set_ylim(y_min - 0.012, y_max + 0.014)
    ax.set_xlabel("Inference Time (seconds per 10,000 cells, log scale)")
    ax.set_ylabel("Mean Per-Protein Pearson r")
    ax.set_title("ENT-ProtDiff Inference Efficiency vs. Accuracy Ablation (Human Tonsil CITE-seq)", fontweight="bold")
    ax.legend(title="Sampler Family", loc="center left", frameon=True, framealpha=0.92, fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_marker_scatters(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    protein_names: list[str],
    out_path: Path,
    markers: tuple[str, ...] = ("CD4", "CD8", "CD19", "CD3", "CD45RA", "CD45RO", "CD279", "PD-1", "CD20", "CD38"),
) -> None:
    """True vs predicted density scatter plots for canonical tonsil immune surface markers."""
    selected_idx = []
    selected_names = []
    lower_names = [p.lower() for p in protein_names]
    for m in markers:
        ml = m.lower()
        for idx, pn in enumerate(lower_names):
            if idx in selected_idx:
                continue
            if pn == ml or pn.startswith(ml + "-") or pn.startswith(ml + "_") or f"-{ml}" in pn:
                selected_idx.append(idx)
                selected_names.append(protein_names[idx])
                break
        if len(selected_idx) >= 6:
            break

    # Fallback to top correlated proteins if fewer than 6 matched
    if len(selected_idx) < 6:
        corrs = [
            (i, np.corrcoef(y_true[:, i], y_pred[:, i])[0, 1])
            for i in range(len(protein_names))
            if i not in selected_idx and np.std(y_true[:, i]) > 1e-6
        ]
        corrs.sort(key=lambda t: t[1], reverse=True)
        for i, _ in corrs[: 6 - len(selected_idx)]:
            selected_idx.append(i)
            selected_names.append(protein_names[i])

    n_plot = len(selected_idx)
    ncols = 3
    nrows = int(np.ceil(n_plot / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), dpi=220)
    axes = np.atleast_1d(axes).ravel()

    rng = np.random.default_rng(42)
    sample_n = min(5000, y_true.shape[0])
    sub = rng.choice(y_true.shape[0], size=sample_n, replace=False)

    for ax, idx, pname in zip(axes, selected_idx, selected_names):
        yt = y_true[sub, idx]
        yp = y_pred[sub, idx]
        r = np.corrcoef(y_true[:, idx], y_pred[:, idx])[0, 1]
        ax.hexbin(yt, yp, gridsize=35, cmap="magma", mincnt=1, bins="log")
        lims = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
        ax.plot(lims, lims, "c--", linewidth=1.1, alpha=0.8)
        ax.set_title(f"{pname} (r = {r:.3f})", fontweight="bold")
        ax.set_xlabel("Observed CLR")
        ax.set_ylabel("Predicted CLR")

    for ax in axes[n_plot:]:
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_umap_comparison(
    rna_test: np.ndarray,
    prot_true: np.ndarray,
    prot_pred: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    seed: int = 42,
) -> None:
    """Side-by-side UMAP of RNA-only, Ground-Truth Protein, and ENT-ProtDiff Predicted Protein."""
    panels = [
        ("RNA-only (2000 HVGs)", rna_test),
        ("True Surface Proteins (ADT)", prot_true),
        ("ENT-ProtDiff Predicted Proteins", prot_pred),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=220)

    # Keep top 12 most abundant labels for clean legend, group rare as Other
    vc = pd.Series(labels).value_counts()
    top_classes = set(vc.index[:12])
    display_labels = np.array([lbl if lbl in top_classes else "Other" for lbl in labels])
    cats = sorted(set(display_labels))
    cmap = plt.get_cmap("tab20")
    color_map = {c: cmap(i % 20) for i, c in enumerate(cats)}

    for ax, (title, mat) in zip(axes, panels):
        x_clean = np.nan_to_num(np.asarray(mat, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        mean = x_clean.mean(axis=0, keepdims=True)
        std = x_clean.std(axis=0, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        x_scaled = np.clip((x_clean - mean) / std, -10.0, 10.0).astype(np.float32)
        adata = ad.AnnData(X=x_scaled)
        n_pcs = min(30, mat.shape[1] - 1, mat.shape[0] - 1)
        sc.tl.pca(adata, n_comps=n_pcs, random_state=seed)
        sc.pp.neighbors(adata, n_neighbors=15, use_rep="X_pca", random_state=seed)
        sc.tl.umap(adata, random_state=seed)
        xy = adata.obsm["X_umap"]

        for c in cats:
            m = display_labels == c
            ax.scatter(xy[m, 0], xy[m, 1], s=4, alpha=0.7, color=color_map[c], label=c, rasterized=True)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")

    handles, leg_labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        markerscale=2.5,
        fontsize=8.5,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
