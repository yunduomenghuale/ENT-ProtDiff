"""Dimension 1: Numerical prediction accuracy metrics (per-protein Pearson/Spearman, RMSE, per-cell Pearson)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


CANONICAL_ENT = frozenset({
    "CD3", "CD4", "CD8", "CD19", "CD20", "CD38", "CD45RA", "CD45RO",
    "CD279-(PD-1)", "CD278-(ICOS)", "HLA-DR", "CD5", "CD2", "CD21", "CD10",
    "CD138-(Syndecan-1)", "TCR-alpha-beta", "CD40", "CD27",
})


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r, _ = pearsonr(a, b)
    return float(0.0 if np.isnan(r) else r)


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r, _ = spearmanr(a, b)
    return float(0.0 if np.isnan(r) else r)


def compute_numerical_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    protein_names: list[str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute overall and per-protein numerical prediction metrics.

    Args:
        y_true: (N_cells, P_proteins) ground-truth CLR protein expression.
        y_pred: (N_cells, P_proteins) predicted CLR protein expression.
        protein_names: Optional list of P protein names.

    Returns:
        summary: Dict of aggregate scalar metrics.
        per_protein_df: DataFrame with per-protein Pearson, Spearman, RMSE, MAE.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    assert y_true.shape == y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"
    n_cells, n_prots = y_true.shape
    if protein_names is None:
        protein_names = [f"P{i}" for i in range(n_prots)]

    # Per-protein metrics
    prot_pearson = np.array([safe_pearson(y_true[:, j], y_pred[:, j]) for j in range(n_prots)])
    prot_spearman = np.array([safe_spearman(y_true[:, j], y_pred[:, j]) for j in range(n_prots)])
    prot_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
    prot_mae = np.mean(np.abs(y_true - y_pred), axis=0)

    # Vectorized per-cell Pearson
    yt_c = y_true - y_true.mean(axis=1, keepdims=True)
    yp_c = y_pred - y_pred.mean(axis=1, keepdims=True)
    num = np.sum(yt_c * yp_c, axis=1)
    den = np.sqrt(np.sum(yt_c ** 2, axis=1) * np.sum(yp_c ** 2, axis=1))
    cell_pearson = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)

    overall_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    overall_mae = float(np.mean(np.abs(y_true - y_pred)))

    summary: dict[str, Any] = {
        "pearson_mean": float(np.mean(prot_pearson)),
        "pearson_median": float(np.median(prot_pearson)),
        "pearson_std": float(np.std(prot_pearson)),
        "spearman_mean": float(np.mean(prot_spearman)),
        "spearman_median": float(np.median(prot_spearman)),
        "cell_pearson_mean": float(np.mean(cell_pearson)),
        "cell_pearson_median": float(np.median(cell_pearson)),
        "rmse": overall_rmse,
        "mae": overall_mae,
        "n_cells": int(n_cells),
        "n_proteins": int(n_prots),
    }

    per_protein_df = pd.DataFrame(
        {
            "protein": protein_names,
            "pearson": prot_pearson,
            "spearman": prot_spearman,
            "rmse": prot_rmse,
            "mae": prot_mae,
            "true_mean": y_true.mean(axis=0),
            "true_std": y_true.std(axis=0),
        }
    ).sort_values("pearson", ascending=False).reset_index(drop=True)

    return summary, per_protein_df
