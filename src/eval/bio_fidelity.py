"""Dimension 2: Biological fidelity evaluation on fine-grained tonsil immune subpopulations.

Evaluates:
1. Supervised immune subpopulation classification (Accuracy, Macro-F1, Weighted-F1):
   - Reference-trained classifier (fit on ground-truth training ADT, evaluated on test predicted ADT)
     measuring whether predicted proteins lie in the true biological protein manifold.
   - Standalone 5-fold CV classifier on test predicted ADT (measuring intrinsic separability).
2. Unsupervised clustering fidelity (ARI, NMI):
   - Leiden clustering on kNN graph built from predicted proteins vs. ground-truth annotations.
"""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
import scanpy as sc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_reference_classifier(
    x_train_ref: np.ndarray,
    y_train: np.ndarray,
    x_test_query: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
) -> dict[str, float]:
    """Train linear classifier on ground-truth training protein space, evaluate on query test space."""
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=seed,
        ),
    )
    clf.fit(x_train_ref, y_train)
    preds = clf.predict(x_test_query)
    return {
        "ref_cls_acc": float(accuracy_score(y_test, preds)),
        "ref_cls_macro_f1": float(f1_score(y_test, preds, average="macro", zero_division=0)),
        "ref_cls_weighted_f1": float(f1_score(y_test, preds, average="weighted", zero_division=0)),
    }


def evaluate_intrinsic_cv_classifier(
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """5-fold stratified CV on test features to measure intrinsic immune subpopulation separability."""
    # Filter classes with fewer than n_splits cells for CV stability
    vals, counts = np.unique(y_test, return_counts=True)
    valid_classes = vals[counts >= n_splits]
    mask = np.isin(y_test, valid_classes)
    x_sub, y_sub = x_test[mask], y_test[mask]

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, random_state=seed),
    )
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = cross_val_predict(clf, x_sub, y_sub, cv=skf, n_jobs=4)
    return {
        "cv_cls_acc": float(accuracy_score(y_sub, preds)),
        "cv_cls_macro_f1": float(f1_score(y_sub, preds, average="macro", zero_division=0)),
        "cv_cls_weighted_f1": float(f1_score(y_sub, preds, average="weighted", zero_division=0)),
    }


def evaluate_leiden_clustering(
    features: np.ndarray,
    labels: np.ndarray,
    resolutions: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.2),
    n_neighbors: int = 15,
    seed: int = 42,
    unit_scale: bool = False,
) -> dict[str, float]:
    """Build kNN graph and run Leiden clustering; report best and default-res ARI & NMI.

    Note: unit_scale=False (default for CLR surface proteins) avoids amplifying near-zero
    variance background antibodies by 50x relative to biologically informative markers.
    """
    x_clean = np.nan_to_num(np.asarray(features, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if unit_scale:
        x_in = np.clip(StandardScaler().fit_transform(x_clean), -10.0, 10.0).astype(np.float32)
        x_in = np.nan_to_num(x_in, nan=0.0)
    else:
        x_in = x_clean.astype(np.float32)
    adata = ad.AnnData(X=x_in)
    n_pcs = min(30, adata.shape[1] - 1, adata.shape[0] - 1)
    if n_pcs >= 5:
        sc.tl.pca(adata, n_comps=n_pcs, random_state=seed)
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X_pca", random_state=seed)
    else:
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X", random_state=seed)

    best_ari = -1.0
    best_nmi = -1.0
    best_res = resolutions[0]
    ari_08 = 0.0
    nmi_08 = 0.0

    for res in resolutions:
        key = f"leiden_{res}"
        sc.tl.leiden(adata, resolution=res, key_added=key, random_state=seed, flavor="igraph", n_iterations=2)
        cl = adata.obs[key].to_numpy()
        ari = float(adjusted_rand_score(labels, cl))
        nmi = float(normalized_mutual_info_score(labels, cl))
        if abs(res - 0.8) < 1e-6:
            ari_08, nmi_08 = ari, nmi
        if ari > best_ari:
            best_ari, best_nmi, best_res = ari, nmi, res

    return {
        "leiden_ari_res08": ari_08,
        "leiden_nmi_res08": nmi_08,
        "leiden_ari_best": best_ari,
        "leiden_nmi_best": best_nmi,
        "leiden_best_res": float(best_res),
    }


def evaluate_biological_fidelity(
    prot_train_true: np.ndarray,
    y_train: np.ndarray,
    prot_test_pred: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    run_ref_clf: bool = True,
) -> dict[str, Any]:
    """Run complete biological fidelity benchmark on a feature matrix."""
    out: dict[str, Any] = {}
    if run_ref_clf:
        out.update(evaluate_reference_classifier(prot_train_true, y_train, prot_test_pred, y_test, seed=seed))
    out.update(evaluate_intrinsic_cv_classifier(prot_test_pred, y_test, n_splits=5, seed=seed))
    out.update(evaluate_leiden_clustering(prot_test_pred, y_test, seed=seed))
    return out
