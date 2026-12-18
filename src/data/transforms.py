"""Leakage-free single-cell RNA and ADT normalization transforms."""

from __future__ import annotations

import numpy as np


def clr_normalize(counts: np.ndarray) -> np.ndarray:
    """Seurat-compatible within-cell CLR normalization (margin = 2).

    Matches Seurat::NormalizeData(assay="ADT", normalization.method="CLR", margin=2):
        CLR(x_i) = log1p(x_i / exp(mean(log1p(x_i))))
    Computed independently per cell so there is zero train/test leakage.

    Args:
        counts: Non-negative array of shape (n_cells, n_proteins).

    Returns:
        Float32 array of shape (n_cells, n_proteins) in CLR space.
    """
    x = np.asarray(counts, dtype=np.float64)
    x = np.maximum(x, 0.0)
    log1p_x = np.log1p(x)
    geom_mean = np.exp(np.mean(log1p_x, axis=1, keepdims=True))
    clr = np.log1p(x / np.maximum(geom_mean, 1e-12))
    return clr.astype(np.float32)


class StandardScalerClip:
    """Feature-wise standardizer fit strictly on training data."""

    def __init__(self, clip_val: float | None = None, eps: float = 1e-6) -> None:
        self.clip_val = clip_val
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "StandardScalerClip":
        arr = np.asarray(x, dtype=np.float64)
        self.mean_ = arr.mean(axis=0).astype(np.float32)
        std = arr.std(axis=0)
        std = np.where(std < self.eps, 1.0, std)
        self.std_ = std.astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None, "Scaler not fitted."
        out = (np.asarray(x, dtype=np.float32) - self.mean_) / self.std_
        if self.clip_val is not None:
            out = np.clip(out, -self.clip_val, self.clip_val)
        return out.astype(np.float32)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None, "Scaler not fitted."
        return (np.asarray(x, dtype=np.float32) * self.std_ + self.mean_).astype(np.float32)

    def state_dict(self) -> dict[str, np.ndarray | float | None]:
        return {
            "mean": self.mean_,
            "std": self.std_,
            "clip_val": self.clip_val,
            "eps": self.eps,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "StandardScalerClip":
        obj = cls(clip_val=state.get("clip_val"), eps=float(state.get("eps", 1e-6)))
        obj.mean_ = np.asarray(state["mean"], dtype=np.float32)
        obj.std_ = np.asarray(state["std"], dtype=np.float32)
        return obj
