"""PyTorch datasets and processed split loaders for ENT-ProtDiff."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.transforms import StandardScalerClip


class CITESeqDataset(Dataset):
    """In-memory paired RNA-ADT dataset."""

    def __init__(self, rna: np.ndarray, prot: np.ndarray) -> None:
        self.rna = torch.as_tensor(rna, dtype=torch.float32)
        self.prot = torch.as_tensor(prot, dtype=torch.float32)
        assert self.rna.shape[0] == self.prot.shape[0]

    def __len__(self) -> int:
        return self.rna.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rna[idx], self.prot[idx]


def load_processed_split(processed_dir: str | Path) -> dict[str, Any]:
    """Load preprocessed leakage-free arrays, scalers, and metadata."""
    p = Path(processed_dir)
    arrays = np.load(p / "arrays.npz")
    with open(p / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    prot_scaler = StandardScalerClip.from_state_dict(
        {
            "mean": arrays["prot_mean"],
            "std": arrays["prot_std"],
            "clip_val": None,
            "eps": 1e-6,
        }
    )

    return {
        "rna_train": arrays["rna_train"],
        "rna_val": arrays["rna_val"],
        "rna_test": arrays["rna_test"],
        "prot_train_scaled": arrays["prot_train_scaled"],
        "prot_val_scaled": arrays["prot_val_scaled"],
        "prot_test_scaled": arrays["prot_test_scaled"],
        "prot_train_clr": arrays["prot_train_clr"],
        "prot_val_clr": arrays["prot_val_clr"],
        "prot_test_clr": arrays["prot_test_clr"],
        "prot_scaler": prot_scaler,
        "meta": meta,
    }
