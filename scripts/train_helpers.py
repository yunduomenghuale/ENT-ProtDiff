"""Shared checkpoint loader for ENT-ProtDiff and DiffMLP."""

from __future__ import annotations

import torch

from src.models.diff_mlp import DiffMLPNet
from src.models.diffusion import ConditionalGaussianDiffusion
from src.models.ent_protdiff import ENTProtDiffNet


def build_backbone_from_ckpt(ckpt: dict, device: torch.device) -> tuple[torch.nn.Module, ConditionalGaussianDiffusion]:
    cfg = ckpt["config"]
    arch = ckpt["arch"]
    rna_dim = int(ckpt["rna_dim"])
    prot_dim = int(ckpt["prot_dim"])
    mcfg = cfg["model"]

    if arch == "ent_protdiff":
        backbone = ENTProtDiffNet(
            rna_dim=rna_dim,
            prot_dim=prot_dim,
            d_model=int(mcfg["d_model"]),
            n_layers=int(mcfg["n_layers"]),
            n_heads=int(mcfg["n_heads"]),
            d_ff=int(mcfg["d_ff"]),
            dropout=float(mcfg["dropout"]),
            rna_hidden_dim=int(mcfg["rna_hidden_dim"]),
            prot_hidden_dim=int(mcfg["prot_hidden_dim"]),
            n_rna_tokens=int(mcfg.get("n_rna_tokens", 16)),
            n_prot_tokens=int(mcfg.get("n_prot_tokens", 4)),
            n_global_rna=int(mcfg.get("n_global_rna", 2)),
            rna_input_dropout=float(mcfg.get("rna_input_dropout", 0.25)),
        )
    elif arch == "diff_mlp":
        backbone = DiffMLPNet(
            rna_dim=rna_dim,
            prot_dim=prot_dim,
            d_model=int(mcfg["d_model"]),
            n_layers=int(mcfg["n_layers"]),
            dropout=float(mcfg["dropout"]),
            rna_hidden_dim=int(mcfg["rna_hidden_dim"]),
            prot_hidden_dim=int(mcfg["prot_hidden_dim"]),
            mlp_dim=int(mcfg.get("mlp_dim", 320)),
            rna_input_dropout=float(mcfg.get("rna_input_dropout", 0.25)),
        )
    else:
        raise ValueError(f"Unknown arch: {arch}")

    state = ckpt.get("ema_state", ckpt["model_state"])
    backbone.load_state_dict(state)
    backbone.to(device).eval()

    dcfg = cfg["diffusion"]
    diffusion = ConditionalGaussianDiffusion(
        model=backbone,
        prot_dim=prot_dim,
        timesteps=int(dcfg["timesteps"]),
        schedule=dcfg["schedule"],
        pred_type=dcfg["pred_type"],
        lambda_corr=float(dcfg["lambda_corr"]),
        cosine_s=float(dcfg.get("cosine_s", 0.008)),
        prior_frac=float(dcfg.get("prior_frac", 0.50)),
    ).to(device)
    return backbone, diffusion
