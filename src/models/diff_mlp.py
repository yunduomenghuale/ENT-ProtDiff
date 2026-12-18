"""ENT-ProtDiff residual MLP backbone (checkpoint architecture: diff_mlp)."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.embeddings import ProteinEncoder, RNAEncoder, SinusoidalTimeEmbedding


class ResidualMLPBlock(nn.Module):
    """Pre-LN residual MLP block matching Transformer layer depth."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DiffMLPNet(nn.Module):
    """Paper model with three encoded inputs and Pre-LN residual blocks."""

    def __init__(
        self,
        rna_dim: int,
        prot_dim: int,
        d_model: int = 128,
        n_layers: int = 4,
        dropout: float = 0.15,
        rna_hidden_dim: int = 512,
        prot_hidden_dim: int = 256,
        mlp_dim: int = 320,
        rna_input_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.rna_dim = rna_dim
        self.prot_dim = prot_dim

        self.prot_encoder = ProteinEncoder(
            prot_dim=prot_dim,
            d_model=d_model,
            hidden_dim=prot_hidden_dim,
            n_tokens=1,
            dropout=dropout,
        )
        self.time_encoder = SinusoidalTimeEmbedding(d_model=d_model)
        self.rna_encoder = RNAEncoder(
            rna_dim=rna_dim,
            d_model=d_model,
            hidden_dim=rna_hidden_dim,
            n_tokens=1,
            dropout=dropout,
            input_dropout=rna_input_dropout,
        )

        self.in_proj = nn.Linear(d_model * 3, mlp_dim)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(mlp_dim, mlp_dim * 2, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(mlp_dim)
        self.out_head = nn.Linear(mlp_dim, prot_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, rna: torch.Tensor) -> torch.Tensor:
        e_prot = self.prot_encoder(x_t).squeeze(1)
        e_time = self.time_encoder(t)
        e_rna = self.rna_encoder(rna).squeeze(1)

        h = self.in_proj(torch.cat([e_prot, e_time, e_rna], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(self.out_norm(h))
