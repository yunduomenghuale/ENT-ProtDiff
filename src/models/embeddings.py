"""Step 1: Unified 128-d multi-token encoders (Gene-Patch RNA + Global RNA + Protein + Time)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal diffusion timestep embedding followed by a 2-layer MLP."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.d_model // 2
        device = t.device
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=device, dtype=torch.float32) / max(half_dim - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.d_model % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class GenePatchRNAEncoder(nn.Module):
    """Bottleneck-free Gene-Patch + Global RNA Tokenizer.

    Splits the 2,000 HVGs into K_patch non-overlapping gene groups (each projected
    independently to d_model) and prepends K_global pan-transcriptome context tokens.
    """

    def __init__(
        self,
        rna_dim: int,
        d_model: int = 128,
        hidden_dim: int = 512,
        n_patches: int = 16,
        n_global: int = 2,
        dropout: float = 0.15,
        input_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.rna_dim = rna_dim
        self.d_model = d_model
        self.n_patches = n_patches
        self.n_global = n_global
        self.n_tokens = n_global + n_patches
        self.in_drop = nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()

        # Pad rna_dim cleanly if not divisible by n_patches
        self.patch_size = math.ceil(rna_dim / max(n_patches, 1)) if n_patches > 0 else 0
        self.padded_dim = self.patch_size * n_patches

        if n_patches > 0:
            self.patch_weight = nn.Parameter(torch.empty(n_patches, self.patch_size, d_model))
            self.patch_bias = nn.Parameter(torch.zeros(n_patches, d_model))
            nn.init.xavier_uniform_(self.patch_weight)
            self.patch_norm = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))

        self.global_net = nn.Sequential(
            nn.Linear(rna_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_global * d_model),
        )
        self.global_norm = nn.LayerNorm(d_model)

    def forward(self, rna: torch.Tensor) -> torch.Tensor:
        x = self.in_drop(rna)
        bsz = x.shape[0]
        g_toks = self.global_norm(self.global_net(x).view(bsz, self.n_global, self.d_model))

        if self.n_patches <= 0:
            return g_toks

        if self.padded_dim > self.rna_dim:
            pad = torch.zeros((bsz, self.padded_dim - self.rna_dim), device=x.device, dtype=x.dtype)
            x_pad = torch.cat([x, pad], dim=1)
        else:
            x_pad = x
        patches = x_pad.view(bsz, self.n_patches, self.patch_size)
        p_toks = torch.einsum("bkp,kpd->bkd", patches, self.patch_weight) + self.patch_bias.unsqueeze(0)
        p_toks = self.patch_norm(p_toks)
        return torch.cat([g_toks, p_toks], dim=1)  # (B, n_global + n_patches, D)


class RNAEncoder(nn.Module):
    """Standard single/multi-token MLP RNA encoder (used by DiffMLP and 1-token ablation)."""

    def __init__(
        self,
        rna_dim: int,
        d_model: int = 128,
        hidden_dim: int = 512,
        n_tokens: int = 1,
        dropout: float = 0.15,
        input_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.in_drop = nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()
        self.stem = nn.Sequential(
            nn.Linear(rna_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.to_tokens = nn.Linear(hidden_dim, n_tokens * d_model)
        self.token_norm = nn.LayerNorm(d_model)

    def forward(self, rna: torch.Tensor) -> torch.Tensor:
        h = self.stem(self.in_drop(rna))
        toks = self.to_tokens(h).view(rna.shape[0], self.n_tokens, self.d_model)
        return self.token_norm(toks)


class ProteinEncoder(nn.Module):
    """Maps noisy surface protein vector x_t (P-d) into K_prot unified d_model tokens."""

    def __init__(
        self,
        prot_dim: int,
        d_model: int = 128,
        hidden_dim: int = 256,
        n_tokens: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.stem = nn.Sequential(
            nn.Linear(prot_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.to_tokens = nn.Linear(hidden_dim, n_tokens * d_model)
        self.token_norm = nn.LayerNorm(d_model)

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_t)
        toks = self.to_tokens(h).view(x_t.shape[0], self.n_tokens, self.d_model)
        return self.token_norm(toks)
