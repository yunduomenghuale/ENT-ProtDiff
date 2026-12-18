"""Legacy Transformer ablation, kept for ent_protdiff checkpoint compatibility."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.embeddings import GenePatchRNAEncoder, ProteinEncoder, SinusoidalTimeEmbedding


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNTransformerBlock(nn.Module):
    """Pre-LN Transformer block with AdaLN-Zero timestep modulation."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(t_emb).chunk(6, dim=-1)

        h1 = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * self.drop1(attn_out)

        h2 = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.ffn(h2)
        return x


class ENTProtDiffNet(nn.Module):
    """ENT-ProtDiff: Gene-Patch Multi-Token AdaLN Diffusion Transformer with Dual-Modality Readout.

    Token sequence (unified 128-d):
        [protein_tokens (K_p), time_token (1), rna_global_tokens (K_g), rna_gene_patch_tokens (K_r)]
    """

    def __init__(
        self,
        rna_dim: int,
        prot_dim: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 512,
        dropout: float = 0.15,
        rna_hidden_dim: int = 512,
        prot_hidden_dim: int = 256,
        n_rna_tokens: int = 16,
        n_prot_tokens: int = 4,
        n_global_rna: int = 2,
        rna_input_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.rna_dim = rna_dim
        self.prot_dim = prot_dim
        self.d_model = d_model
        self.n_prot_tokens = n_prot_tokens
        self.n_global_rna = n_global_rna
        self.n_rna_patches = n_rna_tokens

        self.prot_encoder = ProteinEncoder(
            prot_dim=prot_dim,
            d_model=d_model,
            hidden_dim=prot_hidden_dim,
            n_tokens=n_prot_tokens,
            dropout=dropout,
        )
        self.time_encoder = SinusoidalTimeEmbedding(d_model=d_model)
        self.rna_encoder = GenePatchRNAEncoder(
            rna_dim=rna_dim,
            d_model=d_model,
            hidden_dim=rna_hidden_dim,
            n_patches=n_rna_tokens,
            n_global=n_global_rna,
            dropout=dropout,
            input_dropout=rna_input_dropout,
        )

        seq_len = n_prot_tokens + 1 + self.rna_encoder.n_tokens
        self.modality_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [AdaLNTransformerBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        n_patch_summary = 2 if n_rna_tokens > 0 else 0
        readout_dim = (n_prot_tokens + n_global_rna + n_patch_summary) * d_model
        self.out_head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Linear(readout_dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, prot_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, rna: torch.Tensor) -> torch.Tensor:
        bsz = x_t.shape[0]
        e_prot = self.prot_encoder(x_t)            # (B, K_p, D)
        e_time = self.time_encoder(t)              # (B, D)
        e_rna = self.rna_encoder(rna)              # (B, K_g + K_r, D)

        seq = torch.cat([e_prot, e_time.unsqueeze(1), e_rna], dim=1) + self.modality_emb
        for blk in self.blocks:
            seq = blk(seq, e_time)
        h = self.final_norm(seq)

        h_prot = h[:, : self.n_prot_tokens, :].reshape(bsz, -1)
        rna_start = self.n_prot_tokens + 1
        h_rna_global = h[:, rna_start : rna_start + self.n_global_rna, :].reshape(bsz, -1)

        parts = [h_prot, h_rna_global]
        if self.n_rna_patches > 0:
            h_patches = h[:, rna_start + self.n_global_rna :, :]
            parts.append(h_patches.mean(dim=1))
            parts.append(h_patches.max(dim=1).values)

        return self.out_head(torch.cat(parts, dim=-1))
