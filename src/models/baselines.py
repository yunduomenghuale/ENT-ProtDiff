"""General deep learning baselines: MLP direct regressor and Conditional VAE (cVAE)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.diffusion import per_protein_pearson_loss


class MLPRegressor(nn.Module):
    """Direct RNA -> surface protein MLP baseline."""

    def __init__(
        self,
        rna_dim: int,
        prot_dim: int,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = rna_dim
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_d, h),
                    nn.LayerNorm(h),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_d = h
        layers.append(nn.Linear(in_d, prot_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, rna: torch.Tensor) -> torch.Tensor:
        return self.net(rna)


class ConditionalVAE(nn.Module):
    """Conditional Variational Autoencoder p(x | z, c) with RNA-conditioned prior p(z | c)."""

    def __init__(
        self,
        rna_dim: int,
        prot_dim: int,
        cond_dim: int = 128,
        latent_dim: int = 64,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cond_encoder = nn.Sequential(
            nn.Linear(rna_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU(),
        )
        # Prior p(z | c)
        self.prior_net = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, latent_dim * 2),
        )
        # Posterior q(z | x, c)
        self.post_net = nn.Sequential(
            nn.Linear(prot_dim + cond_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, latent_dim * 2),
        )
        # Decoder p(x | z, c)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, prot_dim),
        )

    def _split_gauss(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = params.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -6.0, 6.0)
        return mu, logvar

    def forward(self, rna: torch.Tensor, prot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.cond_encoder(rna)
        p_mu, p_logvar = self._split_gauss(self.prior_net(c))
        q_mu, q_logvar = self._split_gauss(self.post_net(torch.cat([prot, c], dim=-1)))
        std = torch.exp(0.5 * q_logvar)
        z = q_mu + std * torch.randn_like(std)
        recon = self.decoder(torch.cat([z, c], dim=-1))
        return recon, q_mu, q_logvar, p_mu, p_logvar

    def loss(
        self,
        rna: torch.Tensor,
        prot: torch.Tensor,
        beta: float = 0.1,
        lambda_corr: float = 0.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        recon, q_mu, q_logvar, p_mu, p_logvar = self.forward(rna, prot)
        mse = F.mse_loss(recon, prot)
        # KL(q || p) for diagonal Gaussians
        kl = 0.5 * (
            p_logvar - q_logvar + (torch.exp(q_logvar) + (q_mu - p_mu) ** 2) / torch.exp(p_logvar) - 1.0
        ).sum(dim=-1).mean()
        corr = per_protein_pearson_loss(recon, prot) if lambda_corr > 0 else torch.tensor(0.0, device=rna.device)
        total = mse + beta * kl + lambda_corr * corr
        return total, {
            "loss": float(total.detach().item()),
            "mse": float(mse.detach().item()),
            "kl": float(kl.detach().item()),
            "corr_loss": float(corr.detach().item()),
        }

    @torch.no_grad()
    def predict(self, rna: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        c = self.cond_encoder(rna)
        p_mu, p_logvar = self._split_gauss(self.prior_net(c))
        if n_samples <= 1:
            return self.decoder(torch.cat([p_mu, c], dim=-1))
        std = torch.exp(0.5 * p_logvar)
        preds = [self.decoder(torch.cat([p_mu + std * torch.randn_like(std), c], dim=-1)) for _ in range(n_samples)]
        return torch.stack(preds, dim=0).mean(dim=0)
