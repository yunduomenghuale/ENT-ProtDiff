"""Conditional Gaussian Diffusion with Cosine/Linear schedule, x0/eps prediction,
MSE + per-protein Pearson correlation loss, EMA, and 1-step / DDIM / DDPM samplers.
"""

from __future__ import annotations

import copy
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule from Nichol & Dhariwal (2021)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-5, 0.999).float()


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Standard DDPM linear beta schedule (for component ablation)."""
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def per_protein_pearson_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - mean per-protein Pearson correlation across the mini-batch."""
    pred_centered = pred - pred.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)
    cov = (pred_centered * target_centered).sum(dim=0)
    pred_std = torch.sqrt((pred_centered ** 2).sum(dim=0) + eps)
    target_std = torch.sqrt((target_centered ** 2).sum(dim=0) + eps)
    corr = cov / (pred_std * target_std)
    corr = torch.clamp(corr, -1.0, 1.0)
    return 1.0 - corr.mean()


class EMA:
    """Exponential Moving Average of model weights for cleaner diffusion sampling."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for s_p, m_p in zip(self.shadow.parameters(), model.parameters()):
            s_p.data.mul_(d).add_(m_p.data, alpha=1.0 - d)
        for s_b, m_b in zip(self.shadow.buffers(), model.buffers()):
            s_b.data.copy_(m_b.data)


class ConditionalGaussianDiffusion(nn.Module):
    """Conditional diffusion wrapper supporting x0/eps prediction and 3 inference modes."""

    def __init__(
        self,
        model: nn.Module,
        prot_dim: int,
        timesteps: int = 1000,
        schedule: Literal["cosine", "linear"] = "cosine",
        pred_type: Literal["x0", "eps", "v"] = "x0",
        lambda_corr: float = 0.25,
        cosine_s: float = 0.008,
        prior_frac: float = 0.50,
    ) -> None:
        super().__init__()
        self.model = model
        self.prot_dim = prot_dim
        self.timesteps = timesteps
        self.schedule = schedule
        self.pred_type = pred_type
        self.lambda_corr = lambda_corr
        self.prior_frac = prior_frac

        if schedule == "cosine":
            betas = cosine_beta_schedule(timesteps, s=cosine_s)
        elif schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance.clamp(min=1e-20))
        self.register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    def _extract(self, buf: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return buf.gather(0, t).unsqueeze(-1)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        return (
            self._extract(self.sqrt_alphas_cumprod, t) * x0
            + self._extract(self.sqrt_one_minus_alphas_cumprod, t) * noise
        )

    def predict_x0_and_eps(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        rna: torch.Tensor,
        model_override: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        net = model_override if model_override is not None else self.model
        raw_out = net(x_t, t, rna)
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t)
        sqrt_1m_ab = self._extract(self.sqrt_one_minus_alphas_cumprod, t)

        if self.pred_type == "x0":
            x0_hat = raw_out
            eps_hat = (x_t - sqrt_ab * x0_hat) / sqrt_1m_ab.clamp(min=1e-5)
        elif self.pred_type == "eps":
            eps_hat = raw_out
            x0_hat = (x_t - sqrt_1m_ab * eps_hat) / sqrt_ab.clamp(min=1e-5)
        elif self.pred_type == "v":
            # Salimans & Ho (2022): v = sqrt(ab)*eps - sqrt(1-ab)*x0 -> orthogonal inverse, zero division
            v_hat = raw_out
            x0_hat = sqrt_ab * x_t - sqrt_1m_ab * v_hat
            eps_hat = sqrt_1m_ab * x_t + sqrt_ab * v_hat
        else:
            raise ValueError(f"Unknown pred_type: {self.pred_type}")
        return x0_hat, eps_hat

    def training_loss(self, rna: torch.Tensor, x0: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = x0.shape[0]
        device = x0.device
        t = torch.randint(0, self.timesteps, (bsz,), device=device, dtype=torch.long)

        # Boundary-stratified timestep sampling (only for x0 parameterization)
        n_prior = int(round(bsz * self.prior_frac)) if self.pred_type == "x0" else 0
        if n_prior >= 1:
            t[:n_prior] = self.timesteps - 1

        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        if n_prior >= 2:
            x_t[: n_prior // 2] = 0.0

        if self.pred_type == "v":
            net = self.model
            v_hat = net(x_t, t, rna)
            sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t)
            sqrt_1m_ab = self._extract(self.sqrt_one_minus_alphas_cumprod, t)
            v_target = sqrt_ab * noise - sqrt_1m_ab * x0
            mse_loss = F.mse_loss(v_hat, v_target)
            x0_hat = sqrt_ab * x_t - sqrt_1m_ab * v_hat
        else:
            x0_hat, eps_hat = self.predict_x0_and_eps(x_t, t, rna)
            if self.pred_type == "x0":
                mse_loss = F.mse_loss(x0_hat, x0)
            else:
                mse_loss = F.mse_loss(eps_hat, noise)

        if self.lambda_corr > 0.0:
            if n_prior >= 32:
                corr_loss = per_protein_pearson_loss(x0_hat[:n_prior], x0[:n_prior])
            else:
                corr_loss = per_protein_pearson_loss(x0_hat, x0)
        else:
            corr_loss = torch.tensor(0.0, device=device)

        total = mse_loss + self.lambda_corr * corr_loss
        return total, {
            "loss": float(total.detach().item()),
            "mse": float(mse_loss.detach().item()),
            "corr_loss": float(corr_loss.detach().item()),
        }

    @torch.no_grad()
    def sample_single_step(
        self,
        rna: torch.Tensor,
        init: Literal["zero", "noise"] = "zero",
        n_samples: int = 1,
        model_override: nn.Module | None = None,
    ) -> torch.Tensor:
        """Single-step forward prediction at t = T - 1 directly yielding x0_hat."""
        bsz = rna.shape[0]
        device = rna.device
        t = torch.full((bsz,), self.timesteps - 1, device=device, dtype=torch.long)

        if init == "zero":
            x_T = torch.zeros((bsz, self.prot_dim), device=device, dtype=rna.dtype)
            x0_hat, _ = self.predict_x0_and_eps(x_T, t, rna, model_override=model_override)
            return x0_hat

        preds = []
        for _ in range(n_samples):
            x_T = torch.randn((bsz, self.prot_dim), device=device, dtype=rna.dtype)
            x0_hat, _ = self.predict_x0_and_eps(x_T, t, rna, model_override=model_override)
            preds.append(x0_hat)
        return torch.stack(preds, dim=0).mean(dim=0)

    @torch.no_grad()
    def sample_ddim(
        self,
        rna: torch.Tensor,
        steps: int = 20,
        eta: float = 0.0,
        n_samples: int = 1,
        clip_x0: float = 12.0,
        model_override: nn.Module | None = None,
    ) -> torch.Tensor:
        """DDIM fast sampling (default deterministic eta = 0)."""
        bsz = rna.shape[0]
        device = rna.device
        t_end = self.timesteps - 20 if (self.pred_type == "eps" and self.schedule == "cosine") else self.timesteps - 1
        times = torch.linspace(0, t_end, steps, device=device).long().flip(0)

        all_preds = []
        for _ in range(n_samples):
            x_t = torch.randn((bsz, self.prot_dim), device=device, dtype=rna.dtype)
            for idx in range(len(times)):
                t_cur = times[idx]
                t_batch = torch.full((bsz,), int(t_cur.item()), device=device, dtype=torch.long)
                x0_hat, eps_hat = self.predict_x0_and_eps(x_t, t_batch, rna, model_override=model_override)
                x0_hat = torch.clamp(x0_hat, -clip_x0, clip_x0)

                if idx == len(times) - 1:
                    x_t = x0_hat
                    break

                t_prev = times[idx + 1]
                ab_cur = self.alphas_cumprod[t_cur]
                ab_prev = self.alphas_cumprod[t_prev]

                sigma = (
                    eta
                    * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_cur).clamp(min=1e-8))
                    * torch.sqrt((1.0 - ab_cur / ab_prev.clamp(min=1e-8)).clamp(min=0.0))
                )
                dir_xt = torch.sqrt((1.0 - ab_prev - sigma ** 2).clamp(min=0.0)) * eps_hat
                noise = torch.randn_like(x_t) if eta > 0.0 else 0.0
                x_t = torch.sqrt(ab_prev) * x0_hat + dir_xt + sigma * noise
            all_preds.append(x_t)
        return torch.stack(all_preds, dim=0).mean(dim=0)

    @torch.no_grad()
    def sample_ddpm(
        self,
        rna: torch.Tensor,
        n_samples: int = 1,
        clip_x0: float = 12.0,
        model_override: nn.Module | None = None,
    ) -> torch.Tensor:
        """Full T-step DDPM reverse Markov sampling.

        Uses Ho et al. (2020) exact division-free eps-formulation when pred_type == 'eps'
        so terminal sqrt(alpha_bar_T) -> 0 never causes numerical explosion.
        """
        bsz = rna.shape[0]
        device = rna.device

        all_preds = []
        for _ in range(n_samples):
            x_t = torch.randn((bsz, self.prot_dim), device=device, dtype=rna.dtype)
            for step in reversed(range(self.timesteps)):
                t_batch = torch.full((bsz,), step, device=device, dtype=torch.long)
                if self.pred_type == "eps":
                    net = model_override if model_override is not None else self.model
                    eps_hat = net(x_t, t_batch, rna)
                    alpha_t = self._extract(self.alphas, t_batch)
                    beta_t = self._extract(self.betas, t_batch)
                    sqrt_1m_ab = self._extract(self.sqrt_one_minus_alphas_cumprod, t_batch)
                    mean = (x_t - (beta_t / sqrt_1m_ab.clamp(min=1e-5)) * eps_hat) / torch.sqrt(alpha_t)
                    if step == 0:
                        x_t = mean
                    else:
                        var = self._extract(self.posterior_variance, t_batch)
                        x_t = mean + torch.sqrt(var) * torch.randn_like(x_t)
                else:
                    x0_hat, _ = self.predict_x0_and_eps(x_t, t_batch, rna, model_override=model_override)
                    x0_hat = torch.clamp(x0_hat, -clip_x0, clip_x0)
                    if step == 0:
                        x_t = x0_hat
                    else:
                        mean = (
                            self._extract(self.posterior_mean_coef1, t_batch) * x0_hat
                            + self._extract(self.posterior_mean_coef2, t_batch) * x_t
                        )
                        var = self._extract(self.posterior_variance, t_batch)
                        x_t = mean + torch.sqrt(var) * torch.randn_like(x_t)
            all_preds.append(x_t)
        return torch.stack(all_preds, dim=0).mean(dim=0)
