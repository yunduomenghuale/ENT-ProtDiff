#!/usr/bin/env python3
"""Fair benchmark of diffusion-based single-cell RNA->protein competitors:
1. MCD (ICLR 2026, Zhang, Zhou & Tansey — adapted faithfully from tansey-lab/MCD
   for H=W=1 non-spatial CITE-seq: exact EDMPrecond + EDMLoss + GlobalChannelAttention
   (SE) + hierarchical feature injection + Karras 2nd-order Heun ODE sampler).
2. scDM-reimpl (JMB 2024 paradigm, Yu, Zheng & Yang, PMID 38754773 — faithful
   reimplementation since official code is unreleased: RNA encoder + standard linear
   DDPM eps-prediction in min-max [-1, 1] scaled protein space with standard [-1, 1]
   reverse clipping + DDIM-50 sampling).

Evaluates both on:
  - Human Tonsil Atlas main split (4,289 x 188) + within-cell-type metrics
  - Cross-donor BCLL-8-T (5,332 x 188)
  - CBMC GSE100866 (801 x 13)
  - True zero-shot HNSCC AbSeq GSE140042 (5 patients, 16,072 cells)
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import StandardScalerClip, clr_normalize
from src.eval.bio_fidelity import evaluate_biological_fidelity, evaluate_reference_classifier
from src.eval.metrics import compute_numerical_metrics, safe_pearson, safe_spearman

CANONICAL_19 = [
    "CD3", "CD4", "CD8", "CD19", "CD20", "CD38", "CD27", "CD45RA", "CD45RO",
    "HLA-DR", "CD14", "CD11c", "CD56-(NCAM)", "CD16", "IgD", "IgM",
    "CD279-(PD-1)", "CD278-(ICOS)", "CD185-(CXCR5)",
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. MCD (ICLR 2026) — Adapted faithfully from tansey-lab/MCD for H=W=1 CITE-seq
#    Exact EDMPrecond + EDMLoss + Squeeze-and-Excitation GlobalChannelAttention
#    + Hierarchical Feature Injection + Karras 2nd-order Heun ODE sampler
# ==============================================================================

class GlobalChannelAttention1D(nn.Module):
    """Exact Squeeze-and-Excitation channel attention block from tansey-lab/MCD (H=W=1)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 16)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MCDInjBlock(nn.Module):
    """Residual block with AdaGN-style noise conditioning, hierarchical feature injection,
    and GlobalChannelAttention (SE) matching tansey-lab/MCD."""

    def __init__(self, dim: int, emb_dim: int, cond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm0 = nn.LayerNorm(dim)
        self.fc0 = nn.Linear(dim, dim)
        self.emb_proj = nn.Linear(emb_dim, dim * 2)
        self.cond_inj = nn.Linear(cond_dim, dim)
        nn.init.zeros_(self.cond_inj.weight)
        nn.init.zeros_(self.cond_inj.bias)
        self.norm1 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(dim, dim)
        self.se = GlobalChannelAttention1D(dim, reduction=4)

    def forward(self, x: torch.Tensor, emb: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        h = self.fc0(F.silu(self.norm0(x)))
        scale, shift = self.emb_proj(F.silu(emb)).chunk(2, dim=-1)
        h = self.norm1(h) * (1.0 + scale) + shift
        h = h + self.cond_inj(h_cond)
        h = self.fc1(self.drop(F.silu(h)))
        h = self.se(h)
        return x + h


class MCDTabularEDM(nn.Module):
    """MCD (ICLR 2026) EDMPrecond model for H=W=1 single-cell RNA -> protein translation."""

    def __init__(
        self,
        rna_dim: int,
        prot_dim: int,
        hidden_dim: int = 320,
        cond_dim: int = 256,
        num_blocks: int = 4,
        dropout: float = 0.1,
        sigma_data: float = 1.0,
        P_mean: float = -1.2,
        P_std: float = 1.2,
    ) -> None:
        super().__init__()
        self.prot_dim = prot_dim
        self.sigma_data = sigma_data
        self.P_mean = P_mean
        self.P_std = P_std

        self.rna_drop = nn.Dropout(0.15)
        self.cond_l1 = nn.Sequential(nn.Linear(rna_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(dropout))
        self.cond_l2 = nn.Sequential(nn.Linear(512, cond_dim), nn.LayerNorm(cond_dim), nn.SiLU())
        self.cond_levels = nn.ModuleList([
            nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.LayerNorm(cond_dim), nn.SiLU())
            for _ in range(num_blocks)
        ])

        self.noise_emb = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.in_proj = nn.Linear(prot_dim + cond_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            MCDInjBlock(hidden_dim, hidden_dim, cond_dim, dropout=dropout)
            for _ in range(num_blocks)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, prot_dim)

    def _sinusoidal(self, c_noise: torch.Tensor, dim: int = 128) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=c_noise.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = c_noise[:, None] * freqs[None, :] * 100.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward_denoiser(self, x: torch.Tensor, sigma: torch.Tensor, rna: torch.Tensor) -> torch.Tensor:
        """Exact EDMPrecond formulation from tansey-lab/MCD/network.py."""
        sigma = sigma.reshape(-1, 1).to(torch.float32)
        sd = self.sigma_data
        c_skip = (sd ** 2) / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / torch.sqrt(sigma ** 2 + sd ** 2)
        c_in = 1.0 / torch.sqrt(sd ** 2 + sigma ** 2)
        c_noise = torch.log(sigma.clamp(min=1e-6)).flatten() / 4.0

        h_c = self.cond_l2(self.cond_l1(self.rna_drop(rna)))
        emb = self.noise_emb(self._sinusoidal(c_noise, 128))
        h = self.in_proj(torch.cat([c_in * x, h_c], dim=-1))
        for blk, c_lvl in zip(self.blocks, self.cond_levels):
            h_c = h_c + c_lvl(h_c)
            h = blk(h, emb, h_c)
        F_x = self.out_proj(F.silu(self.out_norm(h)))
        return c_skip * x + c_out * F_x

    def edm_loss(self, x0: torch.Tensor, rna: torch.Tensor) -> torch.Tensor:
        """Exact EDMLoss from tansey-lab/MCD/loss.py."""
        rnd_normal = torch.randn(x0.shape[0], 1, device=x0.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        noise = torch.randn_like(x0) * sigma
        D_yn = self.forward_denoiser(x0 + noise, sigma, rna)
        return (weight * ((D_yn - x0) ** 2)).mean()

    @torch.no_grad()
    def sample_heun(
        self,
        rna: torch.Tensor,
        num_steps: int = 18,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,
        n_samples: int = 1,
    ) -> torch.Tensor:
        """Karras et al. (2022) 2nd-order Heun ODE sampler used in EDM/MCD."""
        device = rna.device
        B = rna.shape[0]
        step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
        t_steps = (
            sigma_max ** (1.0 / rho)
            + step_indices / max(num_steps - 1, 1) * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
        ) ** rho
        t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

        outs = []
        for _ in range(n_samples):
            x_next = torch.randn(B, self.prot_dim, device=device) * t_steps[0]
            for i in range(num_steps):
                t_cur = t_steps[i]
                t_next = t_steps[i + 1]
                x_cur = x_next
                denoised = self.forward_denoiser(x_cur, t_cur.expand(B), rna)
                d_cur = (x_cur - denoised) / t_cur
                x_next = x_cur + (t_next - t_cur) * d_cur
                if i < num_steps - 1 and t_next > 0:
                    denoised_2 = self.forward_denoiser(x_next, t_next.expand(B), rna)
                    d_prime = (x_next - denoised_2) / t_next
                    x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)
            outs.append(x_next)
        return torch.stack(outs, dim=0).mean(dim=0)


# ==============================================================================
# 2. scDM-reimpl (JMB 2024 paradigm, Yu, Zheng & Yang, PMID 38754773)
#    Standard conditional DDPM with RNA encoding, linear schedule, eps-prediction
#    in min-max [-1, 1] scaled protein space with standard [-1, 1] reverse clipping
# ==============================================================================

class ScDMReimpl(nn.Module):
    """Faithful reimplementation of the scDM (JMB 2024) conditional DDPM paradigm."""

    def __init__(
        self,
        rna_dim: int,
        prot_dim: int,
        hidden_dim: int = 384,
        cond_dim: int = 128,
        num_steps: int = 1000,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.prot_dim = prot_dim
        self.T = num_steps

        betas = torch.linspace(1e-4, 0.02, num_steps, dtype=torch.float64)
        alphas = 1.0 - betas
        ab = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("ab", ab.float())
        self.register_buffer("sqrt_ab", torch.sqrt(ab).float())
        self.register_buffer("sqrt_1m_ab", torch.sqrt(1.0 - ab).float())

        self.rna_enc = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(rna_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(128, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
        )
        self.in_proj = nn.Linear(prot_dim + cond_dim + 128, hidden_dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(4)
        ])
        self.out_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, prot_dim))

    def _time_emb(self, t: torch.Tensor, dim: int = 128) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
        args = t.float()[:, None] * freqs[None, :]
        return self.time_mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=-1))

    def forward_eps(self, x_t: torch.Tensor, t: torch.Tensor, rna: torch.Tensor) -> torch.Tensor:
        e_r = self.rna_enc(rna)
        e_t = self._time_emb(t)
        h = self.in_proj(torch.cat([x_t, e_r, e_t], dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_head(h)

    def ddpm_loss(self, x0_scaled: torch.Tensor, rna: torch.Tensor) -> torch.Tensor:
        B = x0_scaled.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0_scaled.device)
        eps = torch.randn_like(x0_scaled)
        x_t = self.sqrt_ab[t, None] * x0_scaled + self.sqrt_1m_ab[t, None] * eps
        eps_hat = self.forward_eps(x_t, t, rna)
        return F.mse_loss(eps_hat, eps)

    @torch.no_grad()
    def sample_ddim(self, rna: torch.Tensor, steps: int = 50, n_samples: int = 1) -> torch.Tensor:
        device = rna.device
        B = rna.shape[0]
        ts = np.linspace(self.T - 1, 0, steps, dtype=int)
        outs = []
        for _ in range(n_samples):
            x = torch.randn(B, self.prot_dim, device=device)
            for idx, t_val in enumerate(ts):
                t_b = torch.full((B,), int(t_val), device=device, dtype=torch.long)
                eps_hat = self.forward_eps(x, t_b, rna)
                ab_t = self.ab[t_val]
                x0_hat = (x - torch.sqrt(1.0 - ab_t) * eps_hat) / torch.sqrt(ab_t).clamp(min=1e-4)
                x0_hat = torch.clamp(x0_hat, -1.0, 1.0)
                if idx == len(ts) - 1:
                    x = x0_hat
                else:
                    ab_prev = self.ab[int(ts[idx + 1])]
                    x = torch.sqrt(ab_prev) * x0_hat + torch.sqrt(1.0 - ab_prev) * eps_hat
            outs.append(x)
        return torch.stack(outs, dim=0).mean(dim=0)


# ==============================================================================
# Training & Evaluation Helpers
# ==============================================================================

def train_mcd(
    x_tr: np.ndarray,
    y_tr_z: np.ndarray,
    x_va: np.ndarray,
    y_va_clr: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    epochs: int = 120,
    patience: int = 20,
    ema_decay: float = 0.999,
) -> MCDTabularEDM:
    set_seed(42)
    model = MCDTabularEDM(rna_dim=x_tr.shape[1], prot_dim=y_tr_z.shape[1], sigma_data=1.0).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    dl = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_z)), batch_size=batch_size, shuffle=True)

    best_r = -1e9
    best_state = None
    no_imp = 0
    x_va_t = torch.from_numpy(x_va).to(device)

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = model.edm_loss(yb, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
        sched.step()

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            ema.eval()
            preds = []
            with torch.no_grad():
                for s in range(0, len(x_va_t), 1024):
                    preds.append(ema.sample_heun(x_va_t[s : s + 1024], num_steps=18, n_samples=1).cpu().numpy())
            y_hat = np.concatenate(preds, axis=0) * y_std + y_mean
            r_val = float(np.mean([safe_pearson(y_va_clr[:, j], y_hat[:, j]) for j in range(y_va_clr.shape[1])]))
            if r_val > best_r:
                best_r = r_val
                best_state = copy.deepcopy(ema.state_dict())
                no_imp = 0
            else:
                no_imp += 5
                if no_imp >= patience:
                    break
    ema.load_state_dict(best_state)
    return ema


def train_scdm(
    x_tr: np.ndarray,
    y_tr_clr: np.ndarray,
    x_va: np.ndarray,
    y_va_clr: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    epochs: int = 120,
    patience: int = 20,
    ema_decay: float = 0.999,
) -> tuple[ScDMReimpl, np.ndarray, np.ndarray]:
    set_seed(42)
    q_lo = np.percentile(y_tr_clr, 0.1, axis=0).astype(np.float32)
    q_hi = np.percentile(y_tr_clr, 99.9, axis=0).astype(np.float32)
    span = np.maximum(q_hi - q_lo, 1e-4)
    y_tr_s = np.clip(2.0 * (y_tr_clr - q_lo) / span - 1.0, -1.0, 1.0).astype(np.float32)

    model = ScDMReimpl(rna_dim=x_tr.shape[1], prot_dim=y_tr_clr.shape[1]).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    dl = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_s)), batch_size=batch_size, shuffle=True)

    best_r = -1e9
    best_state = None
    no_imp = 0
    x_va_t = torch.from_numpy(x_va).to(device)

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = model.ddpm_loss(yb, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
        sched.step()

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            ema.eval()
            preds = []
            with torch.no_grad():
                for s in range(0, len(x_va_t), 1024):
                    preds.append(ema.sample_ddim(x_va_t[s : s + 1024], steps=50, n_samples=1).cpu().numpy())
            y_s = np.concatenate(preds, axis=0)
            y_hat = (y_s + 1.0) * 0.5 * span + q_lo
            r_val = float(np.mean([safe_pearson(y_va_clr[:, j], y_hat[:, j]) for j in range(y_va_clr.shape[1])]))
            if r_val > best_r:
                best_r = r_val
                best_state = copy.deepcopy(ema.state_dict())
                no_imp = 0
            else:
                no_imp += 5
                if no_imp >= patience:
                    break
    ema.load_state_dict(best_state)
    return ema, q_lo, span


def predict_batched(fn, x: np.ndarray, device: torch.device, bs: int = 1024) -> tuple[np.ndarray, float]:
    x_t = torch.from_numpy(x).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = []
    with torch.no_grad():
        for s in range(0, len(x_t), bs):
            outs.append(fn(x_t[s : s + bs]).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return np.concatenate(outs, axis=0), dt / len(x) * 10000.0


def eval_dataset(
    name: str,
    proc_dir: Path,
    out_pred_dir: Path | None,
    device: torch.device,
    batch_size: int = 512,
    ema_decay: float = 0.999,
    save_ckpts: bool = False,
) -> tuple[list[dict], MCDTabularEDM, ScDMReimpl, dict]:
    print(f"\n==================== {name} ====================")
    arrays = np.load(proc_dir / "arrays.npz", allow_pickle=True)
    meta = json.loads((proc_dir / "metadata.json").read_text(encoding="utf-8"))
    split_df = pd.read_csv(proc_dir / "split_cells.csv")

    x_tr = arrays["rna_train"].astype(np.float32)
    x_va = arrays["rna_val"].astype(np.float32)
    x_te = arrays["rna_test"].astype(np.float32)
    y_tr_z = arrays["prot_train_scaled"].astype(np.float32)
    y_tr = arrays["prot_train_clr"].astype(np.float32)
    y_va = arrays["prot_val_clr"].astype(np.float32)
    y_te = arrays["prot_test_clr"].astype(np.float32)
    y_mean = arrays["prot_mean"].astype(np.float32)
    y_std = arrays["prot_std"].astype(np.float32)
    prot_names = list(meta["protein_names"])

    tr_df = split_df.iloc[arrays["train_idx"]]
    te_df = split_df.iloc[arrays["test_idx"]]
    ct_tr = tr_df["fine_label"].astype(str).to_numpy()
    ct_te = te_df["fine_label"].astype(str).to_numpy()

    can_set = set(CANONICAL_19)

    mcd = train_mcd(x_tr, y_tr_z, x_va, y_va, y_mean, y_std, device, batch_size=batch_size, ema_decay=ema_decay)
    scdm, q_lo, span = train_scdm(x_tr, y_tr, x_va, y_va, device, batch_size=batch_size, ema_decay=ema_decay)

    mcd_params = sum(p.numel() for p in mcd.parameters())
    scdm_params = sum(p.numel() for p in scdm.parameters())
    print(f"Params -> MCD: {mcd_params:,} | scDM-reimpl: {scdm_params:,}")

    rows = []
    variants = [
        ("MCD (ICLR 2026, Heun-18 K=1)", lambda xb: mcd.sample_heun(xb, 18, n_samples=1), "z", "MCD_k1"),
        ("MCD (ICLR 2026, Heun-18 K=5)", lambda xb: mcd.sample_heun(xb, 18, n_samples=5), "z", "MCD"),
        ("scDM-reimpl (JMB 2024, DDIM-50 K=1)", lambda xb: scdm.sample_ddim(xb, 50, n_samples=1), "mm", "scDM_reimpl_k1"),
        ("scDM-reimpl (JMB 2024, DDIM-50 K=5)", lambda xb: scdm.sample_ddim(xb, 50, n_samples=5), "mm", "scDM_reimpl"),
    ]
    for label, fn, mode, fname in variants:
        raw_hat, sec_10k = predict_batched(fn, x_te, device)
        y_hat = raw_hat * y_std + y_mean if mode == "z" else (raw_hat + 1.0) * 0.5 * span + q_lo
        if out_pred_dir is not None:
            out_pred_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_pred_dir / f"{fname}.npy", y_hat.astype(np.float32))
        summ, pp = compute_numerical_metrics(y_te, y_hat, prot_names)
        can_df = pp[pp["protein"].isin(can_set)]
        can_r = float(can_df["pearson"].mean()) if len(can_df) > 0 else np.nan
        bio = evaluate_biological_fidelity(y_tr, ct_tr, y_hat, ct_te, seed=42, run_ref_clf=True)

        # Optional 14-class CD4 fine accuracy
        cd4_acc = np.nan
        if "cd4_fine_label" in tr_df.columns:
            tr_cd4 = tr_df["cd4_fine_label"].astype(str).to_numpy()
            te_cd4 = te_df["cd4_fine_label"].astype(str).to_numpy()
            m_tr = (tr_cd4 != "nan") & (tr_cd4 != "") & (tr_cd4 != "None")
            m_te = (te_cd4 != "nan") & (te_cd4 != "") & (te_cd4 != "None")
            if m_tr.sum() > 50 and m_te.sum() > 20:
                cd4_res = evaluate_reference_classifier(y_tr[m_tr], tr_cd4[m_tr], y_hat[m_te], te_cd4[m_te], seed=42)
                cd4_acc = cd4_res["ref_cls_acc"]

        # Within-cell-type evaluation (subtypes >= 30 cells)
        counts = pd.Series(ct_te).value_counts()
        valid_cts = [c for c, cnt in counts.items() if cnt >= 30]
        within_all = []
        within_can = []
        can_idx = [j for j, p in enumerate(prot_names) if p in can_set]
        for ct in valid_cts:
            m = ct_te == ct
            within_all.append(float(np.mean([safe_pearson(y_te[m, j], y_hat[m, j]) for j in range(y_te.shape[1])])))
            if can_idx:
                within_can.append(float(np.mean([safe_pearson(y_te[m, j], y_hat[m, j]) for j in can_idx])))

        row = {
            "dataset": name,
            "model": label,
            "params": mcd_params if "MCD" in label else scdm_params,
            "pearson_all": summ["pearson_mean"],
            "spearman_all": summ["spearman_mean"],
            "pearson_can19": can_r,
            "cell_pearson": summ["cell_pearson_mean"],
            "rmse": summ["rmse"],
            "within_ct_all_r": float(np.mean(within_all)) if within_all else np.nan,
            "within_ct_can19_r": float(np.mean(within_can)) if within_can else np.nan,
            "ref_acc": bio["ref_cls_acc"],
            "ref_wf1": bio["ref_cls_weighted_f1"],
            "ref_macro_f1": bio["ref_cls_macro_f1"],
            "leiden_ari": bio["leiden_ari_best"],
            "cd4_fine_acc": cd4_acc,
            "sec_per_10k": sec_10k,
        }
        rows.append(row)
        print(
            f"  {label:38s} | r={row['pearson_all']:.4f} | rho={row['spearman_all']:.4f} | "
            f"can19={row['pearson_can19']:.4f} | cell_r={row['cell_pearson']:.4f} | RMSE={row['rmse']:.4f} | "
            f"within={row['within_ct_all_r']:.4f}/{row['within_ct_can19_r']:.4f} | "
            f"Acc={row['ref_acc']:.4f} | MF1={row['ref_macro_f1']:.4f} | ARI={row['leiden_ari']:.4f} | "
            f"t={sec_10k:.2f}s/10k"
        )

    extra = {"y_mean": y_mean, "y_std": y_std, "q_lo": q_lo, "span": span}
    if save_ckpts:
        ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": mcd.state_dict(), "y_mean": y_mean, "y_std": y_std}, ckpt_dir / "mcd_tonsil.pt")
        torch.save({"state_dict": scdm.state_dict(), "q_lo": q_lo, "span": span}, ckpt_dir / "scdm_tonsil.pt")
    return rows, mcd, scdm, extra


def eval_gse140042_zeroshot(mcd: MCDTabularEDM, scdm: ScDMReimpl, extra: dict, device: torch.device) -> pd.DataFrame:
    """Zero-shot evaluation of Tonsil-trained MCD and scDM-reimpl on 5 HNSCC AbSeq patients (GSE140042)."""
    print("\n==================== GSE140042 True Zero-Shot HNSCC AbSeq ====================")
    spec = importlib.util.spec_from_file_location("s14", PROJECT_ROOT / "scripts" / "14_hnscc_gse140042_zeroshot.py")
    s14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s14)

    tonsil_dir = PROJECT_ROOT / "data" / "processed" / "tonsil_split_seed42"
    rna_scaler, tonsil_hvgs, tonsil_prots, _, _, _ = s14.reconstruct_tonsil_scalers(tonsil_dir)
    t_p2i = {p: i for i, p in enumerate(tonsil_prots)}

    gse_dir = PROJECT_ROOT / "data" / "raw_aux" / "gse140042"
    sample_dirs = sorted([p for p in gse_dir.iterdir() if p.is_dir() and (p / "abseq.csv.gz").exists()])
    pat_rows = []
    for sd in sample_dirs:
        sname = sd.name
        adata = s14.load_10x_h5(sd / "rna.h5")
        ab_df = pd.read_csv(sd / "abseq.csv.gz", index_col=0).fillna(0.0)
        common_bc = adata.obs_names.intersection(ab_df.index)
        if len(common_bc) == 0:
            adata.obs_names = pd.Index([b.split("-")[0] for b in adata.obs_names])
            ab_df.index = pd.Index([str(b).split("-")[0] for b in ab_df.index])
            common_bc = adata.obs_names.intersection(ab_df.index)
        adata = adata[common_bc].copy()
        ab_df = ab_df.loc[common_bc].copy()

        adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
        keep = (adata.obs["n_genes_by_counts"] >= 200) & (adata.obs["pct_counts_mt"] <= 20.0)
        adata = adata[keep].copy()
        ab_df = ab_df.loc[adata.obs_names].copy()

        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        x_full = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
        g2i = {g: i for i, g in enumerate(adata.var_names)}
        x_hvg = np.zeros((adata.shape[0], len(tonsil_hvgs)), dtype=np.float32)
        for j, g in enumerate(tonsil_hvgs):
            if g in g2i:
                x_hvg[:, j] = x_full[:, g2i[g]]
        x_scaled = rna_scaler.transform(x_hvg)
        ab_clr = clr_normalize(np.maximum(ab_df.to_numpy(dtype=np.float32), 0.0))

        shared = []
        seen_t = set()
        for col_idx, col_name in enumerate(ab_df.columns):
            ab_short = str(col_name).split("|")[0]
            t_name = s14.ABSEQ_TO_TONSIL.get(ab_short)
            if t_name and t_name in t_p2i and t_name not in seen_t:
                seen_t.add(t_name)
                shared.append((col_idx, t_p2i[t_name], ab_short))

        mcd_raw, _ = predict_batched(lambda xb: mcd.sample_heun(xb, 18, n_samples=5), x_scaled, device)
        mcd_clr = mcd_raw * extra["y_std"] + extra["y_mean"]
        scdm_raw, _ = predict_batched(lambda xb: scdm.sample_ddim(xb, 50, n_samples=5), x_scaled, device)
        scdm_clr = (scdm_raw + 1.0) * 0.5 * extra["span"] + extra["q_lo"]

        mcd_rs = [safe_pearson(ab_clr[:, ci], mcd_clr[:, ti]) for ci, ti, _ in shared]
        mcd_rhos = [safe_spearman(ab_clr[:, ci], mcd_clr[:, ti]) for ci, ti, _ in shared]
        scdm_rs = [safe_pearson(ab_clr[:, ci], scdm_clr[:, ti]) for ci, ti, _ in shared]
        scdm_rhos = [safe_spearman(ab_clr[:, ci], scdm_clr[:, ti]) for ci, ti, _ in shared]

        row = {
            "patient": sname,
            "n_cells": adata.shape[0],
            "n_shared": len(shared),
            "MCD_r": float(np.mean(mcd_rs)),
            "MCD_rho": float(np.mean(mcd_rhos)),
            "scDM_reimpl_r": float(np.mean(scdm_rs)),
            "scDM_reimpl_rho": float(np.mean(scdm_rhos)),
        }
        pat_rows.append(row)
        print(
            f"  [{sname:15s}] n={adata.shape[0]:4d} | shared={len(shared):2d} | "
            f"MCD r={row['MCD_r']:.4f} (rho={row['MCD_rho']:.4f}) | "
            f"scDM-reimpl r={row['scDM_reimpl_r']:.4f} (rho={row['scDM_reimpl_rho']:.4f})"
        )
    df = pd.DataFrame(pat_rows)
    print(
        f"  5-Patient Mean +/- SD -> MCD: {df['MCD_r'].mean():.4f} +/- {df['MCD_r'].std(ddof=1):.4f} "
        f"(rho={df['MCD_rho'].mean():.4f}) | "
        f"scDM-reimpl: {df['scDM_reimpl_r'].mean():.4f} +/- {df['scDM_reimpl_r'].std(ddof=1):.4f} "
        f"(rho={df['scDM_reimpl_rho'].mean():.4f})"
    )
    return df


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running diffusion competitors benchmark on {device}")
    all_rows = []

    rows_tonsil, mcd_tonsil, scdm_tonsil, extra_tonsil = eval_dataset(
        "Tonsil_Main",
        PROJECT_ROOT / "data" / "processed" / "tonsil_split_seed42",
        PROJECT_ROOT / "outputs" / "predictions",
        device,
        batch_size=512,
        ema_decay=0.999,
        save_ckpts=True,
    )
    all_rows.extend(rows_tonsil)

    rows_donor, _, _, _ = eval_dataset(
        "Tonsil_Donor_BCLL8T",
        PROJECT_ROOT / "data" / "processed" / "tonsil_donor_heldout",
        PROJECT_ROOT / "outputs_donor" / "predictions",
        device,
        batch_size=512,
        ema_decay=0.999,
    )
    all_rows.extend(rows_donor)

    rows_cbmc, _, _, _ = eval_dataset(
        "CBMC_GSE100866",
        PROJECT_ROOT / "data" / "processed" / "cbmc_split_seed42",
        PROJECT_ROOT / "outputs_cbmc" / "predictions",
        device,
        batch_size=128,
        ema_decay=0.995,
    )
    all_rows.extend(rows_cbmc)

    out_csv = PROJECT_ROOT / "outputs" / "metrics" / "table_diffusion_competitors.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\nSaved diffusion competitors summary to {out_csv}")

    df_hnscc = eval_gse140042_zeroshot(mcd_tonsil, scdm_tonsil, extra_tonsil, device)
    hnscc_csv = PROJECT_ROOT / "outputs_hnscc_abseq" / "metrics" / "gse140042_diffusion_competitors.csv"
    hnscc_csv.parent.mkdir(parents=True, exist_ok=True)
    df_hnscc.to_csv(hnscc_csv, index=False)
    print(f"Saved GSE140042 diffusion competitors summary to {hnscc_csv}")


if __name__ == "__main__":
    main()
