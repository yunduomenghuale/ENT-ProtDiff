"""Self-contained smoke tests for ENT-ProtDiff core modules (runs on CPU)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from src.data.transforms import StandardScalerClip, clr_normalize
from src.eval.metrics import CANONICAL_ENT, compute_numerical_metrics
from src.eval.multidonor import canonical_pearson, summarize
from src.models.baselines import ConditionalVAE, MLPRegressor
from src.models.diff_mlp import DiffMLPNet
from src.models.diffusion import ConditionalGaussianDiffusion, EMA


class TestENTProtDiffCore(unittest.TestCase):
    def test_clr_and_scalers(self) -> None:
        rng = np.random.default_rng(42)
        adt = rng.poisson(lam=10.0, size=(32, 12)).astype(np.float32)
        clr = clr_normalize(adt)
        self.assertEqual(clr.shape, adt.shape)
        self.assertTrue(np.isfinite(clr).all())

        # Verify Seurat margin=2 formula directly
        g = np.exp(np.mean(np.log1p(adt.astype(np.float64)), axis=1, keepdims=True))
        expected = np.log1p(adt / g).astype(np.float32)
        np.testing.assert_allclose(clr, expected, atol=1e-6)

        rna_tr = rng.normal(size=(40, 20)).astype(np.float32)
        rna_te = rng.normal(size=(10, 20)).astype(np.float32)
        rna_scaler = StandardScalerClip(clip_val=10.0).fit(rna_tr)
        z_tr = rna_scaler.transform(rna_tr)
        z_te = rna_scaler.transform(rna_te)
        self.assertEqual(z_tr.shape, rna_tr.shape)
        self.assertEqual(z_te.shape, rna_te.shape)
        self.assertLessEqual(float(np.max(np.abs(z_te))), 10.0)

        p_scaler = StandardScalerClip(clip_val=None).fit(clr[:24])
        p_te = p_scaler.transform(clr[24:])
        rec = p_scaler.inverse_transform(p_te)
        np.testing.assert_allclose(rec, clr[24:], atol=1e-5)

    def test_diffmlp_boundary_training_and_dual_mode_inference(self) -> None:
        torch.manual_seed(42)
        bsz, rna_dim, prot_dim = 16, 64, 18
        rna = torch.randn(bsz, rna_dim)
        x0 = torch.randn(bsz, prot_dim)

        for pred_type in ("x0", "v", "eps"):
            net = DiffMLPNet(
                rna_dim=rna_dim,
                prot_dim=prot_dim,
                d_model=32,
                n_layers=2,
                rna_hidden_dim=64,
                prot_hidden_dim=32,
                mlp_dim=48,
                rna_input_dropout=0.25,
            )
            diff = ConditionalGaussianDiffusion(
                model=net,
                prot_dim=prot_dim,
                timesteps=50,
                schedule="cosine",
                pred_type=pred_type,
                lambda_corr=0.0,
                prior_frac=0.50,
            )
            loss, stats = diff.training_loss(rna, x0)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIn("mse", stats)

            ema = EMA(net, decay=0.999)
            ema.update(net)

            # Mode A: deterministic single-step inference at x_T = 0
            pred_a1 = diff.sample_single_step(rna, init="zero", model_override=ema.shadow)
            pred_a2 = diff.sample_single_step(rna, init="zero", model_override=ema.shadow)
            self.assertEqual(pred_a1.shape, (bsz, prot_dim))
            torch.testing.assert_close(pred_a1, pred_a2)

            # Mode B: 10-step deterministic DDIM
            pred_b = diff.sample_ddim(rna, steps=10, eta=0.0, n_samples=1, model_override=ema.shadow)
            self.assertEqual(pred_b.shape, (bsz, prot_dim))
            self.assertTrue(torch.isfinite(pred_b).all())

    def test_baselines_forward(self) -> None:
        torch.manual_seed(0)
        rna = torch.randn(8, 32)
        prot = torch.randn(8, 10)

        mlp = MLPRegressor(rna_dim=32, prot_dim=10, hidden_dims=(32, 16))
        self.assertEqual(mlp(rna).shape, (8, 10))

        cvae = ConditionalVAE(rna_dim=32, prot_dim=10, latent_dim=8)
        loss, stats = cvae.loss(rna, prot)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("kl", stats)
        self.assertEqual(cvae.predict(rna, n_samples=1).shape, (8, 10))

    def test_metrics_and_multidonor_summary(self) -> None:
        rng = np.random.default_rng(7)
        y_true = rng.normal(size=(100, 19)).astype(np.float32)
        y_pred = y_true + 0.2 * rng.normal(size=(100, 19)).astype(np.float32)
        summary, per_prot = compute_numerical_metrics(y_true, y_pred, protein_names=list(CANONICAL_ENT))
        self.assertGreater(summary["pearson_mean"], 0.9)
        self.assertAlmostEqual(canonical_pearson(per_prot), summary["pearson_mean"], places=6)

        rows = []
        for d in range(5):
            for model, base in (("ENT-ProtDiff", 0.25), ("cVAE", 0.22)):
                rows.append(
                    {
                        "donor": f"D{d}",
                        "model": model,
                        "n_test_cells": 1000,
                        "pearson_all188": base + 0.01 * d,
                        "spearman_all188": base - 0.05 + 0.01 * d,
                        "cell_pearson": 0.75 + 0.01 * d,
                        "rmse": 0.40 - (0.02 if model == "ENT-ProtDiff" else 0.0),
                        "ref_acc": 0.80,
                        "ref_macro_f1": 0.60,
                    }
                )
        res = summarize(pd.DataFrame(rows)).set_index("model")
        self.assertEqual(res.loc["cVAE", "ent_win_rate_pearson"], "5/5")


if __name__ == "__main__":
    unittest.main()
