# ENT-ProtDiff

**Conditional Diffusion-Denoising Prediction of Single-Cell Surface Proteins in the Ear, Nose, and Throat (ENT) Immune Microenvironment**

ENT-ProtDiff is a PyTorch framework for predicting single-cell surface protein abundance (ADT/AbSeq CLR profiles) from single-cell RNA-seq expression. It pairs a Pre-LN residual MLP denoiser (`DiffMLPNet`), RNA input dropout, exponential moving average (EMA) weights, and cosine-schedule $x_0$-prediction with **boundary-stratified training and explicit zero-input alignment ($x_T = 0$)**. From a single trained checkpoint, ENT-ProtDiff supports:

- **Mode A (default):** deterministic single-step prediction at $x_T = 0, t = T - 1$ ($\approx 0.05\text{ s}$ per 10,000 cells on GPU).
- **Mode B (optional):** 10-step deterministic DDIM sampling initialized from $x_T \sim \mathcal{N}(0, I)$ when distributional variance and covariance recovery are desired.

---

## Repository Structure

```text
ENT-ProtDiff/
├── configs/
│   └── tonsil_default.yaml               # Default training & dual-mode sampling config
├── src/
│   ├── data/
│   │   ├── transforms.py                 # Seurat-exact per-cell CLR & train-fit scalers
│   │   └── dataset.py                    # Processed split loaders & PyTorch Dataset
│   ├── models/
│   │   ├── diff_mlp.py                   # ENT-ProtDiff Pre-LN residual MLP backbone
│   │   ├── diffusion.py                  # Cosine/linear schedule, x0/v/eps loss, EMA, Mode A/B
│   │   ├── embeddings.py                 # Modality & sinusoidal timestep encoders
│   │   ├── baselines.py                  # MLP and cVAE baselines
│   │   └── ent_protdiff.py               # Transformer ablation backbone
│   └── eval/
│       ├── metrics.py                    # Per-protein/per-cell Pearson, Spearman, RMSE, MAE
│       ├── bio_fidelity.py               # Reference-trained 17-class logistic regression Macro-F1
│       ├── multidonor.py                 # Paired cross-donor aggregation & win-rate evaluation
│       └── plotting.py                   # Core diagnostic plotting helpers
├── scripts/
│   ├── 02_rds_to_h5ad.R                  # Export Human Tonsil Atlas Seurat RDS to h5ad
│   ├── 03_preprocess_split.py            # Stratified 80/10/10 split & train-fit scaling
│   ├── 03b_preprocess_donor_split.py     # Leave-one-donor-out split preprocessing
│   ├── 04_train_ent_protdiff.py          # Train ENT-ProtDiff (x0 / v / eps, schedule, prior_frac)
│   ├── 05_eval_sampling.py               # Evaluate Mode A vs. Mode B (DDIM/DDPM) & runtime
│   ├── 06_run_baselines.py               # Train/evaluate MLP, cVAE, and totalVI
│   ├── 06b_run_seurat_v4.R               # Seurat v4 anchor transfer baseline (R)
│   ├── 06c_run_scipenn.py                # sciPENN baseline
│   ├── 07_evaluate_all.py                # Master numerical + biological-fidelity evaluation
│   ├── 08_paired_significance.py         # Paired statistical significance tests
│   ├── 09_preprocess_cbmc.py             # CBMC 8K (GSE100866) preprocessing
│   ├── 10_hnscc_zero_shot.py             # Zero-shot RNA-only HNSCC TIL inference (GSE139324)
│   ├── 12_within_celltype_eval.py        # Within-subtype accuracy & Oracle Cell-Type Mean
│   ├── 13_multi_donor_benchmark.py       # 5-donor x 3-seed cross-patient benchmark
│   ├── 14_hnscc_gse140042_zeroshot.py    # Zero-shot validation on paired HNSCC BD AbSeq (GSE140042)
│   ├── 15_diffusion_competitors.py       # Iterative diffusion baseline (MCD, EDM Heun-18)
│   ├── 16_distribution_controls.py       # Single-draw SD recovery, W1, and covariance audit
│   ├── 17_gse140042_shared_panel_clr.py  # Shared-panel CLR & matched-panel HNSCC retraining
│   ├── 19_multidonor_add_mcd_totalvi.py  # Add MCD & totalVI to 5-donor cross-validation
│   ├── 28a_download_geo_suppl.py         # Download GSE139324 supplementary sample files
│   └── train_helpers.py                  # Shared checkpoint loading utility
├── tests/
│   └── test_smoke.py                     # Fast CPU unit tests for core model & metrics
├── requirements.txt
└── LICENSE
```

---

## Installation

Python 3.10+ and PyTorch 2.1+ (CUDA recommended for training; CPU supported for unit tests and small-scale inference):

```bash
conda create -n ent-protdiff python=3.11 -y
conda activate ent-protdiff
pip install -r requirements.txt
```

To verify the installation without downloading external datasets, run the self-contained smoke tests:

```bash
python -m unittest discover -s tests -v
```

Optional dependencies for external baselines:
- `scvi-tools` for `totalVI` (`scripts/06_run_baselines.py`)
- `sciPENN` for `scripts/06c_run_scipenn.py`
- R ($\ge 4.2$) with `Seurat` v4 for `scripts/02_rds_to_h5ad.R` and `scripts/06b_run_seurat_v4.R`

---

## Public Datasets

All four datasets used in the study are publicly available and de-identified. Place downloaded files under `data/raw/` (excluded from version control):

| Dataset | Role | Accession / Source | Cells / Proteins |
| :--- | :--- | :--- | :--- |
| Human Tonsil Atlas CITE-seq | Primary training & 5-donor benchmark | Human Cell Atlas / Zenodo (Massoni-Badosa et al., *Immunity* 2024) | 42,883 cells, 188 proteins (15 donors) |
| CBMC 8K CITE-seq | Cross-tissue benchmark | GEO: `GSE100866` (Stoeckius et al., *Nat. Methods* 2017) | 8,005 cells, 13 proteins |
| HNSCC Paired scRNA-seq + BD AbSeq | Zero-shot external validation | GEO: `GSE140042` (Good & Plevritis, 2019/2021) | 5 mechanical specimens (16,072 cells) + `7239B_M` (204 cells) |
| HNSCC TIL scRNA-seq | Zero-shot RNA-only TIL imputation | GEO: `GSE139324` (Cillo et al., *Immunity* 2020) | 26 HNSCC TIL patients (60,819 cells) |

---

## Reproducing the Experiments

### 1. Human Tonsil Atlas Benchmark (Tables 1–2)

```bash
# Step 1: Export Seurat RDS -> h5ad and create leakage-free 80/10/10 split
Rscript scripts/02_rds_to_h5ad.R
python scripts/03_preprocess_split.py --config configs/tonsil_default.yaml

# Step 2: Train ENT-ProtDiff (default: cosine schedule, x0-pred, prior_frac=0.50)
python scripts/04_train_ent_protdiff.py --config configs/tonsil_default.yaml --arch diff_mlp

# Optional ablations (v-prediction, uniform timesteps, linear schedule, correlation loss)
python scripts/04_train_ent_protdiff.py --config configs/tonsil_default.yaml --pred-type v --run-name diff_mlp_vpred
python scripts/04_train_ent_protdiff.py --config configs/tonsil_default.yaml --prior-frac 0.0 --run-name diff_mlp_uniform
python scripts/04_train_ent_protdiff.py --config configs/tonsil_default.yaml --schedule linear --run-name diff_mlp_linear
python scripts/04_train_ent_protdiff.py --config configs/tonsil_default.yaml --lambda-corr 0.25 --run-name diff_mlp_corr

# Step 3: Evaluate Mode A (single-step), Mode B (DDIM-10), baselines, and within-subtype metrics
python scripts/05_eval_sampling.py --config configs/tonsil_default.yaml
python scripts/06_run_baselines.py --config configs/tonsil_default.yaml
Rscript scripts/06b_run_seurat_v4.R
python scripts/06c_run_scipenn.py
python scripts/15_diffusion_competitors.py
python scripts/07_evaluate_all.py --config configs/tonsil_default.yaml
python scripts/12_within_celltype_eval.py
python scripts/16_distribution_controls.py
python scripts/08_paired_significance.py
```

### 2. Cross-Donor (5 Unseen Donors × 3 Seeds) & Cross-Tissue CBMC (Table 3)

```bash
# 5-donor leave-one-out benchmark (all 5 donors >= 900 cells, seeds 42/123/2024)
python scripts/13_multi_donor_benchmark.py
python scripts/19_multidonor_add_mcd_totalvi.py

# CBMC 8K cross-tissue benchmark
python scripts/09_preprocess_cbmc.py
python scripts/04_train_ent_protdiff.py \
  --config configs/tonsil_default.yaml \
  --processed-dir data/processed/cbmc_split_seed42 \
  --out-root outputs_cbmc
```

### 3. Zero-Shot External Validation on HNSCC (Tables 4–5)

```bash
# Real paired BD AbSeq validation (GSE140042, 5 patients, 188-panel & matched-panel CLR)
python scripts/14_hnscc_gse140042_zeroshot.py
python scripts/17_gse140042_shared_panel_clr.py

# RNA-only HNSCC TIL cohort (GSE139324, 26 patients)
python scripts/28a_download_geo_suppl.py
python scripts/10_hnscc_zero_shot.py
```

---

## Summary of Main Results

| Benchmark | Metric | ENT-ProtDiff | cVAE | MLP | totalVI | Seurat v4 | MCD ($K=5$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Human Tonsil (4,289 cells, 188 proteins) | Global All-188 $r$ | **0.375** | 0.362 | 0.356 | 0.329 | 0.295 | 0.276 |
| Human Tonsil (4,289 cells, 188 proteins) | Within-Subtype Can-19 $r$ | **0.432** | 0.392 | 0.379 | 0.371 | 0.291 | 0.253 |
| Tonsil Cross-Donor (5 unseen donors × 3 seeds) | 5-Donor Mean $r$ | **0.214** | 0.202 | 0.197 | 0.187 | 0.187 | 0.166 |
| HNSCC BD AbSeq Zero-Shot (GSE140042, 5 patients) | 188-Panel 5-Pt Mean $r$ | **0.395** | 0.347 | 0.327 | — | — | 0.309 |
| HNSCC BD AbSeq Matched-Panel (GSE140042, 5 patients) | Shared-CLR 5-Pt Mean $r$ | **0.399** | 0.385 | 0.367 | — | — | — |

---

## License

This project is released under the [MIT License](LICENSE).
