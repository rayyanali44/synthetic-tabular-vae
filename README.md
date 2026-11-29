# Synthetic Tabular Medical Data with a (Conditional) Variational Autoencoder

**Course:** AI4009 Generative AI, Fall 2026
**Author:** Rayyan Ali (23K-0631), individual project
**Repository:** https://github.com/rayyanali44/synthetic-tabular-vae

We build a VAE and a label-conditioned VAE (CVAE) in PyTorch that generate synthetic 30-feature records resembling the Breast Cancer Wisconsin (Diagnostic) dataset, and evaluate them for fidelity, utility and privacy against Gaussian Copula, CTGAN and SDV TVAE baselines. The approach follows the TVAE component of Xu et al. (2019), "Modeling Tabular Data using Conditional GAN" (NeurIPS 32).

> **Educational use only.** The generated records are synthetic experimental artefacts, not real patients, and must not be used for diagnosis or clinical decisions.

## Headline results

Scored against the held-out 114-row real test set, 5 seeds per model, 1x synthetic data (455 rows). Lower fidelity score is better; higher quality and accuracy are better.

| Model | Fidelity score | SDMetrics quality | TSTR acc. LogReg | TSTR acc. RF | DCR ratio |
|---|---|---|---|---|---|
| CVAE (ours) | 0.196 | 0.923 | 0.940 | 0.940 | 1.21 |
| VAE (ours) | 0.205 | 0.920 | 0.972* | 0.930* | 1.22 |
| Gaussian Copula | 0.221 | 0.908 | 0.860 | 0.856 | 2.37 |
| SDV TVAE | 0.224 | 0.902 | 0.949 | 0.932 | 1.29 |
| CTGAN | 0.536 | 0.774 | 0.932 | 0.935 | 2.85 |
| Real data (reference) | 0.151 (train vs test) | 0.948 | 0.9825 (TRTR) | 0.9544 (TRTR) | 1.0 |

\* The plain VAE generates no labels, so its utility numbers use pseudo-labels from a logistic regression trained on real data and are not comparable.

Main findings:
- Our VAE and CVAE are comparable to or slightly better than Gaussian Copula and SDV TVAE on fidelity. The margins are small relative to seed variation, so we do not claim a clear win.
- A decoder-noise parameter that never trained was found through an ablation, fixed, and the VAE and CVAE were retrained. All main results use the corrected code.
- Training on synthetic data alone loses a few points of accuracy compared with real data. Adding synthetic data to real data did not improve classification (real-data accuracy is already 95 to 98%).
- No generator produced exact copies of training rows. The privacy check is rough (see limitations).

Test-set differences under about 1 to 2 points of accuracy are within noise (114 rows).

## Repository layout

```
data/        dataset CSV, split indices, source and licence note
notebooks/   01_eda, 02_split_and_trtr, 03_vae, 04_cvae_tuning,
             05_baselines, 06_evaluation, 07_ablations, 08_demo
src/         utils, data, vae, preprocess, fidelity, evaluation modules
outputs/     figures/, tables/, models/, synthetic/ (generated data)
paper/       Xu et al. (2019) CTGAN/TVAE paper
docs/        proposal, final report, limitations.md
```

**Pre-fix records.** Notebooks 03, 04 and the ablation cells of 07 were run before the decoder-noise fix. The files `outputs/models/vae_baseline.pt`, `vae_best.pt`, `cvae_best.pt`, `outputs/synthetic_*.csv` and `outputs/tables/ablation_*` are kept as a record of that diagnosis and are not used for the main results. The main results come from `outputs/synthetic/`, `outputs/models/*_final.*` and the tables of notebooks 05 and 06.

## How to run

Tested with Python 3.11.9 and SDV 2.2.0. No GPU needed.

```bash
git clone https://github.com/rayyanali44/synthetic-tabular-vae.git
cd synthetic-tabular-vae
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt   # exact versions: requirements-lock.txt
```

Run the notebooks in order (01 to 08). Notebook 05 (baselines) is the slowest (about 10 to 20 minutes on CPU). Notebook 08 is the live demo and needs the models saved by notebook 07.

## Protocol

- Stratified 80/20 split (455 train / 114 test, seed 42). The test set is never used for training, tuning or model selection. It is used only for scoring.
- Preprocessing is fit on training rows only. Tuning used a validation split taken from the training rows.
- Fidelity: KS statistic, standardized Wasserstein distance, correlation difference, SDMetrics quality score, PCA and t-SNE overlays.
- Utility: TRTR, TSTR and real+synthetic augmentation (1x and 2x) with logistic regression and random forest.
- Privacy: distance to closest training record (DCR) against held-out real rows, and a near-copy check.

## Own work and external components

- **Our own implementation:** the VAE and CVAE (`src/vae.py`), preprocessing, fidelity metrics, all evaluation code and the notebooks.
- **Used as libraries:** SDV (Gaussian Copula, CTGAN, TVAE baselines), SDMetrics (quality score), PyTorch, scikit-learn, SciPy.
- **Deviation from the paper and proposal:** we compare standardization, log and quantile normalization, but did not implement CTGAN-style mode-specific normalization in our own VAE (it is used internally by the CTGAN and SDV TVAE baselines).

## Limitations

See [`docs/limitations.md`](docs/limitations.md). Key points: small single-source dataset, noisy 114-row test set, quantile normalization clips tails, tuning done before the noise fix and not repeated, untuned baselines, a pseudo-labelled plain VAE, and a rough privacy check.

## Data and licence

Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, CC BY 4.0. See `data/README.md`.

## References

1. Xu, L., Skoularidou, M., Cuesta-Infante, A., Veeramachaneni, K. (2019). Modeling Tabular Data using Conditional GAN. NeurIPS 32. https://arxiv.org/abs/1907.00503
2. Kingma, D. P., Welling, M. (2014). Auto-Encoding Variational Bayes. ICLR. https://arxiv.org/abs/1312.6114
3. Sohn, K., Lee, H., Yan, X. (2015). Learning Structured Output Representation using Deep Conditional Generative Models. NeurIPS 28.
4. Wolberg, W., Mangasarian, O., Street, N., Street, W. (1995). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
5. Patki, N., Wedge, R., Veeramachaneni, K. (2016). The Synthetic Data Vault. IEEE DSAA. https://docs.sdv.dev/sdv/