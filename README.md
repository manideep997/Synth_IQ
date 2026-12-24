<div align="center">
  <img src="assets/synth-hero.jpg" alt="SynthIQ Organometallic Molecular Lattice" width="820"/>

  # SynthIQ 2.0

  **Computational Reaction Studio & Verified ML Yield Optimizer**

  [![Organic R2](https://img.shields.io/badge/Organic_Yield_R²-0.8785-22d3ee.svg)](#ml-benchmarks)
  [![Inorganic Acc](https://img.shields.io/badge/Inorganic_Class_Acc-100%25-a78bfa.svg)](#ml-benchmarks)
  [![Reactions](https://img.shields.io/badge/Dataset-6%2C324_Reactions-10b981.svg)](#datasets)
  [![Live](https://img.shields.io/badge/Live-synth--iq--chi.vercel.app-0ea5e9.svg)](https://synth-iq-chi.vercel.app)
</div>

---

## Overview

**SynthIQ 2.0** replaces static lookup tables with **real, reproducible, 5-fold cross-validated Machine Learning models** trained on **6,324 experimental organic and inorganic reactions**, wrapped in an interactive computational chemistry studio.

- **Organic Studio (`Organic_dataset.xlsx` · 5,760 Suzuki-Miyaura reactions):** Predicts HPLC UV reaction yields (`R² = 0.8785`, `MAE = 6.63%`), ranks the **Top-10 optimal `(Ligand, Base, Solvent)` recipes** per substrate plate (`93%` Top-5 overlap), renders an interactive **12 × 6 `Ligand × Solvent` Yield Heatmap**, and compares ML predictions against measured experimental yields live.
- **Inorganic Lab (`inorganic_dataset.xlsx` · 564 ionic exchange reactions):** Decomposes formulas into exact cations & anions, predicts balanced stoichiometric products across all **2,173 ion pairs**, and classifies reaction mechanisms (`Precipitation`, `Gas Evolution`, `Neutralization`, `Double Displacement`) at **100% 5-fold stratified CV accuracy**.
- **Model Lab:** Full scientific transparency with model leaderboards, stacking weights, 240-point out-of-fold Actual vs. Predicted scatter plot, permutation feature importance, ligand mean yield rankings, confusion matrix, and an honest audit of synthetic uniform columns.
- **Dataset Explorer:** Search, filter, paginate, and export all 5,760 Suzuki reactions + ML out-of-fold predictions to CSV.
- **Model-Aware ChemBot:** Instant floating assistant grounded directly in the trained CV metrics and chemical domain descriptors.

---

## ML Benchmarks

### Organic Suzuki-Miyaura Yield Regression (5-Fold CV, `n = 5,760`)

| Model | CV R² | MAE (%) | RMSE (%) | Yield-Tier Acc |
|---|---:|---:|---:|---:|
| Ridge Baseline | 0.6346 | 13.59% | 16.97% | 63.4% |
| ExtraTrees | 0.8430 | 7.24% | 11.13% | 81.2% |
| RandomForest | 0.8539 | 7.23% | 10.73% | 81.4% |
| HistGBDT | 0.8645 | 7.19% | 10.34% | 82.5% |
| LightGBM | 0.8752 | 6.83% | 9.92% | 83.0% |
| **Stacked Ensemble** | **0.8785** | **6.63%** | **9.79%** | **83.0%** |

- Optimal convex ensemble weights: `LightGBM 76.2%` · `ExtraTrees 22.8%` · `RandomForest 1.1%`
- Plate recommendation quality: **81.0%** average actual yield of Top-1 ML pick vs. **90.1%** theoretical plate best (**93%** Top-5 overlap).

### Inorganic Reaction-Class Classifier (5-Fold Stratified CV, `n = 564`)

| Classifier | CV Accuracy | Macro-F1 |
|---|---:|---:|
| LogisticRegression | 100.00% | 1.0000 |
| ExtraTrees | 100.00% | 1.0000 |
| RandomForest | 100.00% | 1.0000 |
| LightGBM | 100.00% | 1.0000 |

> **Scientific Honesty Audit:** While reaction mechanism classification reaches 100% CV accuracy via ion-decomposition features, continuous yield/temperature/pressure columns inside `inorganic_dataset.xlsx` follow a synthetic uniform distribution (`R² = -0.0921`). SynthIQ explicitly labels those fields as exploratory dataset records instead of fabricating fake regression accuracy.

---

## Reproducing the Training Pipeline

```bash
python -u ml/train_models.py
```

This script generates:
- `ml/artifacts/organic_yield_ensemble.joblib`
- `ml/artifacts/inorganic_classifier.joblib`
- `ml/artifacts/training_report.json`
- `js/model-data.js` (compact browser bundle, ~391 KB)
