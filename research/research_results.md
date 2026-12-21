# RainBiz — Experimental Results

> **Generated automatically** by `scripts/run_experiments.py` (or the *Research and Model Evaluation* page) from the actual experiment run described below. Nothing in this file is hand-written or estimated. **All data are synthetic** — see `limitations.md` before drawing conclusions.

## 1. Run metadata

| item | value |
|---|---|
| Generated at (UTC) | 2026-12-14 05:41 |
| Dataset version (hash) | 67d866fe5f11 |
| Random seed | 42 |
| Image encoder | hog_color |
| Forecast target | units_sold |
| Max horizon (days) | 30 |
| Chronological split (target dates) | train ≤ 2026-05-08 | validation ≤ 2026-08-26 | test 2026-08-27 → 2026-12-14 |
| Rows (train / val / test) | 46750 / 11000 / 11000 |
| Feature counts | A: 29, B: 37, BM: 87, C: 93 |

## 2. Demand forecasting (Objective 2 and 3)

### 2.1 Test-set accuracy, all horizons (1–30 days)

| model_key | Model | MAE | RMSE | WAPE % | n |
|---|---|---|---|---|---|
| C_RF | C - Multimodal (weather + metadata + visual) / Random Forest | 2.68 | 4.23 | 42.83 | 11000 |
| BM_RF | B+meta (ablation) / Random Forest | 2.68 | 4.23 | 42.84 | 11000 |
| B_RF | B - Weather-aware / Random Forest | 2.72 | 4.25 | 43.43 | 11000 |
| C_LR | C - Multimodal (weather + metadata + visual) / Linear Regression | 3.16 | 4.81 | 50.38 | 11000 |
| BM_LR | B+meta (ablation) / Linear Regression | 3.16 | 4.81 | 50.38 | 11000 |
| B_LR | B - Weather-aware / Linear Regression | 3.23 | 4.88 | 51.49 | 11000 |
| A_RF | A - Numerical only / Random Forest | 3.36 | 5.37 | 53.64 | 11000 |
| A_LR | A - Numerical only / Linear Regression | 3.44 | 5.24 | 54.95 | 11000 |
| ROLLING_MEAN7 | Rolling 7-day mean | 3.78 | 5.62 | 60.34 | 11000 |
| SEASONAL_NAIVE | Seasonal naive (same weekday, last observed week) | 4.84 | 7.54 | 77.22 | 11000 |

MAE/RMSE are in units per product-day. WAPE = Σ|error| / Σ actual × 100. Lower is better.

### 2.2 Accuracy by forecast horizon (test, WAPE %)

| model_key | All horizons | 1-7 days | 8-14 days | 15-30 days |
|---|---|---|---|---|
| A_LR | 54.95 | 51.98 | 53.37 | 56.94 |
| A_RF | 53.64 | 52.42 | 53.04 | 54.44 |
| BM_RF | 42.84 | 42.16 | 43.19 | 42.98 |
| B_LR | 51.49 | 49.46 | 50.60 | 52.78 |
| B_RF | 43.43 | 42.57 | 43.79 | 43.65 |
| C_LR | 50.38 | 49.08 | 49.86 | 51.18 |
| C_RF | 42.83 | 42.16 | 43.17 | 42.97 |
| SEASONAL_NAIVE | 77.22 | 73.63 | 75.36 | 79.62 |

### 2.3 Paired block-bootstrap comparisons (test, WAPE improvement in percentage points; positive = challenger better)

| comparison | WAPE_improvement_pts | ci_low | ci_high | significant_95 |
|---|---|---|---|---|
| A_RF -> B_RF | 10.21 | 7.48 | 12.70 | True |
| B_RF -> C_RF | 0.60 | 0.14 | 0.97 | True |
| A_LR -> B_LR | 3.46 | 0.94 | 5.50 | True |
| B_LR -> C_LR | 1.11 | 0.44 | 1.98 | True |
| B_RF -> BM_RF | 0.59 | 0.29 | 0.92 | True |
| BM_RF -> C_RF | 0.01 | -0.23 | 0.26 | False |

### 2.4 What the numbers say

* **Weather (Objective 2).** Random Forest WAPE moves from 53.6% (A, no weather) to 43.4% (B, weather-aware): +10.21 pts, 95% CI [+7.48, +12.70] — statistically distinguishable from zero. Linear Regression: 54.9% → 51.5%: +3.46 pts, 95% CI [+0.94, +5.50] — statistically distinguishable from zero.
* **Visual features (Objective 3).** Adding product metadata to B gives 42.8% (RF) and adding image components on top gives 42.8%. B→B+meta: +0.59 pts, 95% CI [+0.29, +0.92] — statistically distinguishable from zero. Meta→C (image increment): +0.01 pts, 95% CI [-0.23, +0.26] — not distinguishable from zero. Linear: B 51.5% → C 50.4%.
* **Why static product features barely help for products that already have history.** Product metadata and image embeddings are constant per product. With only 10 products they are collinear with product identity, which the lag/rolling-mean features already encode. Their value should therefore appear in the **cold-start** experiment (Section 3), not here.
* **Weather availability matters.** Section 2.5 shows what happens when the weather input is a noisy forecast or climatology only.

### 2.5 Weather-input robustness (test WAPE %)

| model_key | climatology | noisy:0.5 | noisy:1.0 | observed |
|---|---|---|---|---|
| A_RF | 53.64 | 53.64 | 53.64 | 53.64 |
| BM_LR | 53.23 | 51.02 | 53.96 | 50.38 |
| BM_RF | 55.07 | 43.76 | 43.63 | 42.84 |
| B_LR | 54.22 | 52.14 | 55.07 | 51.49 |
| B_RF | 56.49 | 44.26 | 44.18 | 43.43 |
| C_LR | 53.23 | 51.02 | 53.96 | 50.38 |
| C_RF | 55.45 | 43.72 | 43.61 | 42.83 |

`observed` = actual weather of the target day (upper bound; a perfect forecast). `noisy:σ` = multiplicative log-normal error on rainfall and ±1.5 °C on temperature. `climatology` = monthly mean weather only (no knowledge of the actual weather).

### 2.6 Diagnostic against latent demand (synthetic data only)

| model_key | MAE | RMSE | WAPE |
|---|---|---|---|
| C_RF | 2.54 | 3.89 | 36.93 |
| BM_RF | 2.54 | 3.89 | 36.95 |
| B_RF | 2.57 | 3.91 | 37.41 |
| C_LR | 3.13 | 4.81 | 45.56 |
| BM_LR | 3.13 | 4.81 | 45.56 |
| B_LR | 3.17 | 4.79 | 46.11 |
| A_LR | 3.39 | 5.20 | 49.26 |
| A_RF | 3.41 | 5.61 | 49.63 |
| ROLLING_MEAN7 | 3.71 | 5.56 | 53.95 |
| SEASONAL_NAIVE | 4.87 | 7.53 | 70.89 |

Scored against `units_demanded` (uncensored demand) rather than `units_sold`. This is only possible because the data are simulated; real shops never observe lost sales directly.

### 2.7 Descriptive weather–demand relationship

* Spearman correlation between daily rainfall and total units sold: ρ = 0.78 (p = 1.7e-148, n = 730 days).
* Mean daily units on dry days: 37.6; on heavy-rain days (≥ 10 mm): 111.7 (+197%).
* OLS (HC3 robust SE) of log(units) on log(1+rain), previous-day rain, max temperature, weekend and trend: R² = 0.76; coefficient on log(1+rain) = 0.297 (p = 2e-198).

## 3. New-product cold-start (Objective 3 and 6)

Labelled pool: 20 products (shop + competitor). Entire products (LOPO) or entire product types (LOTO) are held out. Image PCA components: 6; encoder: hog_color.

### 3.1 Leave-one-product-out

| feature_set | model | MAE | RMSE | WAPE % | CI low | CI high | spearman | R2_log |
|---|---|---|---|---|---|---|---|---|
| market | rf | 57.63 | 68.74 | 33.27 | 26.85 | 41.25 | 0.61 | 0.28 |
| market | ridge | 60.50 | 71.02 | 34.92 | 27.30 | 43.57 | 0.61 | 0.31 |
| image | rf | 62.01 | 72.89 | 35.79 | 29.01 | 44.55 | 0.52 | 0.21 |
| image | ridge | 62.20 | 72.88 | 35.90 | 28.57 | 43.48 | 0.61 | 0.27 |
| metadata | rf | 62.21 | 82.15 | 35.91 | 24.21 | 49.00 | 0.41 | 0.05 |
| metadata | ridge | 67.67 | 81.40 | 39.06 | 29.77 | 50.36 | 0.39 | 0.04 |
| baseline | global_mean | 70.28 | 90.22 | 40.56 | 29.44 | 51.24 | — | -0.11 |
| baseline | type_mean | 74.46 | 80.51 | 42.98 | 33.28 | 57.33 | — | -0.11 |

### 3.2 Leave-one-type-out (new design family)

| feature_set | model | MAE | RMSE | WAPE % | CI low | CI high | spearman | R2_log |
|---|---|---|---|---|---|---|---|---|
| market | ridge | 53.47 | 72.35 | 30.86 | 20.82 | 41.08 | 0.61 | 0.36 |
| image | ridge | 54.36 | 73.66 | 31.38 | 21.92 | 41.23 | 0.66 | 0.34 |
| market | rf | 54.76 | 73.87 | 31.61 | 20.85 | 41.78 | 0.69 | 0.23 |
| image | rf | 57.31 | 77.25 | 33.08 | 22.54 | 43.76 | 0.56 | 0.17 |
| metadata | ridge | 66.64 | 88.35 | 38.46 | 27.89 | 51.76 | 0.20 | -0.05 |
| metadata | rf | 68.72 | 92.96 | 39.67 | 27.02 | 53.57 | 0.10 | -0.17 |
| baseline | global_mean | 72.54 | 93.92 | 41.87 | 31.01 | 53.25 | — | -0.19 |
| baseline | type_mean | 72.54 | 93.92 | 41.87 | 30.72 | 53.87 | — | -0.19 |

### 3.3 Interpretation

* Best LOPO WAPE: metadata-only 35.9%, + numerical market information 33.3%, + image embeddings 35.8% (training-mean baseline 40.6%).
* The 95% bootstrap intervals over products are wide and overlap; with 20 products no difference should be called conclusive.
* Spearman values near 0 or negative for the baselines are an artefact of leave-one-out means and are not reported as skill.

### 3.4 Candidate designs vs. the generator's hidden ground truth (synthetic data only)

| feature_set | model | WAPE % | MAE |
|---|---|---|---|
| image | rf | 37.17 | 74.05 |
| image | ridge | 23.45 | 46.71 |
| market | rf | 31.53 | 62.82 |
| market | ridge | 23.51 | 46.83 |
| metadata | rf | 33.57 | 66.87 |
| metadata | ridge | 33.92 | 67.58 |

Production cold-start models (fitted on all labelled products; chosen by LOPO WAPE per feature set):

| feature_set | algo | lopo_wape | lopo_mae | log_resid_q20 | log_resid_q80 |
|---|---|---|---|---|---|
| metadata | rf | 35.91 | 62.21 | -0.38 | 0.26 |
| market | rf | 33.27 | 57.63 | -0.35 | 0.35 |
| image | rf | 35.79 | 62.01 | -0.37 | 0.37 |

## 4. Reproducing these results

```bash
python scripts/build_all.py        # dataset, images, DB, embeddings
python scripts/run_experiments.py  # re-run every experiment and regenerate this file
```

With the same `seed`, `start_date`, generator settings and encoder the dataset is identical (compare the dataset version hash). Random Forest results can differ in the last digits across scikit-learn versions or CPU architectures.
