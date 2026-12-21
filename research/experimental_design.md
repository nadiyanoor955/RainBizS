# Experimental design

## Objectives and hypotheses
| # | Question | Hypothesis | Comparison |
|---|---|---|---|
| O1 | Can sales be forecast at 7/14/30-day horizons better than naive baselines? | Learned models beat seasonal naive and rolling mean | A/B/C × LR/RF vs baselines |
| O2 | Does weather improve demand forecasts? | B < A in error | A vs B (paired bootstrap) |
| O3 | Do product metadata and image embeddings add value for products *with* history? | Little: static features are collinear with product identity once lags are available | B vs BM vs C |
| O4 | Does weather information quality matter? | Accuracy degrades with noisy / climatology-only weather | observed vs noisy vs climatology |
| O5 | Can images help estimate demand for a *new* product? | Possibly, but the evidence from 20 labelled products is weak | metadata vs market vs market+image (LOPO, LOTO) |

## Data and splits
* **Forecasting**: 7,300 product-days → 68,750 (product, origin, horizon) rows. Split by target date: train ≤ 2026-05-08, validation ≤ 2026-08-26, test 2026-08-27 → 2026-12-14 (≈ 70/15/15 %).
* **Tuning**: Random Forest depth/min-leaf grid on validation only. Final test metrics are computed once with train+validation refit.
* **Cold start**: 20 labelled products, leave-one-product-out and leave-one-type-out; bootstrap CIs over products.

## Controls
* Fixed seeds (`generator.seed`, model `random_state`), identical splits for every model, same rows for all comparisons.
* Baselines evaluated on exactly the same rows.
* Ablation BM isolates the image increment from the metadata increment.
* Weather-input robustness and a latent-demand diagnostic (scoring against uncensored `units_demanded`).

## Metrics and statistics
MAE, RMSE, WAPE (see `model_methodology.md`). Differences between models: paired block bootstrap (blocks = target weeks, 300 resamples), 95 % percentile interval; "significant" = interval excludes 0. Cold-start: WAPE, MAE, Spearman rank correlation and log-R² with bootstrap CIs.

## Reproducibility
`python scripts/build_all.py` → `python scripts/run_experiments.py` regenerates all results and `research/research_results.md`. Tests (`pytest`) check the splits, leakage guards and metric implementations. Run times: dataset ≈ 1 min, forecasting experiments ≈ 45 s, cold-start ≈ 15 s on a laptop CPU.

## Threats to validity
See `limitations.md`. In particular: synthetic data (effects are built in), a tiny product catalogue, perfect-forecast assumption in the headline accuracy, and the same generator producing shop, competitor and preference data.
