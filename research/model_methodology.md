# Model methodology

## 1. Demand forecasting (existing products)

**Task.** Predict daily units sold of each existing product for the next *h* = 1…30 days from information available at the forecast origin *o*.

### 1.1 Direct multi-horizon formulation
Every training row is `(product, origin o, horizon h)` with target `units_sold` on day `T = o + h`. One model per feature family/algorithm serves all horizons (h is a feature), which avoids recursive error accumulation. Origins are sampled every `origin_stride` (3) days.

### 1.2 Features (`src/models/forecasting.py`)
* **Origin features** (use data ≤ o only): lags (0, 1, 2, 3, 6, 13, 27), rolling means (7/14/28), rolling std, stock-out rate (7 d), median recent price, rain in the previous 7 days, and the seasonal-naive value (same weekday last week).
* **Target-day features**: weekday dummies, weekend flag, month and day-of-year (sin/cos), *planned* price and price ratio, promotion flag.
* **Weather features (families B, BM, C)**: rain, rain lag-1, 3-day rain sum, max/min temperature, humidity, days since last rain.
* **Product features**: one-hot metadata (type, colour, material, style, opening, handle) and numerics (canopy, folds, windproof, waterproof) - family BM and C.
* **Visual features (family C)**: image embeddings averaged per product, reduced by an unsupervised PCA (6 components).

| Family | Contents |
|---|---|
| **A** | sales history + calendar + price + promotion (no weather) |
| **B** | A + weather |
| **BM** | B + product metadata (ablation: isolates the value of images) |
| **C** | B + metadata + visual components (multimodal) |

> **Deviation from the brief (documented).** The specification lists weather variables in Model A's feature list *and* defines Model B as "A with weather". To make the A-vs-B question ("does weather help?") answerable, Model A here deliberately **excludes weather**. BM is added as an extra ablation so that the effect of images is not confounded with metadata.

### 1.3 Algorithms
`LinearRegression` (with standardisation) and `RandomForestRegressor` (grid over depth/leaf size tuned on the validation block, then refit on train+validation for the test evaluation and on all data for production). Baselines: seasonal naive (same weekday of the last observed week) and 7-day rolling mean.

### 1.4 Prediction intervals
Per horizon group (1-7, 8-14, 15-30 days) the standardised validation residuals `(y − ŷ)/sqrt(ŷ+1)` give lower/upper quantiles for the target coverage (default 80 %). For future dates a weather ensemble (below) widens the interval where weather uncertainty matters.

### 1.5 Weather inputs for the future
* **Seasonal climatology**: 40 trajectories block-resampled from historical weather at the same time of year (keeps wet/dry persistence); the forecast is the mean over trajectories.
* **Scenarios** dry / normal / wet: normal = climatology; dry/wet = the driest/wettest 30 % of historical periods of the same length within ±60 days of the season.
* **Open-Meteo live forecast** for the days it covers (≤ 16 days), climatology beyond. If the API is unreachable the app falls back to climatology and says so. Note the sample sales history ends on the dataset's last day, so a live forecast only overlaps the forecast window if the data are current.

### 1.6 Leakage controls
1. Chronological split by **target date** (train < validation < test, no shuffling); `assert_no_overlap` is used in tests.
2. Origin features are computed from `y[:origin+1]` only; a unit test perturbs all sales after the origin and asserts the features are unchanged.
3. The visual PCA is unsupervised (it never sees sales) and is fitted on the product embeddings; in the cold-start experiment PCA, scaling and models are fitted **inside each training fold**.
4. Weather for the target day is an *exogenous input*: in retrospective evaluation the observed weather stands in for a perfect forecast; `weather_robustness` re-scores with noisy and climatology-only inputs so the optimism is quantified.

### 1.7 Metrics
MAE, RMSE (units per product-day) and WAPE = Σ|e| / Σy × 100, overall and by horizon group; paired **block bootstrap** (blocks = target weeks) for the WAPE difference between models.

## 2. Cold-start estimation (new products)
**Task.** Estimate monthly demand for a design with no sales history.
* Labelled pool: 10 shop products (mean monthly units) + 10 competitor products (`estimated_monthly_sales`).
* **Holdout**: whole products (LOPO) or whole product types (LOTO) - never random rows.
* Feature sets: `metadata` → `market` (metadata + numerical market features: price position, competitor density, preference alignment …) → `image` (market + image PCA).
* Models: Ridge (RidgeCV) and Random Forest on log demand, vs global-mean and type-mean baselines. PCA, scaling and fitting are done **inside each training fold**.
* Output for the app: base estimate plus a low/high band from the 20th/80th percentiles of leave-one-product-out residuals; a market-share cap limits the estimate.
* Honest scope: 20 labelled products, synthetic - see `limitations.md`.

## 3. Image encoders (`src/vision/feature_extractor.py`)
* **HOG + colour** (default fallback, 383-D): HSV colour histograms, dominant colours, HOG on the foreground, shape/texture descriptors.
* **ResNet-18** (512-D, optional): ImageNet-pretrained global-average-pooled features; used automatically when the weights are cached or downloading is enabled in Settings.
Embeddings are L2-normalised, cached in `dataset/processed/` keyed by file SHA-256, and recomputed incrementally. Cosine similarity compares products; `relative_similarity` is centred on the catalogue mean to avoid the "all umbrellas look alike" effect. Similarity is **appearance only** and never claimed to imply demand.

## 4. Business engines (deterministic)
* **Inventory** (`inventory_engine`): periodic-review order-up-to. Target stock = forecast demand over (lead time + coverage days) + safety stock `z·sqrt(Σσ²)`; order = max(0, target − on hand − on order), raised to the MOQ, limited by storage capacity and budget; shortage/overstock risk from days of cover, lead time and the probability that lead-time demand exceeds available stock. Portfolio budgets are allocated by urgency.
* **Supplier** (`supplier_engine`): percentile rank of today's best quote in the pooled history (favourable ≤ 25th, unfavourable ≥ 75th by default) and a price/reliability/lead-time scorecard. No price forecast.
* **Feasibility** (`feasibility_engine`): landed cost, contribution, gross/contribution margin, break-even (only when contribution > 0), revenue, gross profit, net operating profit, ROI; conservative/base/optimistic scenarios with ramp-up and seasonal index; nine weighted factors with configurable thresholds; rule-based outcome and an *Insufficient Evidence* state when inputs are missing; reliability score that penalises synthetic data and unverified assumptions.

## 5. AI assistant
The LLM is only an interface: it picks one of ~17 tools, each a thin wrapper over the same service layer the UI uses, and explains the results. A system prompt forbids inventing numbers. Without an API key an offline keyword router calls the same tools.
