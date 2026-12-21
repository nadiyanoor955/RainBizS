# RainBiz user guide

RainBiz helps an umbrella business with two questions:

* **Operation 1 - existing shop:** how is the business doing, how much will I sell, how many umbrellas should I order, and are wholesale prices good right now?
* **Operation 2 - new brand:** should I launch a new umbrella brand/product? (competitors, demand, financials, scenarios, a rule-based recommendation).

> The bundled data are **synthetic demonstration data**. Every page says so. Replace them with your own data (Dataset Studio → Import CSV) before using results for real decisions.

## Starting the app
```bash
streamlit run app.py
```
Open the address shown (normally http://localhost:8501). The left sidebar lists the 12 pages. If the sidebar footer says *No dataset loaded*, open **Dataset Studio** and press **Generate dataset**.

## Page by page

### Home Dashboard
KPI cards (revenue, units, average price, stock-out rate, rainy-day uplift, best seller), filters (dates, products, rainfall category), the sales-vs-rain chart, revenue by product, rainfall-category effect, monthly and weekday patterns, and a 7-day outlook for every product.

### Dataset Studio
* **Overview** - versions, row counts, how the dataset is organised.
* **Browse tables** - any table, text filter, CSV download.
* **Data quality** - 46 automated checks with a score.
* **Generate / regenerate** - choose seed, start date, climate; regeneration requires typing `REGENERATE` and makes a backup first. You can keep your own brands/assessments.
* **Import CSV** - validated before anything is written (download a template for the right columns).

### Existing Business
Portfolio table (units, revenue, stock-outs, unmet demand, trend), product drill-down (sales vs rain, price response, seasonality, stock), weather–demand statistics (correlation, dry vs heavy rain, lag correlations) and the catalogue.

### Demand Forecasting
Choose product, horizon (7/14/30 days), model (A numerical, B weather-aware, C multimodal; Linear Regression or Random Forest) and the weather assumption (climatology, dry/normal/wet scenario or live Open-Meteo forecast). You get the forecast with an 80 % interval, expected rain, the held-out accuracy of the chosen model versus the naive baseline, a dry/normal/wet comparison and a model overlay. Forecasts can be downloaded or saved to the database.

### Inventory & Purchasing
Set budget, service level, coverage days and weather assumption. The **purchase plan** shows an order quantity per product (respecting each supplier's minimum order quantity, storage capacity and budget), with shortage/overstock risk. **Single product** shows the calculation step by step and a projected stock chart. These are deterministic rules applied to the forecast - no AI is involved in the arithmetic.

### Supplier Price Analysis
For each product: is today's best wholesale quote *Favourable / Typical / Unfavourable* compared with all historical quotes (percentile based), the supplier scorecard (price, reliability, lead time) and the overview of all products. It never forecasts future prices.

### Competitor & Market Analysis
Competitor records with **data source, date and freshness** (Fresh / Stale / Unknown) and a synthetic/real label. Add a record manually or import a CSV (template provided), see price distribution and sales share, and compare a candidate design with its closest competitors (attributes + image similarity).

### New Brand Launch
1. **Create brand & product** - brand details, product attributes, price, per-unit costs, fixed launch cost, marketing budget, investment, your own sales estimate, and up to three images (open/folded/detail). Start from a blank form or copy a sample concept (NEW-01 … NEW-05). Everything is saved in the database.
2. **Feasibility assessment** - pick a candidate and a demand basis (model estimate or your own estimate). You get the outcome - **Launch Recommended**, **Launch with Caution** or **Not Recommended Under Current Assumptions** (or **Insufficient Evidence** when inputs are missing) - with reasons, unit economics (landed cost, contribution, margins, break-even - only when contribution is positive), base-scenario revenue/profit/ROI, conservative/base/optimistic scenarios, demand low/base/high with provenance, factor scores, market positioning, closest competitors and a price-sensitivity table. Thresholds and weights can be changed for one run (expander) or permanently in Settings. Save the assessment or download it as JSON.
3. **Saved brands & assessments** - review or delete.

### Multimodal Analysis Lab
Image gallery with metadata and descriptors, embedding status (encoder, dimension, cache) with *Re-scan images*, visual-similarity search and heat-map, **upload any umbrella picture** to compare with the catalogue (not stored), and the numerical-vs-multimodal results.

### AI Business Assistant
Ask questions in plain language ("How many umbrellas should I order next week?", "Is NEW-02 feasible?"). With an OpenAI key the assistant chooses internal tools and explains their results; without a key an offline router still answers common questions. Open **Tools used** under any answer to see the exact calls and numbers. See README for key setup.

### Research & Model Evaluation
Research questions, accuracy tables and charts by model/horizon, significance tests, weather-robustness, cold-start results, the generated reports (`research/*.md`) and a button to re-run all experiments.

### Settings & Data Management
Business and planning parameters, feasibility rules, weather location with Open-Meteo test/fetch, vision encoder, assistant parameters, database **backup/restore**, export of all tables (ZIP), deletion of your own data and an About panel with paths.

## Common tasks

**Use my own sales data.** Dataset Studio → Import CSV for `products`, `daily_sales`, `weather_daily`, `supplier_prices`, `inventory_daily` (in that order; templates provided), put product images in `dataset/images/<group>/<product_id>/`, then Multimodal Lab → Re-scan images and Research → Run experiments.

**Add a competitor.** Competitor & Market Analysis → *Add competitor product* (give source and date).

**Evaluate a new design.** New Brand Launch → create it (upload images) → Feasibility assessment.

**Replace the synthetic images.** See `docs/IMAGE_GENERATION_PROMPTS.md` (prompts for all 75 images and exact file names).

**Change what counts as feasible.** Settings → Feasibility rules.

**Back up.** Settings → Backup & export → *Back up database now*.

## Reading the results responsibly
* "Synthetic" badges mean the numbers demonstrate the method, not the market.
* Forecast accuracy figures assume the weather of the target day is known; real accuracy with climatology-only weather is lower.
* Image similarity measures appearance, not demand.
* "Launch Recommended" means the configured rules are satisfied under your assumptions - it is decision support, not a guarantee. Always check *data reliability*.
