# Freight Rate Prediction — Spotter ML Assessment

Predicts US truckload `posted_rate` (USD) for 12,000 out-of-time validation loads (`2025-11-01` to `2025-12-31`) and the fixed December 2025 `Lexington -> Fort Wayne` chart using labeled Jan–Oct 2025 history (`48,000` loads).

## Project Structure

```text
├── data/
│   ├── train_test.csv                    # 48,000 labeled loads (Jan–Oct 2025)
│   ├── validation.csv                    # 12,000 test loads (Nov–Dec 2025)
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv         # 31 fixed-lane rows (Dec 1–31, 2025)
├── docs/
│   ├── freight-rate-ml-assessment.pdf
│   └── project_overview.md
├── reports/
│   ├── figures/
│   ├── eda_summary_report.docx
│   └── validation_and_modeling_report.docx
├── src/
│   ├── eda.py                            # Data quality & temporal audit
│   ├── features.py                       # Cleaning, geo, calendar & Dec bridge
│   ├── train.py                          # Out-of-time CV, ablations & predictions
│   ├── build_eda_report.py               # Generates EDA charts + DOCX
│   └── build_final_report.py             # Generates final submission DOCX
├── tests/
│   └── test_pipeline.py                  # Feature hygiene & output schema checks
├── score.py                              # Provided validator & December plotter
├── requirements.txt
├── validation_predictions.csv            # Final 12,000 predictions
└── december_predictions.csv              # Final 31 December chart predictions
```

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Run out-of-time CV, ablations, and generate final predictions
python src/train.py

# 2. Validate outputs and build scorer_results/candidate_december.png
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv

# 3. Run automated pipeline & schema checks
python tests/test_pipeline.py
```

## Approach Summary

* **Data Cleaning (`src/features.py`):**
  * Dropped `quote_signal` after proving monthly correlation sign-flips (`+0.49` to `-0.47` -> noise in Aug/Nov/Dec); dropping it cut August holdout Clean MAE from `$112.76` to `$37.98`.
  * Fixed ETL sign-flipped `weight` (`abs(weight)` + `weight_was_negative` + `weight_missing` + train median imputation).
  * Imputed missing `market_index` using same-date medians (`within-day std ≈ 0.025`).
  * Replaced raw city/lane IDs with continuous geospatial features (`haversine_miles`, capped `circuity`, bearing `sin/cos`, coordinates) to handle 8 unseen cities and 736 unseen lanes in `validation.csv`.
* **Validation Strategy (`src/train.py`):**
  * **Primary 2-Month Holdout:** Train Jan–Aug -> validate Sep–Oct (`9,523` rows), matching the 2-month Nov–Dec forecast horizon.
  * **Expanding Monthly Folds:** `Aug`, `Sep`, `Oct` separately—which caught that letting Stage-2 trees split on linear `days` caused October Clean MAE to spike (`$77.45` -> `$33.22` after removing `days` from Stage 2).
  * **8-City Spatial Holdout:** Verified cold-start generalization on unseen cities (`$40.79` Clean MAE).
* **Winning Model (Option C Hybrid):**
  * **Stage 1:** `Ridge(alpha=50.0)` predicting `rpm = posted_rate / distance` weighted by `distance` (aligning L1/MAE scale with USD error) on clean `[1.2, 3.6]` training rows—capturing the linear 2025 trend (`days`), `market_index`, `1/distance`, and `dow_sin/cos`.
  * **Stage 2:** `HistGradientBoostingRegressor(loss="absolute_error")` on residuals (without `days`) capturing non-linear geo, weight, and equipment interactions.

| Model (Jan–Aug -> Sep–Oct Holdout) | Raw MAE | Clean MAE | Median AE | Clean `rpm` $R^2$ |
|---|---:|---:|---:|---:|
| Option A — `Ridge` baseline | `$114.93` | `$59.11` | `$40.09` | `0.9200` |
| Option B — Standalone `HistGB` L1 | `$116.90` | `$61.17` | `$41.09` | `0.9202` |
| **Option C — `Ridge` Stage 1 + `HistGB` L1 Resid** | **`$108.55`** | **`$52.69`** | **`$35.10`** | **`0.9381`** |
