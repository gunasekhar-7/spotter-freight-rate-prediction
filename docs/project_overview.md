# Freight Rate Prediction — Project Overview

## 1. Why We Are Doing This
This is the **Spotter Machine Learning Engineer** technical assessment.
* **Selection bar:** ~4% of candidates advance to the final interview stage (with a \$100 bonus).
* **Time budget:** Maximum **8 work hours**.
* **Evaluation focus:** Data-quality forensics, leakage-free validation design, temporal generalization (via the December 2025 fixed-lane chart), clean reproducible code, and clear executive communication.

---

## 2. Problem Statement
Predict `posted_rate` (USD) for US freight loads given route, equipment, load weight, date, and market index.

### Data Snapshot
| File | Rows | Date Range | Purpose & Schema Notes |
|---|---:|---|---|
| `data/train_test.csv` | 48,000 | `2025-01-01` to `2025-10-31` | Labeled dev set (`posted_rate` target + 12 features + `load_id`). |
| `data/validation.csv` | 12,000 | `2025-11-01` to `2025-12-31` | Future out-of-time test set (`load_id` + 12 features, no target; 8 unseen cities, 736 unseen lanes). |
| `data/december_chart_inputs.csv` | 31 | `2025-12-01` to `2025-12-31` | Fixed lane (`Lexington` -> `Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb). **Only 6 input features** (`pickup, delivery, distance, equipment, weight, date`) — omits lat/lon, `market_index`, and `quote_signal`. |
| `data/validation_predictions_template.csv` | 12,000 | — | Output template (`load_id,predicted_rate`). |

---

## 3. Candidate Solutions & Empirical Selection

| Approach | How It Works | Outcome on Sep–Oct Holdout |
|---|---|---|
| **Option A: `Ridge` Baseline** | Linear `Ridge(alpha=50.0)` on `rpm = posted_rate / distance` with `1/distance`, geospatial coords, `market_index`, linear `days`, and `dow_sin/cos`. | Raw MAE `$114.93` \| Clean MAE `$59.11` \| Med AE `$40.09` |
| **Option B: Standalone GBDT (`HistGB` L1)** | Tabular `HistGradientBoostingRegressor(loss="absolute_error")` directly on `rpm`. | Raw MAE `$116.90` \| Clean MAE `$61.17` \| Med AE `$41.09` |
| **Option C: Hybrid Temporal + Residual GBDT (Selected)** | **Stage 1:** `Ridge(alpha=50.0)` on clean `[1.2, 3.6]` `rpm` rows (linear `days` trend, `market_index`, `1/distance`, `dow_sin/cos`). **Stage 2:** `HistGB` L1 on residuals *excluding `days`* so trees cannot clamp to late-month spikes. | **Raw MAE `$105.76` \| Clean MAE `$49.86` \| Med AE `$32.84` \| Clean `rpm` $R^2$ `0.9443`** |

---

## 4. Final Engineering & Modeling Decisions

1. **Validation Split — Out-of-Time + Spatial Cold-Start (No Random K-Fold):**
   * **Primary 2-month holdout:** Train Jan–Aug -> evaluate Sep–Oct (`9,523` rows), mirroring the 2-month Nov–Dec forecast horizon.
   * **Expanding monthly folds:** `Aug` (`$36.22` Clean MAE), `Sep` (`$61.57`), and `Oct` (`$33.24`) — which caught that keeping `days` in Stage 2 caused October Clean MAE to spike to `$77.45`.
   * **8-city spatial holdout (`n=12,562`):** Verified cold-start geospatial generalization (`$40.71` Clean MAE vs. `$48.94` Option A).
   * **10-month blind spot:** History ends Oct 31, so local CV cannot directly observe Thanksgiving/Christmas surges.
2. **Feature & Data-Cleaning Pipeline (`src/features.py`):**
   * **Drop `quote_signal`:** Confirmed **regime shift / non-stationarity + measurement noise** (`+0.49` -> `-0.47` -> uncorrelated noise in Aug & Nov–Dec). August 3-arm ablation: dropped (`$37.98` Clean MAE) vs. raw (`$112.76`) vs. regime-aligned (`$242.71`).
   * **Fix `weight`:** Add `weight_was_negative` and `weight_missing` flags, apply `abs(weight)` (`0.61%` train / `1.21%` val sign-flips), and impute nulls with train-only median (`31,496` lb).
   * **Impute `market_index`:** Fill nulls (`0.78%` train / `2.08%` val) with same-date median `market_index` (fallback to train median). *(Live API serving should swap same-day medians for a causal trailing rolling median.)*
   * **Geospatial over raw city IDs:** Continuous `haversine_miles`, capped `circuity` `[1.0, 2.5]` (handling the 70-mile short-haul floor), cyclical bearing `sin/cos`, coordinates, `dlat/dlon`, midpoints, and rotated `lat ± lon`.
   * **Calendar & trend:** Linear `days` (tracking the `corr = +0.52` 2025 upward drift; empirically beat `doy_sin/cos`, which bent Sep–Oct downward due to June's summer peak) + `dow_sin/cos`.
   * **Target & loss:** Predict unweighted `rpm` (empirically beat `sample_weight=distance` `$49.86` vs. `$52.69` Clean MAE by avoiding `30x` over-allocation to long-haul splits, and beat `rpm / market_index` `$65.60`).
3. **December 6-Feature Bridge (`december_chart_inputs.csv`):**
   * Exact `Lexington` (`36.99152, -84.99876`) and `Fort Wayne` (`41.31561, -85.36206`) coordinates looked up from `train_test.csv`.
   * Compared Path A (calendar-forecasted `market_index` from Jan–Oct) vs. Path B (batch daily median `market_index` from `validation.csv`) side-by-side (`reports/figures/05_december_path_a_vs_b.png`); Path B drives the submitted chart, with the transductive batch covariate assumption disclosed transparently.

---

## 5. Deliverables & Definition of Done
1. **GitHub Repository:** Clean `src/`, `tests/`, `requirements.txt`, and `readme.md`.
2. **`validation_predictions.csv`:** 12,000 rows (`TE-000001`..`TE-012000`), positive finite `predicted_rate`.
3. **`scorer_results/candidate_december.png`:** Validated cleanly by `score.py`.
4. **Submission Report:** [validation_and_modeling_report.docx](../reports/validation_and_modeling_report.docx) (plus supporting [eda_summary_report.docx](../reports/eda_summary_report.docx)).
5. **2–3 Minute Loom Video (camera on):** EDA catches, split/ablation proof, hybrid architecture, December chart, and code walkthrough.
