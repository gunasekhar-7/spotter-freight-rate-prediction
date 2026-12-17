# Freight Rate Prediction — Project Overview

## 1. Why We Are Doing This
This is the **Spotter Machine Learning Engineer** technical assessment.
* **Selection bar:** ~4% of candidates advance to the final interview stage (with a \$100 bonus).
* **Time budget:** Maximum **8 work hours**.
* **Evaluation focus:** Not just raw accuracy—Spotter evaluates data-quality investigation, leakage-free validation design, temporal generalization (via the December 2025 fixed-lane chart), clean reproducible code, and clear communication.

---

## 2. Problem Statement
Predict `posted_rate` (USD) for US freight loads given route, equipment, load weight, date, and market/quote signals.

### Data Snapshot
| File | Rows | Date Range | Purpose & Schema Notes |
|---|---:|---|---|
| `data/train_test.csv` | 48,000 | `2025-01-01` to `2025-10-31` | Labeled dev set (`posted_rate` target + 12 features + `load_id`). |
| `data/validation.csv` | 12,000 | `2025-11-01` to `2025-12-31` | Future out-of-time test set (`load_id` + 12 features, no target). |
| `data/december_chart_inputs.csv` | 31 | `2025-12-01` to `2025-12-31` | Fixed lane (`Lexington` -> `Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb). **Only 6 input features** (`pickup, delivery, distance, equipment, weight, date`) — no lat/lon, `market_index`, or `quote_signal`. |
| `data/validation_predictions_template.csv` | 12,000 | — | Output template (`load_id,predicted_rate`). |

### Key Technical Challenges
1. **Out-of-time forecasting:** Training ends Oct 31, 2025; predictions cover Nov–Dec 2025. Random K-fold splitting would leak future dates and overestimate performance.
2. **December smooth-curve behavior:** `score.py` plots predictions where *only `date` varies* across Dec 1–31. Standard tree models cannot extrapolate linear trends or smooth holiday/day-of-week curves on unseen dates without careful temporal features or decomposition.
3. **Feature mismatch on December chart:** `validation.csv` includes lat/lon, `market_index`, and `quote_signal`, whereas `december_chart_inputs.csv` omits them.
4. **Data quality & potential leakage:** The assessment explicitly asks for data-quality findings in the Loom walkthrough—we must audit nulls, duplicates, distance/coordinate mismatches, outliers, and how `quote_signal` / `market_index` relate to `posted_rate`.

---

## 3. Candidate Solutions (Trade-offs)

| Approach | How It Works | Pros | Cons / Risks |
|---|---|---|---|
| **Option A: Regularized Linear / GAM / Ridge Baseline** | Linear/spline model on distance, equipment interactions, lane encodings, and smooth calendar/Fourier/day-of-week terms. | Fast, interpretable, extrapolates smoothly across Dec 2025, strong sanity check. | Underfits complex non-linear interactions (e.g., lane x weight x equipment). |
| **Option B: Gradient Boosted Trees (LightGBM / CatBoost / XGBoost)** | Tabular GBDT with cyclical calendar features (day-of-week, month, holiday flags), lane stats, and geospatial/rate-per-mile features. | Top accuracy on tabular interactions and outliers. | Risk of flat/steppy December curve or poor trend extrapolation without explicit temporal handling. |
| **Option C: Hybrid Temporal + Residual GBDT (Recommended Direction)** | Decompose smooth temporal/seasonal component (e.g., Ridge/GAM or time-series baseline on core features) + GBDT on non-linear residuals; handle the 6-feature December inputs cleanly (via dual model or December `market_index`/coordinate lookup from `train_test`/`validation`). | Combines strong tabular accuracy with realistic, smooth December time dynamics. | Slightly more moving parts; must verify no leakage when bridging the 6-feature vs 12-feature gap. |

*(Final choice will be locked after EDA on `train_test.csv` and `validation.csv`.)*

---

## 4. Engineering & Modeling Decisions (Post-EDA)

Based on [eda_report.md](file:///c:/Projects/Freelancing/spotter_test/reports/eda_report.md), we lock in the following architecture and pipeline rules:

1. **Validation Split — Out-of-Time Walk-Forward (No Random K-Fold):**
   * Primary holdout: **Sep–Oct 2025** (2 months, `2025-09-01` to `2025-10-31`, ~9,523 rows) trained on **Jan–Aug 2025** — directly matching the 2-month `Nov–Dec 2025` forecast horizon.
   * Secondary check: Rolling monthly folds (`Aug`, `Sep`, `Oct`) to ensure stability across different `market_index` levels.
2. **Feature & Data-Cleaning Pipeline:**
   * **Drop `quote_signal`:** Confirmed leakage/corruption trap (`+0.48` -> `-0.47` -> pure noise in Aug & Nov–Dec).
   * **Fix `weight`:** Take `abs(weight)` for negative values (`~0.6%` train, `~1.2%` val sign-flips), add `weight_missing` flag, and impute nulls with train median.
   * **Impute `market_index`:** Fill nulls (`0.8%` train, `2.1%` val) with same-date median `market_index` (fallback to train median).
   * **Geospatial over raw city IDs:** Because `validation.csv` has **8 unseen cities** and **736 unseen lanes**, encode pickup/delivery `(lat, lon)`, `haversine_miles`, `distance`, and regional/bearing features rather than memorizing city names.
   * **Target formulation & outlier handling:** Model `rpm = posted_rate / distance` (then `rate = pred_rpm * distance`) using robust loss / outlier-filtered training (`~1.4%` corrupted `posted_rate` rows), evaluated against both raw and clean holdout metrics.
3. **Model Selection — Hybrid / Dual-Compatible Design:**
   * **Main model (`validation.csv`):** Compare Ridge/Spline baseline vs. LightGBM/CatBoost on `rpm` using `distance`, `weight`, `equipment`, geospatial coords, `market_index`, and smooth calendar features (day-of-week sin/cos, month/day-of-year sin/cos).
   * **December Fixed-Lane Chart (`december_chart_inputs.csv`):** Populate `Lexington` / `Fort Wayne` coordinates from `train_test.csv`, supply daily `market_index` from the smooth December daily market curve (same-day `validation.csv` daily median vs. pure calendar-predicted `market_index` verified side-by-side), and use smooth cyclical calendar encodings so the Dec 1–31 curve reflects realistic weekly and year-end seasonality without step artifacts.

---

## 5. Deliverables & Definition of Done
1. **GitHub Repository:** Clean `src/` pipeline, `requirements.txt`, and clear run instructions in `README.md`.
2. **`validation_predictions.csv`:** Exact columns `load_id,predicted_rate` for all 12,000 `TE-000001`..`TE-012000` loads, positive finite rates.
3. **`scorer_results/candidate_december.png`:** Generated cleanly by `score.py` with zero validation errors.
4. **PDF or DOCX Report (in `reports/`):** Explains data-split & validation methodology + includes `candidate_december.png`.
5. **2–3 Minute Loom Video (camera on):** Covers EDA insights, data-quality fixes, model reasoning, validation split, and key code walkthrough.
