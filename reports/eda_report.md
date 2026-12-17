# Exploratory Data Analysis (EDA) Summary Report — Freight Rate Prediction

**Project:** Spotter Machine Learning Engineer Assessment  
**Objective:** Audit data quality, diagnose missingness and distribution shifts, uncover pricing drivers, and establish leakage-free preprocessing and modeling rules prior to training.  
**Reproduce raw audit:** `.venv\Scripts\python.exe src/eda.py`

---

## 1. Dataset Overview & Initial Audit

The dataset contains US truckload shipment records across three files used for development, out-of-time scoring, and temporal sanity checking:

| File | Rows | Date Range | Columns / Schema Notes |
|---|---:|---|---|
| `data/train_test.csv` | 48,000 | `2025-01-01` – `2025-10-31` | `load_id`, 12 input features, and labeled target `posted_rate` (`$57.22` – `$25,533.00`). |
| `data/validation.csv` | 12,000 | `2025-11-01` – `2025-12-31` | `load_id` + same 12 input features (no target). Higher daily volume (med 197 vs. 157 loads/day). |
| `data/december_chart_inputs.csv` | 31 | `2025-12-01` – `2025-12-31` | Fixed lane (`Lexington` → `Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb). **Only 6 inputs** (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`); omits lat/lon, `market_index`, and `quote_signal`. |

**Structural Health Checks:**
* **Zero duplicate IDs or rows:** `0` duplicate `load_id` values and `0` duplicate feature rows across both `train_test.csv` and `validation.csv`.
* **Calendar continuity:** `0` missing calendar days in Jan–Oct (`train_test`) or Nov–Dec (`validation`).
* **Categorical hygiene:** `0` leading/trailing whitespace issues; `equipment` shares are consistent across train (`Dry Van` 56.7%, `Reefer` 25.1%, `Flatbed` 18.2%) and validation (`Dry Van` 56.5%, `Reefer` 25.4%, `Flatbed` 18.1%).
* **Target framing:** Modeling rate-per-mile (`rpm = posted_rate / distance`) instead of raw dollars stabilizes variance across short vs. long hauls and naturally enforces positive rates (`posted_rate > 0`).

---

## 2. Missing Data Analysis & Imputation Strategy

Only two columns contain missing values (`weight` and `market_index`), and **missingness rates more than double in the Nov–Dec validation period** (covariate shift):

| Feature | Train Nulls (`n=48,000`) | Validation Nulls (`n=12,000`) | Imputation Strategy & Rationale |
|---|---:|---:|---|
| `weight` | 300 (`0.62%`) | 165 (`1.38%`) | Add `weight_missing` flag, fix sign flips via `abs(weight)`, then **impute with train-only median (`31,496` lb)** to resist skewness. |
| `market_index` | 374 (`0.78%`) | 249 (`2.08%`) | Because `market_index` is tightly clustered within each day (`within-day std ≈ 0.025`), **impute using same-date median `market_index`** (fallback to train median). *(Note: live real-time serving must swap same-day median for a causal trailing median.)* |

### Before vs. After Cleaning Verification

| Dataset & Feature | Non-Null (Before → After) | Median (Before → After) | Mean (Before → After) | Std Dev (Before → After) |
|---|---:|---:|---:|---:|
| Train `weight` (lb) | 47,700 → 48,000 | 31,436.5 → 31,496.0 | 31,028.8 → 31,417.7 | 9,391.4 → 7,971.5 |
| Val `weight` (lb) | 11,835 → 12,000 | 31,193.0 → 31,477.5 | 30,506.6 → 31,285.9 | 10,572.6 → 7,932.9 |
| Train `market_index` | 47,626 → 48,000 | 1.05580 → 1.05580 | 1.08339 → 1.08336 | 0.16809 → 0.16803 |
| Val `market_index` | 11,751 → 12,000 | 0.92290 → 0.92250 | 0.92691 → 0.92689 | 0.07411 → 0.07402 |

*Fixing `weight` sign flips + median imputation restores full completeness and cuts `weight` standard deviation by ~15% in train and ~25% in validation without distorting the median.*

---

## 3. Unexpected Anomalies & Data Quality Issues Discovered

1. **`quote_signal` Regime Switching & Collapse to Noise (Critical Trap):**
   * **Months 1, 2, 3, 6, 9:** Strongly tracks `rpm` (`corr = +0.45 to +0.49`, median `|rpm - quote_signal| = $0.015/mi`, `corr(distance) ≈ -0.70`).
   * **Months 4, 5, 7, 10:** Flips sign (`corr(quote_signal, rpm) = -0.43 to -0.47`), satisfying `quote_signal + rpm ≈ 4.15` (`corr(distance) ≈ +0.72`).
   * **Month 8 (Aug) & Validation (Nov–Dec):** Collapses into uncorrelated noise (`mean ≈ 2.05`, `std ≈ 0.22`, `corr(distance) = +0.005 to +0.017`, `corr(quote_signal, rpm) = -0.0136` in Aug) and is omitted from `december_chart_inputs.csv`.
   * **Action:** Exclude `quote_signal` after verifying via a held-out August ablation (dropped vs. raw vs. regime-modeled).

2. **Sign-Flipped `weight` Values (ETL Polarity Bug):**
   * **292 train rows (`0.61%`)** and **145 validation rows (`1.21%`)** have negative weights (`-47,500` to `-5,000` lb, `0` zeros)—exact mirrors of valid `[5,000, 47,500]` lb loads.
   * On clean Dry Van loads, `corr(abs(weight), rpm) = +0.163` matches `corr(pos_weight, rpm) = +0.211`.
   * **Action:** Create a `weight_was_negative` indicator flag and apply `abs(weight)`.

3. **Corrupted `posted_rate` Target Outliers (~1.4% of Train Rows):**
   * Every month (`1.24%–1.65%`) contains extreme `rpm` anomalies: **337 rows `< $1.20/mi`** (down to `$0.334/mi`) and **342 rows `> $3.60/mi`** (up to `$14.125/mi`, `posted_rate` up to `$25,533`).
   * **Action:** Never drop outliers from validation sets; handle strictly inside training folds (robust L1/Huber loss or train-only outlier filtering) and report both **Raw Holdout MAE** and **Clean Holdout MAE**.

4. **Unseen Cities & Lanes in Validation (Cold-Start Spatial Risk):**
   * `validation.csv` jumps from 64 to 72 cities, adding **8 unseen cities** (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) and **736 unseen lanes** (of 4,214).
   * Every city maps consistently to a unique `(lat, lon)` (`0` coordinate conflicts).
   * **Action:** Replace raw city/lane memorization with continuous geospatial features (`lat`, `lon`, `haversine_miles`, `circuity`, cyclical bearing, `Δlat/Δlon`).

5. **Short-Haul `distance` Floor (`70.0` Miles):**
   * Highway `distance` follows a `1.182` median circuity ratio (`distance / haversine_miles`), except **22 train** and **16 validation** short-haul loads (`New York–Allentown`, `New Orleans–Shreveport`, `Lubbock–Austin`) floored at `70.0` miles (`circuity` up to `78.5`).
   * **Action:** Keep `distance` intact (minimum billable miles) and cap/guard `circuity` features.

---

## 4. Key Findings & Rate Drivers

Controlling for `Dry Van` equipment and medium hauls (`800–1,200` mi, clean `rpm` in `[1.4, 3.0]`):

* **Distance & Fixed-Cost Physics:** `distance` dominates total USD rate (`corr(distance, posted_rate) = +0.909`), while `rpm` drops with distance (`corr = -0.273`) because fixed pickup/delivery overhead spreads over more miles (modeled cleanly via `1 / distance`).
* **Macro Market Tightness (`market_index`):** Strongest dynamic rate driver (`corr(market_index, rpm) = +0.466` within the controlled slice). Peaks in late spring/summer (`1.30` May) and shifts lower in Sep–Dec (`0.89–0.93`).
* **Load Weight:** Positive pricing relationship (`corr(weight, rpm) = +0.386` within the controlled slice).
* **Equipment Type:** Clear cost tiers — `Dry Van` (`median $2.05/mi`) < `Flatbed` (`$2.22/mi`) < `Reefer` (`$2.31/mi`).
* **Geography:** Coordinates correlate negatively (`-0.27 to -0.28`) in the controlled slice, reflecting regional headhaul/backhaul rate differentials across the US.
* **Calendar & Weekly Rhythm:** Clean `rpm` climbs from `$2.07/mi` (Jan) to `$2.30/mi` (Jun), softens in Aug (`$2.16/mi`), and sits at `$2.20–$2.21/mi` (Sep–Oct). Controlling for `market_index` and load attributes reveals a steady upward linear trend across 2025 (`corr(days, resid_rpm) = +0.517`). Within weeks, rates and `market_index` peak **Wednesday–Thursday** (`$2.10–$2.11/mi` Dry Van) and trough **Sunday–Monday** (`$2.06–$2.07/mi`).

---

## 5. Modeling Readiness & Next Steps

1. **Out-of-Time + Spatial Validation:** Validate on **Jan–Aug → Sep–Oct** (matching the 2-month Nov–Dec horizon) plus expanding monthly folds (`Aug`, `Sep`, `Oct`) and an **8-city Group Holdout** to verify spatial cold-start generalization. *(Note: Oct 31 cutoff means local CV cannot directly observe Thanksgiving/Christmas surges.)*
2. **Option A Baseline → Option C Hybrid:** Start with **Option A** (`Ridge` on `rpm` with linear `days` trend and `dow_sin/cos`, avoiding annual `doy` harmonics that bend downward after June's peak), then upgrade to **Option C** (`Ridge Stage 1 + HistGB L1 Residual`, excluding `days` from Stage 2 so trees cannot clamp to late-month spikes). Validate `sample_weight=distance` vs. unweighted empirically on holdout MAE.
3. **Bridge December's 6-Feature Schema:** Look up exact `Lexington` (`36.99152, -84.99876`) and `Fort Wayne` (`41.31561, -85.36206`) coordinates from `train_test.csv`, and compare Path A (calendar-forecasted `market_index`) vs. Path B (`validation.csv` daily median) side-by-side.
