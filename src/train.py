from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build_features, fit_cleaning_stats, prepare_december_inputs

RANDOM_STATE = 42


def eval_metrics(y_true_usd: np.ndarray, y_pred_usd: np.ndarray, dist: np.ndarray) -> dict:
    rpm_true = y_true_usd / dist
    rpm_pred = y_pred_usd / dist
    clean_mask = (rpm_true >= 1.2) & (rpm_true <= 3.6)
    return {
        "raw_mae": float(mean_absolute_error(y_true_usd, y_pred_usd)),
        "clean_mae": float(mean_absolute_error(y_true_usd[clean_mask], y_pred_usd[clean_mask])),
        "med_ae": float(median_absolute_error(y_true_usd, y_pred_usd)),
        "clean_r2_rpm": float(r2_score(rpm_true[clean_mask], rpm_pred[clean_mask])),
    }


def fit_predict_option_a(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    weight_by_dist: bool = True,
    filter_outliers: bool = True,
    log_target: bool = False,
) -> np.ndarray:
    stats = fit_cleaning_stats(tr_df)
    X_tr = build_features(tr_df, stats)
    X_va = build_features(va_df, stats)
    rpm_tr = (tr_df["posted_rate"] / tr_df["distance"]).to_numpy()

    keep = (rpm_tr >= 1.2) & (rpm_tr <= 3.6) if filter_outliers else np.ones(len(tr_df), dtype=bool)
    X_fit = X_tr.loc[keep]
    target = np.log(rpm_tr[keep]) if log_target else rpm_tr[keep]
    sw = tr_df.loc[keep, "distance"].to_numpy() if weight_by_dist else None

    model = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
    model.fit(X_fit, target, **({"ridge__sample_weight": sw} if sw is not None else {}))
    pred = model.predict(X_va)
    pred_rpm = np.exp(pred) if log_target else pred
    return np.clip(pred_rpm, 0.5, 10.0) * va_df["distance"].to_numpy()


def fit_predict_option_b(tr_df: pd.DataFrame, va_df: pd.DataFrame, weight_by_dist: bool = True) -> np.ndarray:
    stats = fit_cleaning_stats(tr_df)
    X_tr = build_features(tr_df, stats)
    X_va = build_features(va_df, stats)
    rpm_tr = (tr_df["posted_rate"] / tr_df["distance"]).to_numpy()
    sw = tr_df["distance"].to_numpy() if weight_by_dist else None

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        random_state=RANDOM_STATE,
    )
    model.fit(X_tr, rpm_tr, sample_weight=sw)
    pred_rpm = np.clip(model.predict(X_va), 0.5, 10.0)
    return pred_rpm * va_df["distance"].to_numpy()


def fit_predict_option_c(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    weight_by_dist: bool = False,
    normalize_by_mkt: bool = False,
) -> np.ndarray:
    stats = fit_cleaning_stats(tr_df)
    X_tr = build_features(tr_df, stats)
    X_va = build_features(va_df, stats)

    rpm_tr = (tr_df["posted_rate"] / tr_df["distance"]).to_numpy()
    keep = (rpm_tr >= 1.2) & (rpm_tr <= 3.6)

    if normalize_by_mkt:
        mkt_tr = X_tr["market_index"].to_numpy()
        mkt_va = X_va["market_index"].to_numpy()
        y_tr = rpm_tr / mkt_tr
    else:
        y_tr = rpm_tr

    # Stage 1: Ridge on clean training rows captures linear time trend, market_index, 1/distance, and DOW
    sw_s1 = tr_df.loc[keep, "distance"].to_numpy() if weight_by_dist else None
    stage1 = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
    stage1.fit(X_tr.loc[keep], y_tr[keep], **({"ridge__sample_weight": sw_s1} if sw_s1 is not None else {}))

    # Stage 2: L1 GBDT on residuals captures non-linear geo, equipment, and weight interactions.
    # Drop `days` here so trees cannot clamp onto a late-month spike in the training tail.
    resid_tr = y_tr - stage1.predict(X_tr)
    X2_tr = X_tr.drop(columns=["days"])
    X2_va = X_va.drop(columns=["days"])
    sw_s2 = tr_df["distance"].to_numpy() if weight_by_dist else None
    stage2 = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        random_state=RANDOM_STATE,
    )
    stage2.fit(X2_tr, resid_tr, sample_weight=sw_s2)

    pred_core = stage1.predict(X_va) + stage2.predict(X2_va)
    pred_rpm = pred_core * mkt_va if normalize_by_mkt else pred_core
    return np.clip(pred_rpm, 0.5, 10.0) * va_df["distance"].to_numpy()


def run_cv_and_ablations(df: pd.DataFrame) -> None:
    dt = pd.to_datetime(df["date"])

    print("=== 1. Primary 2-Month Out-of-Time Holdout (Jan–Aug -> Sep–Oct) ===")
    tr = df[dt < "2025-09-01"].copy()
    va = df[dt >= "2025-09-01"].copy()
    y_va = va["posted_rate"].to_numpy()
    d_va = va["distance"].to_numpy()

    runs = {
        "Option A (Ridge, weighted, clean_train)": fit_predict_option_a(tr, va, True, True, False),
        "Option A (Ridge, unweighted, clean_train)": fit_predict_option_a(tr, va, False, True, False),
        "Option A (Ridge, log_rpm, clean_train)": fit_predict_option_a(tr, va, True, True, True),
        "Option B (HistGB L1 standalone, weighted)": fit_predict_option_b(tr, va, True),
        "Option C (Ridge + HistGB L1, weighted)": fit_predict_option_c(tr, va, True, False),
        "Option C (Ridge + HistGB L1, unweighted)": fit_predict_option_c(tr, va, False, False),
        "Option C (rpm / market_index normalized)": fit_predict_option_c(tr, va, True, True),
    }
    for name, pred in runs.items():
        m = eval_metrics(y_va, pred, d_va)
        print(f"  {name:42s} | RawMAE=${m['raw_mae']:6.2f} | CleanMAE=${m['clean_mae']:6.2f} | MedAE=${m['med_ae']:6.2f} | CleanR2_rpm={m['clean_r2_rpm']:.4f}")

    print("\n=== 2. Expanding Monthly Folds (Aug / Sep / Oct) ===")
    for cut, label in [("2025-08-01", "Aug"), ("2025-09-01", "Sep"), ("2025-10-01", "Oct")]:
        end = pd.Timestamp(cut) + pd.offsets.MonthBegin(1)
        tr_m = df[dt < cut]
        va_m = df[(dt >= cut) & (dt < end)]
        ma = eval_metrics(va_m["posted_rate"].to_numpy(), fit_predict_option_a(tr_m, va_m), va_m["distance"].to_numpy())
        mc = eval_metrics(va_m["posted_rate"].to_numpy(), fit_predict_option_c(tr_m, va_m), va_m["distance"].to_numpy())
        print(f"  {label}: Option A CleanMAE=${ma['clean_mae']:6.2f} (MedAE=${ma['med_ae']:5.2f}) | Option C CleanMAE=${mc['clean_mae']:6.2f} (MedAE=${mc['med_ae']:5.2f})")

    print("\n=== 3. August quote_signal 3-Arm Ablation (Train Jan–Jul -> Validate Aug) ===")
    tr_aug = df[dt < "2025-08-01"].copy()
    va_aug = df[(dt >= "2025-08-01") & (dt < "2025-09-01")].copy()
    stats_aug = fit_cleaning_stats(tr_aug)
    X_tr_a = build_features(tr_aug, stats_aug)
    X_va_a = build_features(va_aug, stats_aug)
    rpm_a = (tr_aug["posted_rate"] / tr_aug["distance"]).to_numpy()
    flipped_months = {4, 5, 7, 10}
    tr_m_num = pd.to_datetime(tr_aug["date"]).dt.month
    va_m_num = pd.to_datetime(va_aug["date"]).dt.month
    qs_regime_tr = np.where(tr_m_num.isin(flipped_months), 4.15 - tr_aug["quote_signal"], tr_aug["quote_signal"])
    qs_regime_va = np.where(va_m_num.isin(flipped_months), 4.15 - va_aug["quote_signal"], va_aug["quote_signal"])

    for tag, qs_tr_col, qs_va_col in [
        ("DROPPED quote_signal       ", None, None),
        ("RAW quote_signal           ", tr_aug["quote_signal"].to_numpy(), va_aug["quote_signal"].to_numpy()),
        ("REGIME-ALIGNED quote_signal", qs_regime_tr, qs_regime_va),
    ]:
        Xt, Xv = X_tr_a.copy(), X_va_a.copy()
        if qs_tr_col is not None:
            Xt["quote_signal"] = qs_tr_col
            Xv["quote_signal"] = qs_va_col
        mdl = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=RANDOM_STATE)
        mdl.fit(Xt, rpm_a, sample_weight=tr_aug["distance"].to_numpy())
        pred = np.clip(mdl.predict(Xv), 0.5, 10.0) * va_aug["distance"].to_numpy()
        m = eval_metrics(va_aug["posted_rate"].to_numpy(), pred, va_aug["distance"].to_numpy())
        print(f"  {tag} | RawMAE=${m['raw_mae']:6.2f} | CleanMAE=${m['clean_mae']:6.2f} | MedAE=${m['med_ae']:6.2f}")

    print("\n=== 4. 8-City Spatial Cold-Start Holdout ===")
    rng = np.random.default_rng(RANDOM_STATE)
    held_cities = set(rng.choice(sorted(df["pickup"].unique()), size=8, replace=False))
    va_sp = df[df["pickup"].isin(held_cities) | df["delivery"].isin(held_cities)].copy()
    tr_sp = df[~(df["pickup"].isin(held_cities) | df["delivery"].isin(held_cities))].copy()
    ma = eval_metrics(va_sp["posted_rate"].to_numpy(), fit_predict_option_a(tr_sp, va_sp), va_sp["distance"].to_numpy())
    mc = eval_metrics(va_sp["posted_rate"].to_numpy(), fit_predict_option_c(tr_sp, va_sp), va_sp["distance"].to_numpy())
    print(f"  8 unseen cities (n={len(va_sp):,}): Option A CleanMAE=${ma['clean_mae']:6.2f} | Option C CleanMAE=${mc['clean_mae']:6.2f}")


def save_path_comparison_plot(dates: pd.Series, pred_cal: np.ndarray, pred_val: np.ndarray) -> None:
    out_path = Path("reports/figures/05_december_path_a_vs_b.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dt = pd.to_datetime(dates)
    fig, ax = plt.subplots(figsize=(10.2, 4.0), dpi=180)
    ax.plot(dt, pred_val, marker="o", markersize=3.5, linewidth=2.3, color="#064A56", label="Path B: Validation daily median market_index (Submitted)")
    ax.plot(dt, pred_cal, marker="s", markersize=3.2, linewidth=2.0, linestyle="--", color="#D95F43", label="Path A: Calendar-projected market_index (Train only)")
    ax.set_title("December 2025 Fixed-Lane Sensitivity: Path A vs. Path B market_index", loc="left", fontweight="bold", fontsize=12)
    ax.set_ylabel("Predicted rate ($)")
    ax.grid(axis="y", color="#DCE4E6", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_submissions(tr_df: pd.DataFrame, va_df: pd.DataFrame, dec_df: pd.DataFrame) -> None:
    dec_cal = prepare_december_inputs(dec_df, tr_df, market_mode="calendar")
    dec_val = prepare_december_inputs(dec_df, tr_df, val_df=va_df, market_mode="val_daily")

    val_pred = fit_predict_option_c(tr_df, va_df)
    dec_pred_cal = fit_predict_option_c(tr_df, dec_cal)
    dec_pred_val = fit_predict_option_c(tr_df, dec_val)

    tpl = pd.read_csv("data/validation_predictions_template.csv")
    tpl["predicted_rate"] = np.round(val_pred, 2)
    tpl.to_csv("validation_predictions.csv", index=False)

    dec_out = dec_df.copy()
    dec_out["predicted_rate"] = np.round(dec_pred_val, 2)
    dec_out.to_csv("december_predictions.csv", index=False)

    save_path_comparison_plot(dec_df["date"], dec_pred_cal, dec_pred_val)
    print("\nSaved validation_predictions.csv, december_predictions.csv & Path A vs B plot.")
    print(f"December Path A (calendar market_index): min=${dec_pred_cal.min():.2f}, max=${dec_pred_cal.max():.2f}, mean=${dec_pred_cal.mean():.2f}")
    print(f"December Path B (val_daily market_index): min=${dec_pred_val.min():.2f}, max=${dec_pred_val.max():.2f}, mean=${dec_pred_val.mean():.2f}")


if __name__ == "__main__":
    train_df = pd.read_csv("data/train_test.csv")
    val_df = pd.read_csv("data/validation.csv")
    dec_df = pd.read_csv("data/december_chart_inputs.csv")
    run_cv_and_ablations(train_df)
    generate_submissions(train_df, val_df, dec_df)
