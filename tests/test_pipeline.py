import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import build_features, fit_cleaning_stats, prepare_december_inputs


def test_feature_hygiene():
    tr = pd.read_csv("data/train_test.csv")
    va = pd.read_csv("data/validation.csv")
    dec = pd.read_csv("data/december_chart_inputs.csv")

    stats = fit_cleaning_stats(tr)
    X_va = build_features(va, stats)

    assert "quote_signal" not in X_va.columns, "quote_signal must be excluded"
    assert not X_va.isna().any().any(), "Feature matrix must have zero NaNs"
    assert (X_va["weight"] > 0).all(), "Cleaned weights must be strictly positive"
    neg_mask = va["weight"] < 0
    assert (X_va.loc[neg_mask, "weight_was_negative"] == 1.0).all()

    dec_filled = prepare_december_inputs(dec, tr, val_df=va, market_mode="val_daily")
    X_dec = build_features(dec_filled, stats)
    assert len(X_dec) == 31 and not X_dec.isna().any().any()


def test_outputs():
    val_pred = pd.read_csv("validation_predictions.csv")
    assert list(val_pred.columns) == ["load_id", "predicted_rate"]
    assert len(val_pred) == 12_000
    assert val_pred["load_id"].iloc[0] == "TE-000001"
    assert val_pred["load_id"].iloc[-1] == "TE-012000"
    assert np.isfinite(val_pred["predicted_rate"]).all()
    assert (val_pred["predicted_rate"] > 0).all()

    dec_pred = pd.read_csv("december_predictions.csv")
    assert len(dec_pred) == 31
    assert np.isfinite(dec_pred["predicted_rate"]).all()
    assert (dec_pred["predicted_rate"] > 0).all()
    assert dec_pred["predicted_rate"].std() > 1.0, "December curve should not be flat"


if __name__ == "__main__":
    test_feature_hygiene()
    test_outputs()
    print("All pipeline & output checks passed.")
