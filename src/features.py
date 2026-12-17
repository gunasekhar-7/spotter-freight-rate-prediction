import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_sin_cos(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


def calendar_features(dates: pd.Series, include_annual: bool = False) -> pd.DataFrame:
    dt = pd.to_datetime(dates)
    days = (dt - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float)
    dow = dt.dt.dayofweek.to_numpy(dtype=float)
    data = {
        "days": days,
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
    }
    if include_annual:
        doy = dt.dt.dayofyear.to_numpy(dtype=float)
        data["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        data["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    return pd.DataFrame(data, index=dates.index)


def fit_cleaning_stats(train_df: pd.DataFrame) -> dict:
    # Compute medians strictly on training rows to avoid leakage
    return {
        "weight_median": float(train_df["weight"].abs().median()),
        "market_median": float(train_df["market_index"].median()),
    }


def prepare_december_inputs(
    dec_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    market_mode: str = "calendar",
) -> pd.DataFrame:
    """Fill missing lat/lon and daily market_index on the 6-feature December file."""
    out = dec_df.copy()

    # Exact city coordinates from labeled history (never hardcode)
    pickup_coords = train_df.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    delivery_coords = train_df.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    out["pickup_lat"] = out["pickup"].map(pickup_coords["pickup_lat"])
    out["pickup_lon"] = out["pickup"].map(pickup_coords["pickup_lon"])
    out["delivery_lat"] = out["delivery"].map(delivery_coords["delivery_lat"])
    out["delivery_lon"] = out["delivery"].map(delivery_coords["delivery_lon"])

    if market_mode == "calendar":
        # Smooth weekly + annual calendar fit on train_df only (strictly out-of-sample)
        tr_clean = train_df.dropna(subset=["market_index"])
        X_cal_tr = calendar_features(tr_clean["date"], include_annual=True).drop(columns=["days"])
        cal_model = Ridge(alpha=100.0).fit(X_cal_tr, tr_clean["market_index"])
        X_cal_out = calendar_features(out["date"], include_annual=True).drop(columns=["days"])
        out["market_index"] = cal_model.predict(X_cal_out)
    elif market_mode == "val_daily":
        if val_df is None:
            raise ValueError("val_df is required when market_mode='val_daily'")
        daily = val_df.groupby("date")["market_index"].median()
        out["market_index"] = out["date"].map(daily)
    else:
        raise ValueError(f"Unknown market_mode: {market_mode}")

    return out


def build_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Clean anomalies and build continuous features (drops quote_signal)."""
    w_raw = df["weight"]
    w_missing = w_raw.isna().astype(float)
    w_was_neg = (w_raw < 0).fillna(False).astype(float)
    # ETL sign-flip bug turns valid weights negative; abs() recovers true magnitude
    w_clean = w_raw.abs().fillna(stats["weight_median"])

    m_raw = df["market_index"]
    m_missing = m_raw.isna().astype(float)
    same_day_med = df.groupby("date")["market_index"].transform("median")
    m_clean = m_raw.fillna(same_day_med).fillna(stats["market_median"])

    dist = df["distance"].astype(float)
    hav = haversine_miles(
        df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
    )
    # Cap circuity so the 70-mile short-haul floor does not create extreme ratios
    circuity = np.clip(dist / np.maximum(hav, 1.0), 1.0, 2.5)
    b_sin, b_cos = bearing_sin_cos(
        df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
    )

    mid_lat = 0.5 * (df["pickup_lat"] + df["delivery_lat"])
    mid_lon = 0.5 * (df["pickup_lon"] + df["delivery_lon"])
    is_reefer = (df["equipment"] == "Reefer").astype(float)
    is_flatbed = (df["equipment"] == "Flatbed").astype(float)
    inv_dist = 1.0 / dist

    cal = calendar_features(df["date"])
    X = pd.DataFrame(
        {
            "distance": dist,
            "inv_distance": inv_dist,
            "log_distance": np.log(dist),
            "haversine_miles": hav,
            "circuity": circuity,
            "weight": w_clean,
            "weight_missing": w_missing,
            "weight_was_negative": w_was_neg,
            "market_index": m_clean,
            "market_index_missing": m_missing,
            "pickup_lat": df["pickup_lat"].astype(float),
            "pickup_lon": df["pickup_lon"].astype(float),
            "delivery_lat": df["delivery_lat"].astype(float),
            "delivery_lon": df["delivery_lon"].astype(float),
            "dlat": df["delivery_lat"] - df["pickup_lat"],
            "dlon": df["delivery_lon"] - df["pickup_lon"],
            "mid_lat": mid_lat,
            "mid_lon": mid_lon,
            "rot_plus": mid_lat + mid_lon,
            "rot_minus": mid_lat - mid_lon,
            "bearing_sin": b_sin,
            "bearing_cos": b_cos,
            "is_reefer": is_reefer,
            "is_flatbed": is_flatbed,
            "inv_dist_x_reefer": inv_dist * is_reefer,
            "inv_dist_x_flatbed": inv_dist * is_flatbed,
            "mkt_x_reefer": m_clean * is_reefer,
            "mkt_x_flatbed": m_clean * is_flatbed,
        },
        index=df.index,
    )
    return pd.concat([X, cal], axis=1)
