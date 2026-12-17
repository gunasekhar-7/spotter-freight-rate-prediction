import numpy as np
import pandas as pd


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def audit_frame(name: str, df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n================ {name} (rows={len(df):,}, cols={df.shape[1]}) ================")
    print("dtypes:\n", df.dtypes.to_string())
    nulls = df.isna().sum()
    print("nulls:", nulls[nulls > 0].to_dict() or "None")
    if "load_id" in df.columns:
        print("dup load_id:", int(df["load_id"].duplicated().sum()))
    feat_cols = [c for c in df.columns if c not in ("load_id", "posted_rate")]
    print("dup feature rows:", int(df.duplicated(subset=feat_cols).sum()))

    for col in [c for c in ["pickup", "delivery", "equipment"] if c in df.columns]:
        s = df[col].dropna().astype(str)
        ws = int((s != s.str.strip()).sum())
        print(f"  {col}: nunique={s.nunique()}, leading/trailing_ws={ws}")
        if col == "equipment":
            print("    equipment counts:", df[col].value_counts(dropna=False).to_dict())

    df = df.copy()
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    print(f"date: min={df['date_dt'].min()}, max={df['date_dt'].max()}, invalid={int(df['date_dt'].isna().sum())}")
    full_days = pd.date_range(df["date_dt"].min(), df["date_dt"].max(), freq="D")
    missing_days = sorted(set(full_days) - set(df["date_dt"].dropna()))
    print(f"missing calendar days: {len(missing_days)}")
    daily_n = df.groupby("date_dt").size()
    print(f"loads/day: min={daily_n.min()}, median={daily_n.median():.1f}, max={daily_n.max()}")

    num_cols = [c for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight", "market_index", "quote_signal", "posted_rate"] if c in df.columns]
    qs = df[num_cols].quantile([0.0, 0.005, 0.01, 0.05, 0.5, 0.95, 0.99, 0.995, 1.0]).T
    print("quantiles:\n", qs.round(4).to_string())

    if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"}.issubset(df.columns):
        hav = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
        df["hav_miles"] = hav
        df["dist_ratio"] = df["distance"] / np.where(hav > 0, hav, np.nan)
        print("non-pos distance:", int((df["distance"] <= 0).sum()))
        print("lat/lon out of US-ish box (lat 20..55, lon -130..-60):",
              int((~df["pickup_lat"].between(20, 55) | ~df["delivery_lat"].between(20, 55) |
                   ~df["pickup_lon"].between(-130, -60) | ~df["delivery_lon"].between(-130, -60)).sum()))
        print("dist_ratio quantiles:", df["dist_ratio"].quantile([0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]).round(4).to_dict())
        bad_dist = df[(df["dist_ratio"] < 0.8) | (df["dist_ratio"] > 2.0) | df["dist_ratio"].isna()]
        print(f"dist_ratio outside [0.8, 2.0]: {len(bad_dist)}")
        if len(bad_dist) > 0:
            print(bad_dist[["load_id", "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "hav_miles", "dist_ratio"]].head(8).to_string())

    if "weight" in df.columns:
        print("weight <= 0:", int((df["weight"] <= 0).sum()), "weight > 48000:", int((df["weight"] > 48000).sum()), "weight > 80000:", int((df["weight"] > 80000).sum()))
    return df


def main():
    tr = audit_frame("TRAIN_TEST", pd.read_csv("data/train_test.csv"))
    va = audit_frame("VALIDATION", pd.read_csv("data/validation.csv"))
    dec = pd.read_csv("data/december_chart_inputs.csv")
    print(f"\n================ DECEMBER CHART INPUTS (rows={len(dec)}) ================")
    print("cols:", list(dec.columns))

    # City coordinate consistency & overlap
    for col, lat_c, lon_c in [("pickup", "pickup_lat", "pickup_lon"), ("delivery", "delivery_lat", "delivery_lon")]:
        tr_cities = set(tr[col].dropna().astype(str).str.strip())
        va_cities = set(va[col].dropna().astype(str).str.strip())
        print(f"\n{col}: unseen in val = {sorted(va_cities - tr_cities)}")
        all_pts = pd.concat([tr[[col, lat_c, lon_c]], va[[col, lat_c, lon_c]]])
        spread = all_pts.groupby(col)[[lat_c, lon_c]].nunique()
        multi = spread[(spread[lat_c] > 1) | (spread[lon_c] > 1)]
        print(f"{col} cities with >1 (lat,lon) pair: {len(multi)}")
        if len(multi) > 0:
            print(multi.head(5).to_string())

    tr_lanes = set(zip(tr["pickup"].astype(str).str.strip(), tr["delivery"].astype(str).str.strip()))
    va_lanes = set(zip(va["pickup"].astype(str).str.strip(), va["delivery"].astype(str).str.strip()))
    print(f"\nLanes: train={len(tr_lanes)}, val={len(va_lanes)}, unseen in val={len(va_lanes - tr_lanes)}")

    # Target & signal analysis on train_test
    tr_clean = tr.dropna(subset=["posted_rate", "distance"]).copy()
    tr_clean = tr_clean[tr_clean["distance"] > 0]
    tr_clean["rpm"] = tr_clean["posted_rate"] / tr_clean["distance"]
    print("\n================ TARGET & SIGNALS (TRAIN_TEST) ================")
    print("posted_rate <= 0:", int((tr["posted_rate"] <= 0).sum()))
    print("rpm quantiles:", tr_clean["rpm"].quantile([0.0, 0.005, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.995, 1.0]).round(4).to_dict())
    print("rpm by equipment:\n", tr_clean.groupby("equipment")["rpm"].agg(["count", "mean", "median", "std", "min", "max"]).round(4).to_string())

    # Correlations
    corr_cols = ["distance", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]
    print("\nPearson correlations:\n", tr_clean[corr_cols].corr().round(4).to_string())

    # Check quote_signal relationship
    tr_clean["qs_x_dist"] = tr_clean["quote_signal"] * tr_clean["distance"]
    tr_clean["rate_vs_qs_diff"] = tr_clean["posted_rate"] - tr_clean["qs_x_dist"]
    tr_clean["rpm_minus_qs"] = tr_clean["rpm"] - tr_clean["quote_signal"]
    print("\nrpm - quote_signal quantiles:", tr_clean["rpm_minus_qs"].quantile([0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]).round(4).to_dict())

    # Monthly trend across train_test + validation
    tr_clean["ym"] = tr_clean["date_dt"].dt.to_period("M")
    print("\nMonthly summary (TRAIN_TEST):")
    print(tr_clean.groupby("ym").agg(
        n=("posted_rate", "size"),
        rate_mean=("posted_rate", "mean"),
        rpm_mean=("rpm", "mean"),
        rpm_med=("rpm", "median"),
        mkt_mean=("market_index", "mean"),
        qs_mean=("quote_signal", "mean"),
        dist_mean=("distance", "mean"),
    ).round(4).to_string())

    va["ym"] = va["date_dt"].dt.to_period("M")
    print("\nMonthly summary (VALIDATION):")
    print(va.groupby("ym").agg(
        n=("distance", "size"),
        mkt_mean=("market_index", "mean"),
        mkt_std=("market_index", "std"),
        qs_mean=("quote_signal", "mean"),
        qs_std=("quote_signal", "std"),
        dist_mean=("distance", "mean"),
    ).round(4).to_string())

    # Day of week pattern
    tr_clean["dow"] = tr_clean["date_dt"].dt.day_name()
    print("\nDay-of-week summary (TRAIN_TEST):")
    print(tr_clean.groupby("dow")[["rpm", "market_index", "quote_signal"]].mean().round(4).to_string())

    # Top/bottom daily rpm dates
    daily_rpm = tr_clean.groupby("date_dt")[["rpm", "market_index", "quote_signal"]].mean()
    print("\nTop 10 highest daily rpm:\n", daily_rpm.sort_values("rpm", ascending=False).head(10).round(4).to_string())
    print("\nTop 10 lowest daily rpm:\n", daily_rpm.sort_values("rpm", ascending=True).head(10).round(4).to_string())

    # Lexington -> Fort Wayne check
    lex_fw_tr = tr[(tr["pickup"].astype(str).str.strip() == "Lexington") & (tr["delivery"].astype(str).str.strip() == "Fort Wayne")]
    lex_fw_va = va[(va["pickup"].astype(str).str.strip() == "Lexington") & (va["delivery"].astype(str).str.strip() == "Fort Wayne")]
    print(f"\nLexington -> Fort Wayne rows: train={len(lex_fw_tr)}, val={len(lex_fw_va)}")
    if len(lex_fw_tr) > 0:
        print(lex_fw_tr[["date", "distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate"]].head(10).to_string())
    lex_tr = tr[tr["pickup"].astype(str).str.strip() == "Lexington"][["pickup_lat", "pickup_lon"]].drop_duplicates()
    fw_tr = tr[tr["delivery"].astype(str).str.strip() == "Fort Wayne"][["delivery_lat", "delivery_lon"]].drop_duplicates()
    print("Lexington pickup coords:", lex_tr.to_dict("records"))
    print("Fort Wayne delivery coords:", fw_tr.to_dict("records"))

    # Monthly quote_signal regime & outlier rate check
    print("\nMonthly quote_signal correlation & outlier rate:")
    for ym, g in tr_clean.groupby("ym"):
        out_rate = ((g["rpm"] < 1.2) | (g["rpm"] > 3.6)).mean()
        print(f"  {ym}: corr(qs,rpm)={g['quote_signal'].corr(g['rpm']):+.4f}, corr(qs,dist)={g['quote_signal'].corr(g['distance']):+.4f}, outlier_rate={out_rate:.4f}")


if __name__ == "__main__":
    main()
