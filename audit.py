"""
Audit: check the model's forecast against the actual outcome for a specific day,
and show where the biggest errors happen in a given year.

Run after analysis.py has created the data files:

    python audit.py 2024-03-15     # one trading day, both WTI and Brent
    python audit.py 2020           # biggest WTI and Brent errors in 2020
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis import (
    MODELS,
    build_features,
    build_inventory_signal,
    load_daily,
    refit_forecasts,
    training_rows,
)

MODEL = "har_ovx_inventory"


def audit_day(daily, feats, day, price, model=MODEL):
    day = pd.Timestamp(day)
    if day not in feats.index:
        print(f"\n{day.date()} is not a usable day for {price.upper()} "
              "(weekend, holiday, or within the last month of data).")
        return

    cols = MODELS[model]
    train = training_rows(feats, day)
    X_train = sm.add_constant(train[cols], has_constant="add")
    fit = sm.OLS(train["rv_fwd"], X_train).fit()
    params = fit.params

    row = feats.loc[day, cols].astype(float)
    x = np.concatenate(([1.0], row.to_numpy()))
    forecast = float(x @ params.to_numpy())
    actual = float(feats.loc[day, "rv_fwd"])
    error = actual - forecast

    print(f"\n=== {price.upper()} on {day.date()} (model: {model}) ===")
    print(f"Price that day: {daily.loc[day, price]:.2f}   OVX that day: {daily.loc[day, 'ovx']:.2f}")
    print(f"Trained on {len(train)} rows, {train.index.min().date()} to {train.index.max().date()}")
    print("\nInputs known on that day, and the model's weights:")
    for c in cols:
        print(f"  {c:<12} value {row[c]:>12.4f}   weight {params[c]:>12.4f}")
    print(f"  {'constant':<12} {'':>18}   weight {params['const']:>12.4f}")
    print(f"\nForecast of next-month variance: {forecast:>10.4f}  "
          f"(about {np.sqrt(max(forecast, 0)):.0%} annualised vol)")
    print(f"Actual next-month variance:      {actual:>10.4f}  "
          f"(about {np.sqrt(max(actual, 0)):.0%} annualised vol)")
    print(f"Error (actual - forecast):       {error:>+10.4f}")


def biggest_errors(daily, feats, price, year, model=MODEL, top=10):
    cols = MODELS[model]
    fc = refit_forecasts(feats, cols)
    fc = fc[fc.index.year == year].copy()
    fc["error"] = fc["actual"] - fc["pred"]
    fc["abs_error"] = fc["error"].abs()
    fc["price"] = daily[price].reindex(fc.index)
    fc["price_change_that_day"] = daily[price].pct_change().reindex(fc.index)
    worst = fc.sort_values("abs_error", ascending=False).head(top)

    print(f"\n=== Largest {price.upper()} errors in {year} (model: {model}) ===")
    print(worst[["actual", "pred", "error", "price", "price_change_that_day"]]
          .round(4).to_string())
    print(f"\nMean squared error for {year}: {float((fc['error'] ** 2).mean()):.4f}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    target = sys.argv[1]

    daily = load_daily()
    inv_z = build_inventory_signal(daily.index)

    for price in ["brent", "wti"]:
        feats = build_features(daily, inv_z, price).dropna()
        if target.isdigit() and len(target) == 4:
            biggest_errors(daily, feats, price, int(target))
        else:
            audit_day(daily, feats, target, price)


if __name__ == "__main__":
    main()