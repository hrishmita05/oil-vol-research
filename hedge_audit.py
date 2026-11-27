"""
Year-by-year breakdown of the headline hedge variant (Brent, ovx_level_z,
threshold 1.0, flip, 2 vol-point cost), to check whether the gain over
baseline is broad-based or driven by a small number of extreme days.
"""
import numpy as np
import pandas as pd

from analysis import FIRST_TEST_YEAR, build_features, build_inventory_signal, load_daily
from hedge_strategy import build_signals, exposure_series

SIGNAL = "ovx_level_z"
THRESHOLD = 1.0
RESPONSE = "flip"
COST_VOL_POINTS = 0.02


def main():
    daily = load_daily()
    inv_z = build_inventory_signal(daily.index)
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    for price, label in [("wti", "WTI"), ("brent", "Brent")]:
        feats_full = build_features(daily, inv_z, price).dropna()
        signals_full = build_signals(feats_full)
        mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
        feats = feats_full.loc[mask]
        signals = signals_full.loc[mask]

        exposure = exposure_series(signals[SIGNAL], THRESHOLD, RESPONSE)
        sigma = np.sqrt(feats["iv_var"])
        raw = feats["rv_fwd"] - feats["iv_var"]
        cost = 2 * sigma * COST_VOL_POINTS * exposure.abs()
        net = exposure * raw - cost

        by_year = net.groupby(net.index.year).agg(["mean", "sum", "count"])
        long_days = net[exposure == 1]

        print(f"\n{label}: {SIGNAL} > {THRESHOLD}, response={RESPONSE}, "
              f"cost={COST_VOL_POINTS * 100:.0f} vol pts")
        print(f"  overall mean net payoff: {net.mean():.4f}")
        print("\n  Year-by-year (mean, sum, day count):")
        print(by_year.round(4).to_string())
        print(f"\n  Top 10 single days by net payoff "
              f"(all from the {int((exposure == 1).sum())} 'long' days):")
        print(long_days.sort_values(ascending=False).head(10).round(4).to_string())


if __name__ == "__main__":
    main()