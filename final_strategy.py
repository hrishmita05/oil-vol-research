"""
Canonical final-strategy results for the tearsheet: the chosen variant
(mom_and_vix, threshold=1.0, response=flip) for both WTI and Brent, with a
full year-by-year breakdown at both cost assumptions. Every number quoted
in the write-up should trace back to this one script.
"""
from pathlib import Path

import pandas as pd

from analysis import FIRST_TEST_YEAR, build_features, build_inventory_signal, load_daily
from hedge_strategy import build_signals, load_vix, net_payoff, newey_west_mean

OUT = Path("output")
OUT.mkdir(exist_ok=True)

THRESHOLD = 1.0
RESPONSE = "flip"
COST_VOL_POINTS = [0.0, 0.02]


def exposure_from_mask(fired, response):
    exposure = pd.Series(-1.0, index=fired.index)
    exposure[fired] = 0.0 if response == "flat" else 1.0
    return exposure


def main():
    daily = load_daily()
    inv_z = build_inventory_signal(daily.index)
    vix = load_vix()
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    yearly_rows = []
    summary_rows = []
    for price in ["wti", "brent"]:
        feats_full = build_features(daily, inv_z, price).dropna()
        signals_full = build_signals(feats_full, daily, price, vix)

        mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
        feats = feats_full.loc[mask]
        signals = signals_full.loc[mask]

        fired = (signals["mom_z"] > THRESHOLD) & (signals["vix_z"] > THRESHOLD)
        exposure = exposure_from_mask(fired, RESPONSE)

        for cost in COST_VOL_POINTS:
            net = net_payoff(feats, exposure, cost)
            mean, t, n_obs = newey_west_mean(net)
            by_year = net.groupby(net.index.year).sum()
            for year, val in by_year.items():
                yearly_rows.append({"market": price, "cost_vol_points": cost, "year": int(year), "payoff": float(val)})
            summary_rows.append(
                {
                    "market": price,
                    "cost_vol_points": cost,
                    "total": float(net.sum()),
                    "mean": mean,
                    "t_nw": t,
                    "n_obs": n_obs,
                    "n_fired": int((exposure != -1).sum()),
                    "n_days": len(feats),
                    "years_positive": int((by_year > 0).sum()),
                    "years_total": len(by_year),
                }
            )

    pd.DataFrame(yearly_rows).to_csv(OUT / "final_strategy_by_year.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "final_strategy_summary.csv", index=False)

    pd.set_option("display.width", 160)
    print("\nFINAL STRATEGY SUMMARY (mom_and_vix, threshold=1.0, flip)")
    print(summary.round(3).to_string(index=False))

    print("\nYEAR-BY-YEAR PAYOFF")
    wide = pd.DataFrame(yearly_rows).pivot_table(index="year", columns=["market", "cost_vol_points"], values="payoff")
    print(wide.round(3).to_string())


if __name__ == "__main__":
    main()