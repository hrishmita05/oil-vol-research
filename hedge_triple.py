"""
Test adding the EIA inventory-surprise signal (inv_z) as a third condition
alongside the mom_and_vix combo -- does it add anything real, or does it
just remove good days the way GPR did?

Does not modify hedge_strategy.py; only imports from it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import FIRST_TEST_YEAR, build_features, build_inventory_signal, load_daily
from hedge_strategy import build_signals, load_vix, net_payoff, newey_west_mean

OUT = Path("output")
OUT.mkdir(exist_ok=True)

SPIKE_THRESHOLD = 1.0
COST_VOL_POINTS = [0.0, 0.02]
RESPONSE = "flip"


def exposure_from_mask(fired, response):
    exposure = pd.Series(-1.0, index=fired.index)
    exposure[fired] = 0.0 if response == "flat" else 1.0
    return exposure


def summarise_variant(feats, exposure, costs, label):
    rows = []
    for c in costs:
        net = net_payoff(feats, exposure, c)
        mean, t, n_obs = newey_west_mean(net)
        by_year = net.groupby(net.index.year).sum()
        biggest_year = by_year.abs().idxmax() if len(by_year) else None
        biggest_share = (
            by_year[biggest_year] / by_year.sum()
            if biggest_year is not None and by_year.sum() != 0
            else np.nan
        )
        rows.append(
            {
                "variant": label,
                "cost_vol_points": c,
                "total": float(net.sum()),
                "mean": mean,
                "t_nw": t,
                "n_fired": int((exposure != -1).sum()),
                "years_positive": int((by_year > 0).sum()),
                "years_total": len(by_year),
                "biggest_magnitude_year": biggest_year,
                "biggest_year_share_of_total": biggest_share,
            }
        )
    return rows


def main():
    daily = load_daily()
    inv_z_series = build_inventory_signal(daily.index)
    vix = load_vix()
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    all_rows = []
    for price in ["wti", "brent"]:
        feats_full = build_features(daily, inv_z_series, price).dropna()
        signals_full = build_signals(feats_full, daily, price, vix)

        mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
        feats = feats_full.loc[mask]
        signals = signals_full.loc[mask]

        mom_on = signals["mom_z"] > SPIKE_THRESHOLD
        vix_on = signals["vix_z"] > SPIKE_THRESHOLD
        inv_on = signals["inv_z"] > SPIKE_THRESHOLD

        variants = {
            "mom_and_vix": mom_on & vix_on,
            "mom_and_vix_and_inv": mom_on & vix_on & inv_on,
            "any_2_of_3": (mom_on.astype(int) + vix_on.astype(int) + inv_on.astype(int)) >= 2,
        }

        for label, fired in variants.items():
            exposure = exposure_from_mask(fired, RESPONSE)
            for row in summarise_variant(feats, exposure, COST_VOL_POINTS, label):
                row["market"] = price
                all_rows.append(row)

    results = pd.DataFrame(all_rows)
    results.to_csv(OUT / "hedge_triple_results.csv", index=False)
    pd.set_option("display.width", 160)
    print("\nTHREE-SIGNAL RESULTS (mom, vix, inventory)")
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()