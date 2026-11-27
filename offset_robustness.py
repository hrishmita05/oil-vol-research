"""Check whether the gated-strategy null result is stable across different
starting offsets for the non-overlapping 21-day grid, since the grid's
start date is an arbitrary choice."""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import FIRST_TEST_YEAR, build_features, build_inventory_signal, load_daily
from hedge_strategy import build_signals, load_vix

THRESHOLD = 1.0
BLOCK = 21
COST = 0.02


def run_offset(feats, fired, offset):
    n = len(feats)
    rows = []
    pos = offset
    while pos < n:
        end = min(pos + BLOCK, n)
        entry = feats.index[pos]
        fired_at_entry = bool(fired.loc[entry])
        exposure = 1.0 if fired_at_entry else -1.0
        rv_fwd = feats.loc[entry, "rv_fwd"]
        iv_var = feats.loc[entry, "iv_var"]
        cost_term = 2 * np.sqrt(iv_var) * COST * abs(exposure)
        payoff = exposure * (rv_fwd - iv_var) - cost_term
        rows.append({"fired": fired_at_entry, "payoff": payoff})
        pos = end
    df = pd.DataFrame(rows)
    return df["payoff"].sum(), int(df["fired"].sum()), len(df)


def main():
    daily = load_daily()
    inv_z = build_inventory_signal(daily.index)
    vix = load_vix()
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    for price in ["wti", "brent"]:
        feats_full = build_features(daily, inv_z, price).dropna()
        signals_full = build_signals(feats_full, daily, price, vix)
        mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
        feats = feats_full.loc[mask]
        signals = signals_full.loc[mask]
        fired = (signals["mom_z"] > THRESHOLD) & (signals["vix_z"] > THRESHOLD)

        print(f"\n{price.upper()}: total payoff across 21 different grid offsets (0-20 trading days)")
        totals = []
        for offset in range(BLOCK):
            total, n_fired, n_blocks = run_offset(feats, fired, offset)
            totals.append(total)
            print(f"  offset={offset:>2}  total={total:>7.2f}  episodes={n_fired:>2}  blocks={n_blocks}")
        totals = np.array(totals)
        print(f"  -> across offsets: mean={totals.mean():.2f}, min={totals.min():.2f}, max={totals.max():.2f}, "
              f"positive in {int((totals>0).sum())}/{BLOCK}")


if __name__ == "__main__":
    main()