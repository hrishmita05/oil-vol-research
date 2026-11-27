"""Combined-signal test: does requiring mom_z AND vix_z to agree, or letting
either one fire (OR), do better than either alone?

Reads:  data/raw/fred_daily.csv, data/raw/eia_weekly.csv (via analysis.py)
Writes: output/hedge_combo_results.csv, output/hedge_combo_by_year.csv
"""
from pathlib import Path

import pandas as pd

from analysis import FIRST_TEST_YEAR, build_features, build_inventory_signal, load_daily
from hedge_strategy import build_signals, load_vix, net_payoff, newey_west_mean

OUT = Path("output")
THRESHOLDS = [1.0, 1.5]
RESPONSES = ["flat", "flip"]
COST_VOL_POINTS = [0.0, 0.02]


def exposure_from_fired(fired, response):
    exposure = pd.Series(-1, index=fired.index)
    exposure[fired] = 0 if response == "flat" else 1
    return exposure


def summarise(net, exposure):
    active = net[exposure != 0]
    mean_active, t_active, n_active = newey_west_mean(active)
    mean_book, t_book, n_book = newey_west_mean(net)
    return {
        "n_active_days": n_active,
        "mean_payoff_active_days": mean_active,
        "t_stat_active": t_active,
        "mean_payoff_whole_book": mean_book,
        "t_stat_whole_book": t_book,
        "share_days_hedged": float((exposure != -1).mean()),
    }


def main():
    daily = load_daily()
    inv_z = build_inventory_signal(daily.index)
    vix = load_vix()
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    summary_rows, yearly_rows = [], []

    for price, label in [("wti", "WTI"), ("brent", "Brent")]:
        feats_full = build_features(daily, inv_z, price).dropna()
        signals_full = build_signals(feats_full, daily, price, vix)
        mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
        feats = feats_full.loc[mask]
        signals = signals_full.loc[mask]

        combos = {
            "mom_or_vix": lambda thr: (signals["mom_z"] > thr) | (signals["vix_z"] > thr),
            "mom_and_vix": lambda thr: (signals["mom_z"] > thr) & (signals["vix_z"] > thr),
        }

        for cost_c in COST_VOL_POINTS:
            for combo_name, fired_fn in combos.items():
                for thr in THRESHOLDS:
                    for resp in RESPONSES:
                        fired = fired_fn(thr)
                        exposure = exposure_from_fired(fired, resp)
                        net = net_payoff(feats, exposure, cost_c)
                        summary_rows.append({
                            "market": label, "cost_vol_points": round(cost_c * 100, 1),
                            "signal": combo_name, "threshold": thr, "response": resp,
                            "n_fired": int(fired.sum()),
                            **summarise(net, exposure),
                        })
                        for year, group in net.groupby(net.index.year):
                            yearly_rows.append({
                                "market": label, "cost_vol_points": round(cost_c * 100, 1),
                                "signal": combo_name, "threshold": thr, "response": resp,
                                "year": int(year), "sum": float(group.sum()),
                                "mean": float(group.mean()), "count": int(group.count()),
                            })

    summary = pd.DataFrame(summary_rows)
    yearly = pd.DataFrame(yearly_rows)
    summary.to_csv(OUT / "hedge_combo_results.csv", index=False)
    yearly.to_csv(OUT / "hedge_combo_by_year.csv", index=False)

    print("COMBINED-SIGNAL RESULTS (mom_z and vix_z combined with OR / AND)\n")
    print(summary.round(4).to_string(index=False))

    print("\nYEAR-BY-YEAR for each combo:")
    for (mkt, sig, thr, resp, cost), g in yearly.groupby(
        ["market", "signal", "threshold", "response", "cost_vol_points"]
    ):
        total = g["sum"].sum()
        n_pos = (g["sum"] > 0).sum()
        print(f"\n  {mkt} {sig}>{thr} {resp} cost={cost}: total={total:.2f}, "
              f"positive in {n_pos} of {len(g)} years")
        print(g.sort_values("year")[["year", "sum"]].round(2).to_string(index=False))

    print(f"\nSaved to {OUT.resolve()}")


if __name__ == "__main__":
    main()