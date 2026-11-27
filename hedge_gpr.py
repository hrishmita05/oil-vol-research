"""
Test whether the AI-text-based oil geopolitical-risk index (GPR_OIL, or the
broader GPR_AI index) helps the short-vol-with-hedge strategy -- either as
its own signal, or as a slow-moving "regime gate" layered on top of the
mom_and_vix spike trigger that's worked best so far.

Does not modify hedge_strategy.py; only imports from it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import FIRST_TEST_YEAR, build_features, build_inventory_signal, load_daily
from hedge_strategy import (
    build_signals,
    expanding_z,
    load_vix,
    net_payoff,
    newey_west_mean,
)

RAW = Path("data/raw")
OUT = Path("output")
OUT.mkdir(exist_ok=True)

SPIKE_THRESHOLD = 1.0            # mom_z / vix_z trigger, matches hedge_combo.py
GPR_OWN_THRESHOLDS = [1.0, 1.5]  # testing gpr signal as a standalone spike signal
GATE_THRESHOLDS = [0.0, 0.5]     # lower bar: gpr as a persistent "risk is on" gate
COST_VOL_POINTS = [0.0, 0.02]
RESPONSE = "flip"
GPR_SIGNAL_COL = "gpr_z"   # broad AI-GPR index. Set to "gpr_oil_z" for the oil-specific one.


def load_gpr(path=RAW / "ai_gpr_daily.csv"):
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in ("date", "day", "dates")), df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    oil_col = next((c for c in df.columns if "OIL" in c.upper()), None)
    broad_col = next(
        (c for c in df.columns if c.upper() in ("GPR_AI", "GPR", "GPRD_AI", "GPRD")),
        df.columns[0],
    )
    print(f"ai_gpr_daily.csv columns: {df.columns.tolist()}")
    print(f"using broad index column:  {broad_col}")
    print(f"using oil-specific column: {oil_col}")
    if oil_col is None:
        raise RuntimeError(
            "No column with 'OIL' in its name found in ai_gpr_daily.csv -- "
            "open the file and tell me the real column names."
        )
    return df[[broad_col, oil_col]].rename(columns={broad_col: "gpr", oil_col: "gpr_oil"})


def gpr_signals(gpr_raw, index):
    aligned = gpr_raw.reindex(index, method="ffill").shift(1)  # avoid look-ahead
    return pd.DataFrame(
        {
            "gpr_z": expanding_z(aligned["gpr"]),
            "gpr_oil_z": expanding_z(aligned["gpr_oil"]),
        },
        index=index,
    )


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
    inv_z = build_inventory_signal(daily.index)
    vix = load_vix()
    gpr_raw = load_gpr()
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    all_rows = []
    for price in ["wti", "brent"]:
        feats_full = build_features(daily, inv_z, price).dropna()
        signals_full = build_signals(feats_full, daily, price, vix)
        signals_full = signals_full.join(gpr_signals(gpr_raw, feats_full.index))

        mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
        feats = feats_full.loc[mask]
        signals = signals_full.loc[mask]

        for thr in GPR_OWN_THRESHOLDS:
            fired = signals[GPR_SIGNAL_COL] > thr
            exposure = exposure_from_mask(fired, RESPONSE)
            for row in summarise_variant(feats, exposure, COST_VOL_POINTS, f"{GPR_SIGNAL_COL}>{thr}"):
                row["market"] = price
                all_rows.append(row)

        base_fired = (signals["mom_z"] > SPIKE_THRESHOLD) & (signals["vix_z"] > SPIKE_THRESHOLD)
        for row in summarise_variant(feats, exposure_from_mask(base_fired, RESPONSE), COST_VOL_POINTS, "mom_and_vix"):
            row["market"] = price
            all_rows.append(row)

        for gate in GATE_THRESHOLDS:
            fired = base_fired & (signals[GPR_SIGNAL_COL] > gate)
            exposure = exposure_from_mask(fired, RESPONSE)
            for row in summarise_variant(feats, exposure, COST_VOL_POINTS, f"mom_and_vix_gated_{GPR_SIGNAL_COL}>{gate}"):
                row["market"] = price
                all_rows.append(row)

    results = pd.DataFrame(all_rows)
    results.to_csv(OUT / "hedge_gpr_results.csv", index=False)
    pd.set_option("display.width", 160)
    print("\nGPR SIGNAL RESULTS")
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()