"""
Build a Brent-scaled implied-variance proxy (since no free Brent-specific
implied-vol index exists) by scaling OVX-implied variance by the trailing
realized-vol ratio of Brent to WTI, computed on past-only data. Then rerun
the final strategy and concentration check on Brent using this proxy
instead of raw OVX, to see whether it changes the 2020-concentration story.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import FIRST_TEST_YEAR, build_features, build_inventory_signal, load_daily
from hedge_strategy import build_signals, load_vix, net_payoff, newey_west_mean

OUT = Path("output")
OUT.mkdir(exist_ok=True)

THRESHOLD = 1.0
RESPONSE = "flip"
COST_VOL_POINTS = [0.0, 0.02]
RATIO_WINDOW = 63  # ~3 months, trailing


def exposure_from_mask(fired, response):
    exposure = pd.Series(-1.0, index=fired.index)
    exposure[fired] = 0.0 if response == "flat" else 1.0
    return exposure


def summarise(net):
    mean, t, n_obs = newey_west_mean(net)
    by_year = net.groupby(net.index.year).sum()
    biggest_year = by_year.abs().idxmax() if len(by_year) else None
    share = by_year[biggest_year] / by_year.sum() if biggest_year is not None and by_year.sum() != 0 else np.nan
    return mean, t, by_year, biggest_year, share


def main():
    daily = load_daily()
    inv_z = build_inventory_signal(daily.index)
    vix = load_vix()
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    # trailing realized-vol ratio, Brent vs WTI, past-only (extra shift for safety)
    ret_wti = daily["wti"].pct_change()
    ret_brent = daily["brent"].pct_change()
    rv_wti = (ret_wti ** 2).rolling(RATIO_WINDOW).mean() * 252
    rv_brent = (ret_brent ** 2).rolling(RATIO_WINDOW).mean() * 252
    ratio = (rv_brent / rv_wti).shift(1)

    feats_full = build_features(daily, inv_z, "brent").dropna()
    signals_full = build_signals(feats_full, daily, "brent", vix)

    mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
    feats = feats_full.loc[mask].copy()
    signals = signals_full.loc[mask]

    ratio_aligned = ratio.reindex(feats.index)
    print(f"ratio stats: mean={ratio_aligned.mean():.3f}, median={ratio_aligned.median():.3f}, "
          f"missing={ratio_aligned.isna().sum()}")

    feats["iv_var_scaled"] = feats["iv_var"] * ratio_aligned
    feats = feats.dropna(subset=["iv_var_scaled"])
    signals = signals.loc[feats.index]

    fired = (signals["mom_z"] > THRESHOLD) & (signals["vix_z"] > THRESHOLD)
    exposure = exposure_from_mask(fired, RESPONSE)

    print("\nBRENT, WTI-OVX RAW vs. VOL-RATIO-SCALED PROXY")
    for cost in COST_VOL_POINTS:
        # raw OVX (original, for direct comparison)
        net_raw = exposure * (feats["rv_fwd"] - feats["iv_var"]) - 2 * np.sqrt(feats["iv_var"]) * cost * exposure.abs()
        mean_r, t_r, by_year_r, by_r, share_r = summarise(net_raw)

        # scaled proxy
        net_scaled = exposure * (feats["rv_fwd"] - feats["iv_var_scaled"]) - 2 * np.sqrt(feats["iv_var_scaled"]) * cost * exposure.abs()
        mean_s, t_s, by_year_s, bs, share_s = summarise(net_scaled)

        print(f"\ncost={cost}")
        print(f"  raw OVX:     total={net_raw.sum():.1f}  mean={mean_r:.3f}  t={t_r:.2f}  "
              f"biggest_year={by_r} share={share_r:.1%}")
        print(f"  scaled:      total={net_scaled.sum():.1f}  mean={mean_s:.3f}  t={t_s:.2f}  "
              f"biggest_year={bs} share={share_s:.1%}")

    out = pd.DataFrame({"ratio": ratio_aligned, "iv_var_raw": feats["iv_var"], "iv_var_scaled": feats["iv_var_scaled"]})
    out.to_csv(OUT / "brent_proxy_check.csv")


if __name__ == "__main__":
    main()