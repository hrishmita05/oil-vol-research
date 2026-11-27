"""
Short-volatility-with-hedge strategy, testing five candidate signals, with a
year-by-year breakdown built in for every variant so a single-event artifact
shows up immediately.

Baseline: short oil variance every day. Overlay: when a pre-specified signal
fires, step aside (flat) or flip to long.

Signals (fixed in advance):
  - rv_gap_z:     z-score of (trailing realised variance - OVX variance)
  - ovx_level_z:  z-score of OVX variance itself
  - mom_z:        z-score of |5-day cumulative price return| (the "leverage
                   effect": sharp moves tend to precede higher volatility)
  - inv_z:        the EIA inventory-surprise z-score already built in analysis.py
  - vix_z:        z-score of the VIX level (lagged by 1 day), as a cross-asset
                   systemic-stress signal
  All z-scores use only data known by that day -- no look-ahead.
  Thresholds tested: 1.0 and 1.5 standard deviations.
  Responses tested: "flat" (step aside) and "flip" (go long instead).

Reads:  data/raw/fred_daily.csv, data/raw/eia_weekly.csv (via analysis.py)
Writes:
  output/hedge_signal_<market>.csv    daily signal values and on/off flags
  output/hedge_signal_<market>.png    chart (needs matplotlib)
  output/hedge_strategy_results.csv   overall payoff by variant
  output/hedge_by_year.csv            payoff by variant, broken down by year
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis import (
    FIRST_TEST_YEAR,
    MIN_ROWS,
    RAW,
    WINDOW,
    build_features,
    build_inventory_signal,
    load_daily,
)

OUT = Path("output")
OUT.mkdir(exist_ok=True)

SIGNAL_MIN_HISTORY = 252          # minimum days of history before a z-score is trusted
MOM_WINDOW = 5                    # trading days for the cumulative-return momentum signal
THRESHOLDS = [1.0, 1.5]           # standard deviations; fixed in advance
RESPONSES = ["flat", "flip"]      # what to do when the signal fires
COST_VOL_POINTS = [0.0, 0.02]     # 0 and 2 volatility points
SIGNAL_NAMES = ["rv_gap_z", "ovx_level_z", "mom_z", "inv_z", "vix_z"]


def expanding_z(series):
    """Z-score of `series` using only its own past (expanding mean/std, shifted by 1 day).
    No look-ahead: today's z-score never uses today's value in the mean/std."""
    mean = series.expanding(min_periods=SIGNAL_MIN_HISTORY).mean().shift(1)
    std = series.expanding(min_periods=SIGNAL_MIN_HISTORY).std().shift(1)
    return (series - mean) / std


def momentum_series(daily, feats_index, price):
    """|cumulative MOM_WINDOW-day return| of the price itself, masked around
    non-positive prices (WTI's single negative print in April 2020)."""
    p = daily[price]
    bad = (p <= 0) | (p.shift(MOM_WINDOW) <= 0)
    cum_ret = p.pct_change(MOM_WINDOW).mask(bad)
    return cum_ret.abs().reindex(feats_index)


def load_vix():
    """VIX close, read directly from the raw FRED file (not part of analysis.py's
    load_daily, which only keeps wti/brent/ovx)."""
    raw = pd.read_csv(RAW / "fred_daily.csv", index_col="date", parse_dates=["date"])
    if "vix" not in raw.columns:
        raise RuntimeError(
            "No 'vix' column in data/raw/fred_daily.csv. "
            "Add VIXCLS to FRED_SERIES in download_data.py and re-run it."
        )
    return raw["vix"].dropna()


def build_signals(feats, daily, price, vix):
    gap = feats["rv_month"] - feats["iv_var"]
    signals = pd.DataFrame(index=feats.index)
    signals["rv_gap_z"] = expanding_z(gap)
    signals["ovx_level_z"] = expanding_z(feats["iv_var"])
    signals["mom_z"] = expanding_z(momentum_series(daily, feats.index, price))
    signals["inv_z"] = feats["inv_abs_z"]   # already a lagged, expanding z-score
    vix_lag = vix.shift(1).reindex(feats.index)
    signals["vix_z"] = expanding_z(vix_lag)
    return signals


def exposure_series(signal, threshold, response):
    """-1 = short (default), 0 = flat, +1 = long, on days the signal fires."""
    fired = signal > threshold
    exposure = pd.Series(-1, index=signal.index)
    exposure[fired] = 0 if response == "flat" else 1
    return exposure


def newey_west_mean(x):
    x = pd.Series(x).dropna()
    if len(x) < MIN_ROWS:
        return np.nan, np.nan, len(x)
    fit = sm.OLS(x.values, np.ones(len(x))).fit(
        cov_type="HAC", cov_kwds={"maxlags": WINDOW}
    )
    return float(fit.params[0]), float(fit.tvalues[0]), len(x)


def net_payoff(feats, exposure, cost_c):
    sigma = np.sqrt(feats["iv_var"])
    raw = feats["rv_fwd"] - feats["iv_var"]
    cost = 2 * sigma * cost_c * exposure.abs()
    return exposure * raw - cost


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
    inv_z_series = build_inventory_signal(daily.index)
    vix = load_vix()
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    summary_rows = []
    yearly_rows = []

    for price, label in [("wti", "WTI"), ("brent", "Brent")]:
        feats_full = build_features(daily, inv_z_series, price).dropna()
        signals_full = build_signals(feats_full, daily, price, vix)
        mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
        feats = feats_full.loc[mask]
        signals = signals_full.loc[mask]

        signal_out = feats[["rv_month", "iv_var", "rv_fwd"]].copy()
        signal_out["ovx_pct"] = daily.loc[signal_out.index, "ovx"]
        signal_out = pd.concat([signal_out, signals], axis=1)
        for sig_name in SIGNAL_NAMES:
            for thr in THRESHOLDS:
                signal_out[f"{sig_name}_fires_{thr}"] = signals[sig_name] > thr
        signal_out.to_csv(OUT / f"hedge_signal_{price}.csv")

        print(f"\n{label}: signal fire frequency ({len(feats)} usable days, "
              f"{feats.index.min().date()} to {feats.index.max().date()})")
        for sig_name in SIGNAL_NAMES:
            for thr in THRESHOLDS:
                fired = signals[sig_name] > thr
                years = fired[fired].index.year.value_counts().sort_index()
                print(f"  {sig_name} > {thr}: fired {int(fired.sum())} of {len(fired)} days"
                      + (f"  mostly in {dict(years)}" if len(years) else ""))

        variants = [("none", np.nan, "always_short", pd.Series(-1, index=feats.index))]
        for sig_name in SIGNAL_NAMES:
            for thr in THRESHOLDS:
                for resp in RESPONSES:
                    exposure = exposure_series(signals[sig_name], thr, resp)
                    variants.append((sig_name, thr, resp, exposure))

        for cost_c in COST_VOL_POINTS:
            for sig_name, thr, resp, exposure in variants:
                net = net_payoff(feats, exposure, cost_c)
                summary_rows.append({
                    "market": label, "cost_vol_points": round(cost_c * 100, 1),
                    "signal": sig_name, "threshold": thr, "response": resp,
                    **summarise(net, exposure),
                })
                for year, group in net.groupby(net.index.year):
                    yearly_rows.append({
                        "market": label, "cost_vol_points": round(cost_c * 100, 1),
                        "signal": sig_name, "threshold": thr, "response": resp,
                        "year": int(year),
                        "mean": float(group.mean()),
                        "sum": float(group.sum()),
                        "count": int(group.count()),
                    })

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
            axes[0].plot(signal_out.index, signal_out["ovx_pct"], color="tab:blue")
            axes[0].set_ylabel("OVX (%)")
            axes[0].set_title(f"{label}: OVX level and hedge signals")

            for name, color in zip(SIGNAL_NAMES, ["tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]):
                axes[1].plot(signal_out.index, signals[name], label=name, color=color, linewidth=0.8)
            for thr in THRESHOLDS:
                axes[1].axhline(thr, color="grey", linestyle="--", linewidth=0.8)
            axes[1].set_ylabel("z-score")
            axes[1].legend(loc="upper left", fontsize=7)
            fig.tight_layout()
            fig.savefig(OUT / f"hedge_signal_{price}.png", dpi=150)
            plt.close(fig)
        except ImportError:
            print("  (matplotlib not installed; run 'pip install matplotlib' for the signal chart)")

    summary = pd.DataFrame(summary_rows)
    yearly = pd.DataFrame(yearly_rows)
    summary.to_csv(OUT / "hedge_strategy_results.csv", index=False)
    yearly.to_csv(OUT / "hedge_by_year.csv", index=False)

    print("\nSHORT-VOLATILITY STRATEGY WITH HEDGE OVERLAY -- OVERALL")
    print("(positive mean = strategy made money on average, net of the cost assumption)\n")
    print(summary.round(4).to_string(index=False))

    print("\nCONCENTRATION CHECK (is a profitable result from one year, or broad-based?)")
    for (mkt, sig, thr, resp, cost), g in yearly.groupby(
        ["market", "signal", "threshold", "response", "cost_vol_points"]
    ):
        total = g["sum"].sum()
        if sig == "none" or total <= 0:
            continue
        biggest_year = g.loc[g["sum"].idxmax()]
        print(f"  {mkt} {sig}>{thr} {resp} cost={cost}: total={total:.2f}, "
              f"biggest single year={int(biggest_year['year'])} contributes {biggest_year['sum']:.2f} "
              f"({biggest_year['sum']/total*100:.0f}% of the total)")

    print(f"\nSaved to {OUT.resolve()}")


if __name__ == "__main__":
    main()
    