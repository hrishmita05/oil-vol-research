"""
Non-overlapping, episode-based P&L: instead of summing daily payoffs from
overlapping 21-day-forward windows (which counts each realized-vol episode
~21 times and has no real P&L meaning), carve the test period into
non-overlapping 21-trading-day blocks. Each block gets ONE payoff, using
the block's start-day iv_var/rv_fwd (which already measures exactly that
block's forward 21 days). Compares always-short, always-long, and the
momentum+VIX gated strategy on the same basis, and produces an event table
of every block where the signal fired.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import FIRST_TEST_YEAR, build_features, build_inventory_signal, load_daily
from hedge_strategy import build_signals, load_vix

OUT = Path("output")
OUT.mkdir(exist_ok=True)

THRESHOLD = 1.0
BLOCK = 21
COST = 0.02


def make_blocks(feats, fired, exposure_rule):
    rows = []
    n = len(feats)
    pos = 0
    while pos < n:
        end = min(pos + BLOCK, n)
        block_idx = feats.index[pos:end]
        entry = block_idx[0]
        any_fired = bool(fired.loc[entry])
        exposure = exposure_rule(any_fired)
        rv_fwd = feats.loc[entry, "rv_fwd"]
        iv_var = feats.loc[entry, "iv_var"]
        cost_term = 2 * np.sqrt(iv_var) * COST * abs(exposure)
        payoff = exposure * (rv_fwd - iv_var) - cost_term
        rows.append({
            "entry": entry, "exit": block_idx[-1], "n_days": len(block_idx),
            "fired": any_fired, "exposure": exposure, "payoff": payoff,
        })
        pos = end
    return pd.DataFrame(rows)


def report(blocks, label):
    payoffs = blocks["payoff"]
    total = payoffs.sum()
    mean = payoffs.mean()
    t = mean / (payoffs.std(ddof=1) / np.sqrt(len(payoffs))) if len(payoffs) > 1 else np.nan
    cum = payoffs.cumsum()
    drawdown = (cum - cum.cummax()).min()
    worst = payoffs.min()
    skew = payoffs.skew()
    tail = payoffs.sort_values().head(max(1, len(payoffs) // 20))
    es = tail.mean()
    sharpe_like = mean / payoffs.std(ddof=1) * np.sqrt(12) if payoffs.std(ddof=1) > 0 else np.nan
    print(f"{label:<28} n_blocks={len(blocks):>4}  total={total:>8.1f}  mean={mean:>7.3f}  "
          f"t={t:>6.2f}  sharpe~={sharpe_like:>6.2f}  max_dd={drawdown:>7.2f}  "
          f"worst={worst:>7.2f}  skew={skew:>6.2f}  ES(5%)={es:>7.2f}")


def main():
    daily = load_daily()
    inv_z = build_inventory_signal(daily.index)
    vix = load_vix()
    test_start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    for price in ["wti", "brent"]:
        print(f"\n===== {price.upper()} — non-overlapping {BLOCK}-day blocks, cost={COST} =====")
        feats_full = build_features(daily, inv_z, price).dropna()
        signals_full = build_signals(feats_full, daily, price, vix)
        mask = (feats_full.index >= test_start) & signals_full.notna().all(axis=1)
        feats = feats_full.loc[mask]
        signals = signals_full.loc[mask]
        fired = (signals["mom_z"] > THRESHOLD) & (signals["vix_z"] > THRESHOLD)

        always_short = make_blocks(feats, fired, lambda f: -1.0)
        always_long = make_blocks(feats, fired, lambda f: 1.0)
        gated = make_blocks(feats, fired, lambda f: 1.0 if f else -1.0)

        report(always_short, "always_short")
        report(always_long, "always_long")
        report(gated, "gated (momentum+VIX)")

        events = gated[gated["fired"]][["entry", "exit", "payoff"]]
        print(f"\nEvent table ({len(events)} independent episodes, out of {len(gated)} total blocks):")
        print(events.to_string(index=False))

        gated.to_csv(OUT / f"episodes_{price}.csv", index=False)


if __name__ == "__main__":
    main()