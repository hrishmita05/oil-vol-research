"""Full year-by-year table for chosen variants, from the already-saved
output/hedge_by_year.csv -- shows whether a signal wins broadly or only
in one or two outlier years."""
import pandas as pd

VARIANTS = [
    ("WTI", "ovx_level_z", 1.0, "flip", 2.0),
    ("WTI", "mom_z", 1.0, "flip", 0.0),
    ("WTI", "vix_z", 1.5, "flip", 0.0),
    ("Brent", "ovx_level_z", 1.0, "flip", 2.0),
    ("Brent", "mom_z", 1.0, "flip", 0.0),
    ("Brent", "vix_z", 1.5, "flip", 0.0),
]

yearly = pd.read_csv("output/hedge_by_year.csv")

for market, signal, threshold, response, cost in VARIANTS:
    sub = yearly[
        (yearly["market"] == market) & (yearly["signal"] == signal)
        & (yearly["threshold"] == threshold) & (yearly["response"] == response)
        & (yearly["cost_vol_points"] == cost)
    ].sort_values("year")
    print(f"\n{market} {signal}>{threshold} {response} cost={cost}")
    print(sub[["year", "sum", "mean", "count"]].round(2).to_string(index=False))
    print(f"  -> positive in {(sub['sum'] > 0).sum()} of {len(sub)} years")