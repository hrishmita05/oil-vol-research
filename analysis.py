"""
Step 3 of 3: build the daily dataset and run the tests.

Reads:  data/raw/fred_daily.csv, data/raw/eia_weekly.csv
Writes: output/*.csv and prints the results.

Specification (corrected, fixed before the run):
  - Forecast models predict log(next-month variance) using logs of the variance inputs.
    Forecasts are converted back to variance with a smearing factor, so they are positive.
  - The earlier linear-variance results are kept in output_linear_v1 as a record of the flaw.
  - GARCH(1,1) benchmark, parameters refitted each year, forecasts updated daily.

Tests:
  - Accuracy: MSE and QLIKE, Diebold-Mariano against OVX alone, excluding 2020 and 2026,
    and by sub-period (split at 1 January 2020, fixed in advance).
  - Payoff: gross and net of assumed costs, with Newey-West t-statistics.

Requires: pip install arch
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

RAW = Path("data/raw")
OUT = Path("output")
OUT.mkdir(exist_ok=True)

START = "2007-01-01"
WEEK = 5                    # trading days in the "past week" window
WINDOW = 21                 # trading days in the "past month" window and the forecast horizon
FIRST_TEST_YEAR = 2016      # first year we make out-of-sample forecasts for
REFIT_EVERY = 1             # refit every N trading days (1 = every day)
MIN_ROWS = 200              # minimum number of rows before we trust a statistic
INV_SCALE_WEEKS = 52        # weeks of history used to scale inventory surprises
LOG_FLOOR = 1e-6            # variance inputs and outcomes are floored here before taking logs
QLIKE_FLOOR = 1e-4          # forecasts and outcomes are floored here before QLIKE
COST_VOL_POINTS = [0.0, 0.01, 0.02, 0.05]   # 0, 1, 2 and 5 volatility points per trade
BENCHMARK = "ovx_only"
PERIOD_SPLIT = pd.Timestamp("2020-01-01")   # fixed in advance
ACCURACY_PERIODS = {"2016-2019": (2016, 2019), "2020-2026": (2020, 9999)}

LOG_VARIABLES = {"rv_day", "rv_week", "rv_month", "iv_var"}

MODELS = {
    "ovx_only": ["iv_var"],
    "past_month_only": ["rv_month"],
    "har": ["rv_day", "rv_week", "rv_month"],
    "har_plus_ovx": ["rv_day", "rv_week", "rv_month", "iv_var"],
    "har_ovx_inventory": ["rv_day", "rv_week", "rv_month", "iv_var", "inv_abs_z"],
    "har_ovx_inventory_season": [
        "rv_day", "rv_week", "rv_month", "iv_var", "inv_abs_z", "month_sin", "month_cos",
    ],
}


def load_daily():
    df = pd.read_csv(RAW / "fred_daily.csv", index_col="date", parse_dates=["date"])
    df = df.loc[START:, ["wti", "brent", "ovx"]].dropna()
    return df


def build_inventory_signal(daily_index):
    """Daily inventory-surprise z-score, known from the day after EIA publishes."""
    eia = pd.read_csv(RAW / "eia_weekly.csv", index_col="period", parse_dates=["period"])
    stocks = eia["us_crude_stocks_excl_spr"].dropna().sort_index()

    weekly_change = stocks.diff()
    # "Expected" change = average of the previous 4 weekly changes.
    expected_change = weekly_change.shift(1).rolling(4, min_periods=4).mean()
    surprise = weekly_change - expected_change

    # Scale by past surprises only (shift(1) keeps this week out of its own scale).
    scale = surprise.expanding(min_periods=INV_SCALE_WEEKS).std().shift(1)
    z = (surprise / scale).dropna()

    # EIA's week ends on a Friday (the index). It publishes the following Wednesday.
    # We treat the signal as usable from Thursday (Friday + 6 days).
    z.index = z.index + pd.Timedelta(days=6)

    combined_index = z.index.union(daily_index)
    daily_z = z.reindex(combined_index).sort_index().ffill().reindex(daily_index)
    return daily_z.rename("inv_z")


def build_features(daily, inv_z, price):
    p = daily[price]
    ret = p.pct_change()
    # Zero or negative prices break return maths (WTI went negative in April 2020),
    # so returns touching those days are removed.
    bad = (p <= 0) | (p.shift(1) <= 0)
    ret = ret.mask(bad)
    sq = ret ** 2

    out = pd.DataFrame(index=daily.index)
    # HAR inputs: annualised realised variance over the past day, week and month.
    out["rv_day"] = sq * 252
    out["rv_week"] = sq.rolling(WEEK, min_periods=WEEK).mean() * 252
    out["rv_month"] = sq.rolling(WINDOW, min_periods=WINDOW).mean() * 252
    # Target: annualised realised variance over the NEXT month.
    out["rv_fwd"] = sq.rolling(WINDOW, min_periods=WINDOW).mean().shift(-WINDOW) * 252
    # OVX is quoted in percent. Use yesterday's value to avoid look-ahead.
    out["iv_var"] = (daily["ovx"].shift(1) / 100) ** 2
    out["inv_abs_z"] = inv_z.abs()
    # Calendar (seasonal) features. The month is known in advance, so no look-ahead.
    month = daily.index.month.to_numpy()
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    return out


def training_rows(feats, cutoff):
    """Rows usable for training when forecasting from `cutoff` onwards.

    A row's target (next month's realised variance) is only known WINDOW days
    later, so the last WINDOW rows before the cutoff are dropped to avoid
    using information from the forecast period.
    """
    before = feats[feats.index < cutoff]
    return before.iloc[:-WINDOW]


def log_design(frame, cols):
    """Design matrix: logs of the variance inputs (floored), other inputs unchanged."""
    X = pd.DataFrame(index=frame.index)
    for c in cols:
        values = frame[c].to_numpy(dtype=float)
        if c in LOG_VARIABLES:
            X[c] = np.log(np.maximum(values, LOG_FLOOR))
        else:
            X[c] = values
    return X


def refit_forecasts(feats, cols):
    """Log-variance model, refitted before each forecast day using only data known that day.

    Predicts log(next-month variance). Forecasts are converted back to variance with a
    smearing factor (mean of exp(residuals) on the training data), so they are always
    positive and are compared on the original variance scale."""
    test_days = feats.index[feats.index >= pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")]
    preds = []
    params = None
    smear = 1.0
    for i, day in enumerate(test_days):
        if params is None or i % REFIT_EVERY == 0:
            train = training_rows(feats, day)
            X_train = sm.add_constant(log_design(train, cols), has_constant="add")
            y_train = np.log(np.maximum(train["rv_fwd"].to_numpy(dtype=float), LOG_FLOOR))
            fit = sm.OLS(y_train, X_train.to_numpy()).fit()
            params = fit.params
            smear = float(np.mean(np.exp(fit.resid)))
        x_day = np.concatenate(
            ([1.0], log_design(feats.loc[[day]], cols).to_numpy(dtype=float).ravel())
        )
        preds.append(float(np.exp(x_day @ params) * smear))

    pred = pd.Series(preds, index=test_days, name="pred")
    actual = feats.loc[test_days, "rv_fwd"].rename("actual")
    return pd.concat([actual, pred], axis=1)


def garch_forecasts(daily, feats, price):
    """GARCH(1,1) benchmark. Parameters are refitted each year on data before that year.
    Forecasts are updated every day using the latest return and the fixed parameters.
    If the fitted model is effectively non-stationary (alpha + beta at or near 1),
    the long-run variance is replaced by the sample variance, and the year is reported."""
    from arch import arch_model

    p = daily[price]
    ret = p.pct_change()
    bad = (p <= 0) | (p.shift(1) <= 0)
    r = (ret.mask(bad) * 100).dropna()   # returns in percent, as arch expects

    test_days = feats.index[feats.index >= pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")]
    preds = {}
    for year in sorted(set(test_days.year)):
        cutoff = pd.Timestamp(f"{year}-01-01")
        train = r[r.index < cutoff]
        res = arch_model(train, mean="Zero", vol="GARCH", p=1, q=1).fit(disp="off")
        omega = float(res.params["omega"])
        alpha = float(res.params["alpha[1]"])
        beta = float(res.params["beta[1]"])
        phi = alpha + beta
        sample_var = float(train.var())

        if phi >= 0.999:
            print(f"    note: GARCH fit for {year} is near unit root (alpha + beta = {phi:.4f}); "
                  "using sample variance as long-run variance")
            long_run = sample_var
            phi = 0.999
        else:
            long_run = omega / (1 - phi)

        s2 = sample_var   # variance for the first day in the sample
        for day_t, r_t in r.items():
            var_next = omega + alpha * r_t ** 2 + beta * s2   # variance for tomorrow
            if day_t.year == year and day_t in test_days:
                # Average variance over the next WINDOW days, annualised to decimal variance.
                avg_var = long_run + (var_next - long_run) * (1 - phi ** WINDOW) / ((1 - phi) * WINDOW)
                preds[day_t] = avg_var * 252 / 1e4
            s2 = var_next

    pred = pd.Series(preds).sort_index().rename("pred")
    actual = feats.loc[pred.index, "rv_fwd"].rename("actual")
    return pd.concat([actual, pred], axis=1)


def qlike(actual, pred):
    """QLIKE loss for variance forecasts. Lower is better."""
    f = np.maximum(np.asarray(pred, dtype=float), QLIKE_FLOOR)
    a = np.maximum(np.asarray(actual, dtype=float), QLIKE_FLOOR)
    ratio = a / f
    return ratio - np.log(ratio) - 1


def mse_of(df):
    return float(((df["actual"] - df["pred"]) ** 2).mean())


def dm_test(loss_a, loss_b):
    """Diebold-Mariano test on the loss difference (a minus b).
    Positive statistic = model a has the higher loss (worse than b)."""
    d = pd.Series(np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)).dropna()
    if len(d) < MIN_ROWS or d.std() == 0:
        return np.nan, np.nan
    fit = sm.OLS(d.values, np.ones(len(d))).fit(
        cov_type="HAC", cov_kwds={"maxlags": WINDOW - 1}
    )
    return float(fit.tvalues[0]), float(fit.pvalues[0])


def inventory_t_stat(feats):
    """In-sample t-stat for the inventory signal, using all data. Descriptive only."""
    cols = MODELS["har_ovx_inventory"]
    X = sm.add_constant(log_design(feats, cols), has_constant="add")
    y = np.log(np.maximum(feats["rv_fwd"].to_numpy(dtype=float), LOG_FLOOR))
    fit = sm.OLS(y, X.to_numpy()).fit(cov_type="HAC", cov_kwds={"maxlags": WINDOW})
    names = list(X.columns)
    return float(fit.tvalues[names.index("inv_abs_z")])


def newey_west_mean(x):
    x = pd.Series(x).dropna()
    if len(x) < MIN_ROWS:
        return np.nan, np.nan, len(x)
    fit = sm.OLS(x.values, np.ones(len(x))).fit(
        cov_type="HAC", cov_kwds={"maxlags": WINDOW}
    )
    return float(fit.params[0]), float(fit.tvalues[0]), len(x)


def summarise(label, name, fc, bench, feats):
    yr = fc.index.year
    ex2020 = fc[yr != 2020]
    ex2020_2026 = fc[(yr != 2020) & (yr != 2026)]

    err = fc["actual"] - fc["pred"]
    bench_err = bench["actual"] - bench["pred"]
    loss = qlike(fc["actual"], fc["pred"])
    bench_loss = qlike(bench["actual"], bench["pred"])

    dm_mse_stat, dm_mse_p = dm_test(err ** 2, bench_err ** 2)
    dm_q_stat, dm_q_p = dm_test(loss, bench_loss)

    return {
        "market": label,
        "model": name,
        "n_days": int(len(fc)),
        "mse_all": mse_of(fc),
        "mse_ex2020": mse_of(ex2020),
        "mse_ex2020_2026": mse_of(ex2020_2026),
        "qlike_all": float(np.mean(loss)),
        "dm_mse_vs_ovx": dm_mse_stat,
        "dm_mse_p": dm_mse_p,
        "dm_qlike_vs_ovx": dm_q_stat,
        "dm_qlike_p": dm_q_p,
        "negative_forecasts": int((fc["pred"] <= 0).sum()),
        "inventory_t_stat_in_sample": inventory_t_stat(feats) if name == "har_ovx_inventory" else np.nan,
    }


def payoff_table(feats, label):
    """Long-volatility payoff: realised variance over the next month minus OVX variance,
    less an assumed cost of entering the trade. The 0-cost row is the gross result.

    Cost in variance units is approximately 2 x vol x (cost in vol points)."""
    n = len(feats)
    payoff = (feats["rv_fwd"] - feats["iv_var"]).to_numpy(dtype=float)
    sigma = np.sqrt(feats["iv_var"].to_numpy(dtype=float))

    subsets = {
        "all_days": np.ones(n, dtype=bool),
        "past_month_above_ovx": ((feats["rv_month"] - feats["iv_var"]) > 0).to_numpy(),
        "big_inventory_surprise": (feats["inv_abs_z"] > 1.0).to_numpy(),
    }
    periods = {
        "full_sample": np.ones(n, dtype=bool),
        "pre_2020": np.asarray(feats.index < PERIOD_SPLIT),
        "post_2020": np.asarray(feats.index >= PERIOD_SPLIT),
    }

    rows = []
    for c in COST_VOL_POINTS:
        net = payoff - 2 * sigma * c
        for pname, pmask in periods.items():
            for sname, smask in subsets.items():
                mask = smask & pmask
                mean, t, count = newey_west_mean(net[mask])
                rows.append({
                    "market": label,
                    "period": pname,
                    "subset": sname,
                    "cost_vol_points": round(c * 100, 1),
                    "n_days": count,
                    "mean_net_payoff": mean,
                    "t_stat_nw": t,
                })
    return pd.DataFrame(rows)


def main():
    daily = load_daily()
    inv_z = build_inventory_signal(daily.index)

    summaries = []
    yearly = []
    period_acc = []
    payoffs = []
    for price, label in [("wti", "WTI"), ("brent", "Brent")]:
        feats = build_features(daily, inv_z, price).dropna()
        feats.to_csv(OUT / f"features_{price}.csv")
        print(f"\n{label}: {len(feats)} usable days, "
              f"{feats.index.min().date()} to {feats.index.max().date()}")

        forecasts = {}
        for name, cols in MODELS.items():
            print(f"  fitting {name} ...")
            forecasts[name] = refit_forecasts(feats, cols)
        print("  fitting garch_11 ...")
        forecasts["garch_11"] = garch_forecasts(daily, feats, price)

        bench = forecasts[BENCHMARK]
        wide = pd.DataFrame({"actual": bench["actual"]})
        for name, fc in forecasts.items():
            wide[name] = fc["pred"]
            summaries.append(summarise(label, name, fc, bench, feats))

            err2 = (fc["actual"] - fc["pred"]) ** 2
            for year, value in err2.groupby(fc.index.year).mean().items():
                yearly.append({"market": label, "model": name, "year": int(year), "mse": float(value)})

            for pname, (a, b) in ACCURACY_PERIODS.items():
                sub = fc[(fc.index.year >= a) & (fc.index.year <= b)]
                period_acc.append({
                    "market": label,
                    "model": name,
                    "period": pname,
                    "n_days": int(len(sub)),
                    "mse": mse_of(sub),
                    "qlike": float(np.mean(qlike(sub["actual"], sub["pred"]))),
                })
        wide.to_csv(OUT / f"forecasts_{price}.csv")
        payoffs.append(payoff_table(feats, label))

    summary = pd.DataFrame(summaries)
    yearly_df = pd.DataFrame(yearly)
    period_df = pd.DataFrame(period_acc)
    pay = pd.concat(payoffs, ignore_index=True)

    summary.to_csv(OUT / "model_summary.csv", index=False)
    yearly_df.to_csv(OUT / "model_by_year.csv", index=False)
    period_df.to_csv(OUT / "period_accuracy.csv", index=False)
    pay.to_csv(OUT / "payoff_results.csv", index=False)

    print("\nMODEL SUMMARY (corrected log-variance specification; lower error is better;"
          " DM positive = worse than OVX alone):")
    print(summary.round(4).to_string(index=False))
    print("\nACCURACY BY SUB-PERIOD (split fixed at 1 January 2020):")
    print(period_df.round(4).to_string(index=False))
    print("\nPAYOFF at 0 and 2 volatility points of cost:")
    print(pay[pay["cost_vol_points"].isin([0.0, 2.0])].round(4).to_string(index=False))
    print(f"\nFull payoff table saved to {(OUT / 'payoff_results.csv').resolve()}")
    print(f"Saved to {OUT.resolve()}")


if __name__ == "__main__":
    main()