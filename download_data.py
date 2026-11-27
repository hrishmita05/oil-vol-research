"""

Saves:
  data/raw/fred_daily.csv  WTI spot, Brent spot, OVX (daily)
  data/raw/eia_weekly.csv  US crude stocks and Cushing stocks (weekly)

Needs an EIA API key in the environment variable EIA_API_KEY.
"""
import os
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

RAW = Path("data/raw")
TIMEOUT = 60
START = "2007-01-01"

FRED_SERIES = {
    "wti": "DCOILWTICO",
    "brent": "DCOILBRENTEU",
    "ovx": "OVXCLS",
    "vix": "VIXCLS",
}

EIA_SERIES = {
    "us_crude_stocks_excl_spr": "WCESTUS1",
    "cushing_crude_stocks": "W_EPC0_SAX_YCUOK_MBBL",
}

def fetch_ai_gpr():
    """Daily AI-based Geopolitical Risk Index (Iacoviello), including an
    oil-specific sub-index (GPR_OIL) and regional breakdowns."""
    url = "https://www.matteoiacoviello.com/ai_gpr_files/ai_gpr_data_daily.csv"
    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").loc[START:] 


def fetch_fred(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text), na_values=["."])
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    series = df.dropna(subset=["value"]).set_index("date")["value"]
    return series.loc[START:]


def fetch_eia(series_id, api_key):
    url = "https://api.eia.gov/v2/petroleum/stoc/wstk/data/"
    params = {
        "api_key": api_key,
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": series_id,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "offset": 0,
        "length": 5000,
    }
    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if "response" not in payload:
        raise RuntimeError(f"EIA error for {series_id}: {payload}")
    rows = payload["response"]["data"]
    if not rows:
        raise RuntimeError(f"EIA returned no rows for {series_id}")
    df = pd.DataFrame(rows)
    df["period"] = pd.to_datetime(df["period"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    series = df.dropna(subset=["value"]).set_index("period")["value"]
    return series.sort_index()


def main():
    api_key = os.environ.get("EIA_API_KEY", "").strip()
    if not api_key:
        print("EIA_API_KEY is not set.")
        print("Set it in this terminal first (see Step 1), then run this file again.")
        sys.exit(1)

    RAW.mkdir(parents=True, exist_ok=True)

    print("Downloading FRED data (WTI, Brent, OVX)...")
    fred = {name: fetch_fred(sid) for name, sid in FRED_SERIES.items()}
    daily = pd.concat(list(fred.values()), axis=1, keys=list(fred.keys()))
    daily.index.name = "date"
    daily.to_csv(RAW / "fred_daily.csv")
    print(f"  saved {len(daily)} daily rows, "
          f"{daily.index.min().date()} to {daily.index.max().date()}")

    print("Downloading EIA weekly crude stocks...")
    eia = {name: fetch_eia(sid, api_key) for name, sid in EIA_SERIES.items()}
    weekly = pd.concat(list(eia.values()), axis=1, keys=list(eia.keys()))
    weekly.index.name = "period"
    weekly.to_csv(RAW / "eia_weekly.csv")
    print(f"  saved {len(weekly)} weekly rows, "
          f"{weekly.index.min().date()} to {weekly.index.max().date()}")

    print("Downloading AI-GPR geopolitical risk index (oil-specific sub-index included)...")
    gpr = fetch_ai_gpr()
    gpr.to_csv(RAW / "ai_gpr_daily.csv")
    print(f"  saved {len(gpr)} daily rows, {gpr.index.min().date()} to {gpr.index.max().date()}")

    print("\nDone. Next, run analysis.py.")


if __name__ == "__main__":
    main()