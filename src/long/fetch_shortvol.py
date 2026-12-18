"""FINRA Reg SHO daily short-sale volume (consolidated NMS file) for the universe.

Run:  python src/long/fetch_shortvol.py   -> data/raw/shortvol.csv.gz

Source: https://cdn.finra.org/equity/regsho/daily/CNMSshvolYYYYMMDD.txt (public;
the CDN currently serves files from 2019 on). Columns: date, ticker, short volume,
total volume reported to FINRA trade reporting facilities (off-exchange trades).
Caveat: "short volume" includes market makers' short sales that provide liquidity,
so it is a noisy proxy for directional short selling.
"""

from __future__ import annotations

import io
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def fetch(day: pd.Timestamp, tickers: set) -> pd.DataFrame | None:
    url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day:%Y%m%d}.txt"
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                txt = r.read().decode()
            break
        except Exception:  # noqa: BLE001
            if k == 2:
                return None
            time.sleep(2 * (k + 1))
    d = pd.read_csv(io.StringIO(txt), sep="|")
    d = d[d["Symbol"].isin(tickers)]
    return pd.DataFrame({"date": day.date(), "ticker": d["Symbol"], "short": d["ShortVolume"], "total": d["TotalVolume"]})


def main():
    spy = pd.read_csv(RAW / "daily" / "SPY.csv", parse_dates=["date"])
    days = spy[spy["date"] >= "2018-06-01"]["date"]
    tickers = {f.stem for f in (RAW / "daily").glob("*.csv")} - {"SPY", "_VIX"}
    out, miss = [], 0
    with ThreadPoolExecutor(6) as ex:
        for i, df in enumerate(ex.map(lambda d: fetch(d, tickers), days)):
            if df is None:
                miss += 1
            else:
                out.append(df)
            if i % 250 == 0:
                print(f"{i}/{len(days)} days, missing {miss}", flush=True)
    S = pd.concat(out)
    S.to_csv(RAW / "shortvol.csv.gz", index=False)
    print(f"rows {len(S):,}; days {S['date'].nunique()} ({S['date'].min()}..{S['date'].max()}); missing days {miss}")


if __name__ == "__main__":
    main()
