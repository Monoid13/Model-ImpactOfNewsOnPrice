"""Fetch real data: SEC 8-K filings (acceptance timestamps) + intraday bars.

Usage:  python src/real/fetch_data.py --n-firms 300

Outputs (data/raw/, git-ignored):
    filings.csv                one row per 8-K / 8-K/A: ticker, accepted_utc, items, url
    bars_1m/<TICKER>.csv       1-minute bars, last ~30 days (Yahoo limit)
    bars_5m/<TICKER>.csv       5-minute bars, last ~60 days (Yahoo limit)

Notes
- SEC asks for a descriptive User-Agent and <= 10 requests/s.
- EDGAR "acceptanceDateTime" is UTC (verified: Apple's Q4 earnings 8-K is
  accepted at 21:30Z = 16:30 ET, its usual after-close release time).
- Yahoo intraday data is free but unofficial; treat as a research convenience.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SEC_UA = "Model-NewsOnHFT research admin@example.com"
YF_UA = "Mozilla/5.0"


def get(url: str, ua: str, retries: int = 5) -> bytes:
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(2**k + 0.5)
    raise RuntimeError("unreachable")


# ------------------------------------------------------------------ SEC
def universe(n: int) -> pd.DataFrame:
    path = RAW / "company_tickers.json"
    if not path.exists():
        path.write_bytes(get("https://www.sec.gov/files/company_tickers.json", SEC_UA))
    d = pd.DataFrame(json.loads(path.read_text()).values())
    # SEC's file is ordered roughly by market cap; drop share-class duplicates.
    d = d.drop_duplicates("cik_str")
    d = d[~d["ticker"].str.contains(r"[-.]")]
    return d.head(n).reset_index(drop=True)


def filings_for(row) -> list[dict]:
    cik = int(row.cik_str)
    url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    time.sleep(0.15)
    r = json.loads(get(url, SEC_UA))["filings"]["recent"]
    out = []
    for i, form in enumerate(r["form"]):
        if form not in ("8-K", "8-K/A"):
            continue
        acc = r["accessionNumber"][i].replace("-", "")
        out.append(
            {
                "ticker": row.ticker,
                "cik": cik,
                "form": form,
                "accepted_utc": r["acceptanceDateTime"][i],
                "items": r["items"][i],
                "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{r['primaryDocument'][i]}",
            }
        )
    return out


# ------------------------------------------------------------------ Yahoo
def yahoo_bars(ticker: str, interval: str, start: int, end: int) -> pd.DataFrame:
    url = (
        f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?interval={interval}&period1={start}&period2={end}&includePrePost=false"
    )
    j = json.loads(get(url, YF_UA))["chart"]["result"][0]
    if "timestamp" not in j:
        return pd.DataFrame()
    q = j["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime(j["timestamp"], unit="s", utc=True),
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
            "volume": q["volume"],
        }
    )
    return df.dropna(subset=["close"])


def fetch_ticker_bars(ticker: str) -> str:
    now = int(time.time())
    out = []
    for interval, days, chunk in (("1m", 29, 7), ("5m", 59, 59)):
        d = RAW / f"bars_{interval}"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{ticker}.csv"
        if f.exists():
            continue
        frames = []
        start = now - days * 86400
        while start < now:
            end = min(start + chunk * 86400, now)
            try:
                frames.append(yahoo_bars(ticker, interval, start, end))
            except Exception as e:  # noqa: BLE001
                return f"{ticker}: {interval} failed ({e})"
            start = end
            time.sleep(0.3)
        frames = [x for x in frames if len(x)]
        if not frames:
            return f"{ticker}: {interval} no data"
        df = pd.concat(frames).drop_duplicates("ts").sort_values("ts")
        df.to_csv(f, index=False)
        out.append(f"{interval}:{len(df)}")
    return f"{ticker}: " + " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-firms", type=int, default=300)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    uni = universe(args.n_firms)
    print(f"universe: {len(uni)} firms")

    rows = []
    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(filings_for, uni.itertuples(index=False)):
            rows.extend(res)
    fil = pd.DataFrame(rows)
    fil.to_csv(RAW / "filings.csv", index=False)
    print(f"8-K filings: {len(fil)}")

    tickers = list(uni["ticker"]) + ["SPY"]
    with ThreadPoolExecutor(3) as ex:
        for i, msg in enumerate(ex.map(fetch_ticker_bars, tickers)):
            if i % 25 == 0 or "failed" in msg:
                print(msg, flush=True)


if __name__ == "__main__":
    main()
