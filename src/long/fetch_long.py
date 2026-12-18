"""Long-sample data: full EDGAR 8-K history + daily OHLC since 2004.

Run:  python src/long/fetch_long.py --n-firms 1000

Outputs (data/raw/, git-ignored):
    filings_full.csv     all 8-K / 8-K/A with acceptance time + items (all EDGAR pages)
    daily/<TICKER>.csv   date, open, high, low, close, adjclose, volume (2004 ->)
                         plus SPY and ^VIX
Notes: open/close are split-adjusted; adjclose also adjusts for dividends.
The universe is *today's* largest filers (survivorship: see the findings doc).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from fetch_data import RAW, SEC_UA, YF_UA, get, universe  # noqa: E402

DAILY = RAW / "daily"
START = 1072915200  # 2004-01-01


def all_8k(row) -> list[dict]:
    cik = int(row.cik_str)
    time.sleep(0.12)
    sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", SEC_UA))
    blocks = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        time.sleep(0.12)
        blocks.append(json.loads(get(f"https://data.sec.gov/submissions/{f['name']}", SEC_UA)))
    out = []
    for r in blocks:
        for i, form in enumerate(r["form"]):
            if form not in ("8-K", "8-K/A"):
                continue
            acc = r["accessionNumber"][i].replace("-", "")
            out.append({
                "ticker": row.ticker, "cik": cik, "form": form,
                "accepted_utc": r["acceptanceDateTime"][i], "filing_date": r["filingDate"][i],
                "items": r["items"][i],
                "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{r['primaryDocument'][i]}",
            })
    return out


def daily(ticker: str) -> str:
    f = DAILY / f"{ticker.replace('^', '_')}.csv"
    if f.exists():
        return f"{ticker}: cached"
    url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d"
           f"&period1={START}&period2={int(time.time())}")
    for k in range(4):
        try:
            j = json.loads(get(url, YF_UA))["chart"]["result"][0]
            break
        except Exception as e:  # noqa: BLE001
            if k == 3:
                return f"{ticker}: failed ({e})"
            time.sleep(5 * (k + 1))
    if "timestamp" not in j:
        return f"{ticker}: no data"
    q = j["indicators"]["quote"][0]
    df = pd.DataFrame({
        "date": pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").date,
        "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
        "adjclose": j["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"]),
        "volume": q["volume"],
    }).dropna(subset=["open", "close"])
    df.to_csv(f, index=False)
    time.sleep(0.3)
    return f"{ticker}: {len(df)} days"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-firms", type=int, default=1000)
    args = ap.parse_args()
    DAILY.mkdir(parents=True, exist_ok=True)
    uni = universe(args.n_firms)

    out = RAW / "filings_full.csv"
    if not out.exists():
        rows = []
        with ThreadPoolExecutor(4) as ex:
            for i, res in enumerate(ex.map(all_8k, uni.itertuples(index=False))):
                rows.extend(res)
                if i % 100 == 0:
                    print(f"filings: {i} firms, {len(rows)} 8-Ks", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"8-K filings (full history): {len(rows)}", flush=True)

    tickers = list(uni["ticker"]) + ["SPY", "^VIX"]
    with ThreadPoolExecutor(3) as ex:
        for i, msg in enumerate(ex.map(daily, tickers)):
            if i % 100 == 0 or "failed" in msg:
                print(msg, flush=True)


if __name__ == "__main__":
    main()
