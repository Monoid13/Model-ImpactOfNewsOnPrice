"""Download the data.

1. The largest US companies (SEC's ticker list is roughly ordered by size).
2. Every earnings 8-K they filed (Form 8-K, item 2.02) with its EDGAR acceptance time.
3. Daily prices since 2004 from Yahoo Finance.

Usage:
    SEC_USER_AGENT="Your Name your@email.com" python src/fetch_data.py --n-firms 500

The SEC asks automated users to identify themselves in the User-Agent header and
to stay under 10 requests per second. Files are cached in data/, so re-running
only downloads what is missing.
"""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
PRICES = DATA / "prices"
SEC_UA = os.environ.get("SEC_USER_AGENT", "student research project contact@example.com")


def get_json(url, user_agent):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to download {url}")


def largest_firms(n):
    data = get_json("https://www.sec.gov/files/company_tickers.json", SEC_UA)
    firms = pd.DataFrame(data.values()).drop_duplicates("cik_str")
    firms = firms[~firms["ticker"].str.contains(r"[-.]")]  # skip share classes like BRK-B
    return firms.head(n)


def earnings_filings(cik, ticker):
    """All 8-Ks with item 2.02 (Results of Operations) for one company."""
    sub = get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", SEC_UA)
    pages = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):  # older filings are on extra pages
        time.sleep(0.15)
        pages.append(get_json(f"https://data.sec.gov/submissions/{f['name']}", SEC_UA))
    rows = []
    for p in pages:
        for form, items, accepted in zip(p["form"], p["items"], p["acceptanceDateTime"]):
            if form == "8-K" and "2.02" in str(items).split(","):
                rows.append({"ticker": ticker, "accepted_utc": accepted})
    return rows


def daily_prices(ticker):
    url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?interval=1d&period1=1072915200&period2={int(time.time())}")
    res = get_json(url, "Mozilla/5.0")["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "date": pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("America/New_York").date,
        "open": q["open"], "close": q["close"],
        "adjclose": res["indicators"]["adjclose"][0]["adjclose"],
        "volume": q["volume"],
    })
    return df.dropna()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-firms", type=int, default=500)
    args = parser.parse_args()
    PRICES.mkdir(parents=True, exist_ok=True)

    firms = largest_firms(args.n_firms)
    firms.to_csv(DATA / "firms.csv", index=False)

    filings_file = DATA / "earnings_8k.csv"
    filings = pd.read_csv(filings_file) if filings_file.exists() else pd.DataFrame(columns=["ticker", "accepted_utc"])
    done = set(filings["ticker"])
    new = []
    for i, f in enumerate(firms.itertuples()):
        if f.ticker not in done:
            new += earnings_filings(int(f.cik_str), f.ticker)
            time.sleep(0.15)
        if i % 50 == 0:
            print(f"filings: {i}/{len(firms)} firms")
    filings = pd.concat([filings, pd.DataFrame(new)]).drop_duplicates()
    filings.to_csv(filings_file, index=False)
    print(f"earnings 8-Ks: {len(filings):,}")

    for i, t in enumerate(firms["ticker"]):
        out = PRICES / f"{t}.csv"
        if not out.exists():
            try:
                daily_prices(t).to_csv(out, index=False)
            except Exception as e:
                print(f"  no prices for {t}: {e}")
            time.sleep(0.3)
        if i % 50 == 0:
            print(f"prices: {i}/{len(firms)} firms")


if __name__ == "__main__":
    main()
