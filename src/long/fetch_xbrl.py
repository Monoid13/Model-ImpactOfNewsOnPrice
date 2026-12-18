"""Quarterly EPS for all SEC filers from XBRL 'frames' (2009Q1 -> latest).

Run:  python src/long/fetch_xbrl.py      -> data/raw/xbrl_eps.csv

One request per (concept, calendar quarter) returns every company's value.
Frames hold the latest-filed value for each period (so comparatives restated for
splits in later filings are used where available).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from fetch_data import RAW, SEC_UA, get  # noqa: E402


def main():
    rows = []
    for concept in ("EarningsPerShareDiluted", "EarningsPerShareBasic"):
        for year in range(2009, 2027):
            for q in (1, 2, 3, 4):
                url = f"https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/USD-per-shares/CY{year}Q{q}.json"
                time.sleep(0.15)
                try:
                    d = json.loads(get(url, SEC_UA))
                except Exception as e:  # noqa: BLE001  (future quarters / missing frames)
                    print(f"{concept} CY{year}Q{q}: {e}")
                    continue
                for x in d["data"]:
                    rows.append({"concept": concept, "cy": f"{year}Q{q}", "cik": x["cik"], "start": x.get("start"),
                                 "end": x["end"], "val": x["val"], "accn": x["accn"]})
                print(f"{concept} CY{year}Q{q}: {len(d['data'])}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RAW / "xbrl_eps.csv", index=False)
    print("rows:", len(df))


if __name__ == "__main__":
    main()
