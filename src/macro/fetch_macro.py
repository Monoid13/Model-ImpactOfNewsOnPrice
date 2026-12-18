"""Macro announcement calendars: FOMC (federalreserve.gov), Employment Situation and CPI (bls.gov).

Run:  python src/macro/fetch_macro.py   -> data/raw/macro/macro_calendar.csv

FOMC: scheduled meetings; the statement comes on the last day of the meeting
(14:15 ET until 2012, 14:00 ET after). Unscheduled conference calls are flagged.
BLS: release dates parsed from archive file names (empsit_MMDDYYYY / cpi_MMDDYYYY);
both are released at 08:30 ET, before the stock market opens.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "macro"
BLS_UA = "Model-NewsOnHFT research admin@example.com"   # BLS rejects generic clients
FED_UA = "Mozilla/5.0"
MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                       "September", "October", "November", "December"], 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})  # "Jan/Feb", "Oct/Nov" on the recent page
MONTHS["Sept"] = 9


def get(url, ua, cache: Path):
    if cache.exists():
        return cache.read_text(encoding="latin-1")
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=30) as r:
        txt = r.read().decode("latin-1")
    cache.write_text(txt, encoding="latin-1")
    return txt


def fomc_dates() -> list[dict]:
    rows = []
    # historical pages: "<h5>January 26-27 Meeting - 2010" / "<h5>May 9 Conference Call - 2010"
    for y in range(2005, 2021):
        s = get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm", FED_UA, RAW / f"fomc_{y}.htm")
        for mon, days, kind, yr in re.findall(r"<h5[^>]*>([\w/]+)\s+([\d\-/]+(?:\s*-\s*\w+\s+\d+)?)\s+(Meeting|Conference Call|"
                                               r"Unscheduled Meeting)[^-<]*-\s*(\d{4})", s):
            rows.append(_fomc_row(mon.split("/")[-1], days, kind, int(yr)))  # "Jan/Feb 31-1": Feb 1
    # recent page: per-year panels with month + "27-28" / "17-18*" (* = SEP/press conference)
    s = get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", FED_UA, RAW / "fomc_recent.htm")
    for block in re.split(r'<h4><a id="[^"]*">', s)[1:]:
        m = re.match(r"(\d{4}) FOMC Meetings", block)
        if not m or int(m.group(1)) <= 2020:
            continue
        yr = int(m.group(1))
        for mon, days in re.findall(r'fomc-meeting__month[^>]*><strong>([^<]*)</strong>.{0,300}?'
                                    r'fomc-meeting__date[^>]*>([^<]*)<', block, re.S):
            kind = "Unscheduled" if "notation" in days.lower() or "unscheduled" in days.lower() else "Meeting"
            rows.append(_fomc_row(mon.split("/")[-1], days.replace("*", "").strip(), kind, yr))
    out = [r for r in rows if r]
    return out


def _fomc_row(mon, days, kind, yr):
    mon = mon.strip()
    if mon not in MONTHS:
        return None
    d = re.findall(r"\d+", days)
    if not d:
        return None
    last = int(d[-1])
    month = MONTHS[mon]
    # meetings spanning a month end, e.g. "April 30-May 1": last day belongs to the next month
    span = re.search(r"-\s*(\w+)\s+(\d+)", days)
    if span and span.group(1) in MONTHS:
        month = MONTHS[span.group(1)]
    try:
        date = pd.Timestamp(year=yr, month=month, day=last)
    except ValueError:
        date = pd.Timestamp(year=yr, month=month % 12 + 1, day=last)
    return {"date": date.date(), "event": "FOMC" if kind == "Meeting" else "FOMC_unscheduled"}


def bls_dates(series: str, label: str) -> list[dict]:
    s = get(f"https://www.bls.gov/bls/news-release/{series}.htm", BLS_UA, RAW / f"{series}.htm")
    out = []
    for mm, dd, yyyy in re.findall(rf"/news\.release/archives/{series}_(\d\d)(\d\d)(\d{{4}})\.htm", s):
        out.append({"date": pd.Timestamp(int(yyyy), int(mm), int(dd)).date(), "event": label})
    return out


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = fomc_dates() + bls_dates("empsit", "NFP") + bls_dates("cpi", "CPI")
    cal = pd.DataFrame(rows).drop_duplicates().sort_values("date")
    cal = cal[(cal["date"] >= pd.Timestamp("2005-01-01").date()) & (cal["date"] <= pd.Timestamp.today().date())]
    cal.to_csv(RAW / "macro_calendar.csv", index=False)
    print(cal.groupby("event").size().to_string())
    print(cal.groupby([pd.to_datetime(cal["date"]).dt.year, "event"]).size().unstack().fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
