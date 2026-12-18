"""Macro news and stock prices: FOMC, jobs (NFP) and CPI announcements, 2005/2008-2026.

Run after fetch_macro.py and src/long/fetch_long.py:   python src/macro/macro_study.py

M1 Market reaction (SPY): mean return and volatility on announcement days vs other
   days. NFP and CPI come out at 08:30 ET, so their news is in the opening gap;
   the FOMC statement comes at ~14:00 ET, inside the session.
   Savor & Wilson (2013): most of the equity premium is earned on announcement days.
M2 Beta pays only on announcement days (Savor & Wilson 2014): each day, regress
   firms' returns on their pre-estimated market beta (rolling 252 days). The slope
   should be positive on announcement days and ~zero or negative otherwise.
M3 Pre-FOMC drift (Lucca & Moench 2015), with hourly SPY bars (last ~2 years):
   return from the previous close to 13:30 ET on FOMC days vs other days.
M4 Distraction: earnings whose reaction day coincides with a macro release. Weaker
   immediate response / more delayed response? (Hirshleifer, Lim & Teoh 2009 style)
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "real"))
from event_study import fmt_coef, ols_cluster  # noqa: E402

RAW, OUT, DAILY = ROOT / "data" / "raw", ROOT / "results", ROOT / "data" / "raw" / "daily"
PERIODS = ((2005, 2009), (2010, 2014), (2015, 2019), (2020, 2026))


def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), len(x)


def main():
    np.seterr(divide="ignore", invalid="ignore")
    cal = pd.read_csv(RAW / "macro" / "macro_calendar.csv", parse_dates=["date"])
    spy = pd.read_csv(DAILY / "SPY.csv", parse_dates=["date"]).set_index("date")
    spy = spy[spy.index >= "2005-01-01"]
    fac = spy["adjclose"] / spy["close"]
    o, c = spy["open"] * fac, spy["adjclose"]
    S = pd.DataFrame({"cc": np.log(c).diff(), "gap": np.log(o / c.shift(1)), "intra": np.log(c / o)})
    days = {e: set(cal[cal.event == e]["date"]) for e in ("FOMC", "NFP", "CPI", "FOMC_unscheduled")}
    S["type"] = "none"
    for e in ("CPI", "NFP", "FOMC"):  # FOMC wins if two coincide
        S.loc[S.index.isin(days[e]), "type"] = e
    S.loc[S.index.isin(days["FOMC_unscheduled"]), "type"] = "FOMC_unscheduled"
    S["ann"] = S["type"].isin(["FOMC", "NFP", "CPI"])
    S = S.dropna()
    L = [f"SPY daily {S.index.min().date()}..{S.index.max().date()}: FOMC days {int((S.type == 'FOMC').sum())}, "
         f"NFP {int((S.type == 'NFP').sum())}, CPI {int((S.type == 'CPI').sum())}, other {int((S.type == 'none').sum())}"]

    L.append("\n## M1. SPY on announcement days vs other days (bps; t from a two-sample difference)")
    L.append(f"  {'type':6s} {'n':>5s} {'mean cc':>9s} {'mean gap':>9s} {'mean o->c':>10s} {'|cc|':>6s} {'|gap|':>6s}   diff vs none (cc)")
    base = S[S.type == "none"]
    for t in ("FOMC", "NFP", "CPI", "none"):
        d = S[S.type == t]
        diff = d["cc"].mean() - base["cc"].mean()
        se = np.sqrt(d["cc"].var() / len(d) + base["cc"].var() / len(base))
        L.append(f"  {t:6s} {len(d):5d} {d.cc.mean() * 1e4:+9.1f} {d.gap.mean() * 1e4:+9.1f} {d.intra.mean() * 1e4:+10.1f} "
                 f"{d.cc.abs().mean() * 1e4:6.0f} {d.gap.abs().mean() * 1e4:6.0f}   "
                 + (f"{diff * 1e4:+.1f} (t={diff / se:+.2f})" if t != "none" else ""))
    L.append("  By period, mean SPY return on announcement days (FOMC+NFP+CPI) vs other days (bps):")
    for a, b in PERIODS:
        d = S[(S.index.year >= a) & (S.index.year <= b)]
        x, y = d[d.ann]["cc"], d[d.type == "none"]["cc"]
        se = np.sqrt(x.var() / len(x) + y.var() / len(y))
        L.append(f"    {a}-{b}: ann {x.mean() * 1e4:+6.1f} (n={len(x)})  none {y.mean() * 1e4:+5.1f}  "
                 f"diff t={(x.mean() - y.mean()) / se:+.2f}")
    L.append("  FOMC days only, by period (bps):")
    for a, b in PERIODS:
        d = S[(S.index.year >= a) & (S.index.year <= b)]
        x, y = d[d.type == "FOMC"], d[d.type == "none"]
        se = np.sqrt(x["cc"].var() / len(x) + y["cc"].var() / len(y))
        L.append(f"    {a}-{b}: FOMC cc {x.cc.mean() * 1e4:+6.1f} (gap {x.gap.mean() * 1e4:+5.1f}, o->c {x.intra.mean() * 1e4:+5.1f}) "
                 f"vs none {y.cc.mean() * 1e4:+5.1f}; diff t={(x.cc.mean() - y.cc.mean()) / se:+.2f}  n={len(x)}")
    L.append("  (No NFP/CPI dates before 2008: the BLS archive used starts in 2008.)")

    # ---------------- M2 beta pricing on announcement vs other days
    R = {}
    for f in sorted(DAILY.glob("*.csv")):
        if f.stem in ("SPY", "_VIX"):
            continue
        d = pd.read_csv(f, parse_dates=["date"], usecols=["date", "adjclose"]).drop_duplicates("date").set_index("date")
        R[f.stem] = np.log(d["adjclose"].where(d["adjclose"] > 0)).diff()
    R = pd.DataFrame(R).reindex(S.index.union(pd.DatetimeIndex([]))).loc[S.index.min():]
    R = R.where(R.abs() < 0.5)
    m = np.log(spy["adjclose"]).diff().reindex(R.index)
    xy = R.mul(m, axis=0)
    w = 252
    mean_x = m.rolling(w, min_periods=126).mean()
    beta = (xy.rolling(w, min_periods=126).mean() - R.rolling(w, min_periods=126).mean().mul(mean_x, axis=0)) \
        .div(m.rolling(w, min_periods=126).var(ddof=0), axis=0).shift(1)  # known before the day
    beta = beta.clip(-1, 4)
    slopes = []
    for dt in R.index:
        y, x = R.loc[dt], beta.loc[dt]
        ok = y.notna() & x.notna()
        if ok.sum() < 100:
            continue
        X = np.column_stack([np.ones(ok.sum()), x[ok]])
        b = np.linalg.lstsq(X, y[ok], rcond=None)[0]
        slopes.append((dt, b[1]))
    sl = pd.DataFrame(slopes, columns=["date", "slope"]).set_index("date")
    sl = sl.join(S[["type", "ann"]], how="inner")
    sl["slope_bps"] = sl["slope"] * 1e4
    L.append("\n## M2. Price of market beta by day type (daily cross-sectional slope of return on beta; bps per unit beta)")
    for lab, d in (("announcement days", sl[sl.ann]), ("FOMC", sl[sl.type == "FOMC"]), ("NFP", sl[sl.type == "NFP"]),
                   ("CPI", sl[sl.type == "CPI"]), ("other days", sl[sl.type == "none"])):
        t, n = tstat(d["slope_bps"])
        L.append(f"  {lab:18s} mean slope {d['slope_bps'].mean():+6.1f} bps (t={t:+.2f}, days={n})")
    for a, b in PERIODS:
        d = sl[(sl.index.year >= a) & (sl.index.year <= b)]
        tf, nf = tstat(d[d.type == "FOMC"]["slope_bps"])
        L.append(f"    {a}-{b}: FOMC-day beta slope {d[d.type == 'FOMC']['slope_bps'].mean():+6.1f} (t={tf:+.1f}, n={nf})")
    for a, b in PERIODS:
        d = sl[(sl.index.year >= a) & (sl.index.year <= b)]
        ta, _ = tstat(d[d.ann]["slope_bps"])
        tn, _ = tstat(d[d.type == "none"]["slope_bps"])
        L.append(f"    {a}-{b}: ann {d[d.ann]['slope_bps'].mean():+6.1f} (t={ta:+.1f})   other {d[d.type == 'none']['slope_bps'].mean():+5.1f} (t={tn:+.1f})")
    # beta decile portfolios
    dec_rows = []
    for dt in sl.index:
        x, y = beta.loc[dt], R.loc[dt]
        ok = x.notna() & y.notna()
        q = pd.qcut(x[ok].rank(method="first"), 10, labels=False)
        dec_rows.append(y[ok].groupby(q).mean().rename(dt))
    Dq = pd.DataFrame(dec_rows).join(S[["ann", "type"]])
    tab = pd.DataFrame({"announcement days": Dq[Dq.ann][list(range(10))].mean() * 1e4,
                        "other days": Dq[Dq.type == "none"][list(range(10))].mean() * 1e4}).round(1)
    tab.index = [f"beta D{i + 1}" for i in range(10)]
    L.append("  Mean daily return by beta decile (bps):")
    L.append(tab.T.to_string())

    # ---------------- M3 pre-FOMC drift (hourly, ~2 years)
    L.append("\n## M3. Pre-FOMC drift with hourly SPY bars (previous close -> 13:30 ET on the meeting's last day)")
    try:
        url = "https://query2.finance.yahoo.com/v8/finance/chart/SPY?interval=60m&range=730d"
        j = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                                              timeout=30).read())["chart"]["result"][0]
        q = j["indicators"]["quote"][0]
        H = pd.DataFrame({"ts": pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York"),
                          "open": q["open"], "close": q["close"]}).dropna()
        H["date"] = H.ts.dt.tz_localize(None).dt.normalize()
        H["hm"] = H.ts.dt.strftime("%H:%M")
        dclose = H.groupby("date")["close"].last()
        p1330 = H[H.hm == "13:30"].set_index("date")["open"]
        pre = np.log(p1330 / dclose.shift(1)).dropna()
        post = np.log(dclose / p1330).dropna()
        fd = pre.index.isin(days["FOMC"])
        for lab, sel in (("FOMC days", fd), ("other days", ~fd)):
            t, n = tstat(pre[sel] * 1e4)
            t2, _ = tstat(post.reindex(pre.index)[sel] * 1e4)
            L.append(f"  {lab:10s} pre (close t-1 -> 13:30): {pre[sel].mean() * 1e4:+6.1f} bps (t={t:+.2f}, n={n})   "
                     f"13:30 -> close: {post.reindex(pre.index)[sel].mean() * 1e4:+6.1f} bps (t={t2:+.2f})")
        L.append(f"  window {pre.index.min().date()}..{pre.index.max().date()} (Yahoo hourly history limit). Lucca & Moench"
                 " found ~+49 bps pre-FOMC (1994-2011); a small n here gives low power.")
    except Exception as e:  # noqa: BLE001
        L.append(f"  hourly data unavailable: {e}")

    # ---------------- M4 earnings on macro days
    P = pd.read_csv(OUT / "long_panel.csv.gz", parse_dates=["D"])
    M = P[(P.timing != "intraday") & ~P.timing_suspect & (P.year >= 2008)].copy()
    for cname in ("R0", "d1", "d2_5", "d6_20"):
        M[cname] = M[cname].clip(*M[cname].quantile([0.005, 0.995]))
    M["d1_20"] = M.d1 + M.d2_5 + M.d6_20
    M["macro"] = M["D"].isin(days["NFP"] | days["CPI"] | days["FOMC"]).astype(float)
    M["macro_0830"] = M["D"].isin(days["NFP"] | days["CPI"]).astype(float)
    L.append("\n## M4. Earnings reactions on macro-announcement days (distraction?)")
    for z, lab in (("macro", "any macro day"), ("macro_0830", "08:30 NFP/CPI day (same morning as the gap)")):
        a, b = M[M[z] == 1], M[M[z] == 0]
        L.append(f"  {lab}: share {M[z].mean():.1%}; median |R0| {a.R0.abs().median() * 1e4:.0f} vs {b.R0.abs().median() * 1e4:.0f} bps")
        d = M.dropna(subset=["d1_20"])
        X = np.column_stack([d.R0, d.R0 * d[z], d[z]])
        bb, se = ols_cluster(X, d["d1_20"].values, d["D"].astype(str).values)
        L.append(f"    d1_20 = b·R0 + c·R0·macro: R0 {fmt_coef(bb, se, 1)}  R0×macro {fmt_coef(bb, se, 2)}")
        y = np.log(M["R0"].abs().clip(lower=1e-4))
        bb, se = ols_cluster(M[[z]].values, y.values, M["D"].astype(str).values)
        L.append(f"    log|R0| on macro-day dummy: {fmt_coef(bb, se)}  (negative = weaker immediate reaction)")
    txt = "\n".join(L)
    print(txt)
    (OUT / "macro_study.txt").write_text(txt + "\n")
    sl.to_csv(OUT / "macro_beta_slopes.csv")


if __name__ == "__main__":
    main()
