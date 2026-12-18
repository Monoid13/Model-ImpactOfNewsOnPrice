"""Long-sample (2005-2026) daily event study of earnings 8-Ks.

Run after fetch_long.py:   python src/long/event_study_daily.py

Purpose: test, out of sample and across ~20 years, what the one-season intraday
study found (src/real/event_study.py), plus hypotheses from the literature:

  H1 asymmetry: does good or bad news drift more?  (one season: good news drifted)
  H2 distraction: more same-day announcements -> weaker immediate, stronger delayed
     response (Hirshleifer, Lim & Teoh 2009)
  H3 Friday: weaker immediate, stronger delayed response (DellaVigna & Pollet 2009)
  H4 speed: has the share of the reaction priced at the open / on day 0 risen?
  H5 open overreaction: attention-driven opens reverse intraday (Berkman et al. 2012)
  H6 earnings announcement premium (Frazzini & Lamont 2007; Savor & Wilson 2016)
  H7 regime: does market state (VIX, prior market return) change the asymmetry?

Design
  * Returns from split/dividend-adjusted daily open and close (Yahoo):
      gap_t = ln(O_t / C_{t-1}),  intra_t = ln(C_t / O_t),  cc_t = gap_t + intra_t
  * Abnormal = raw minus the same-day equal-weighted mean of universe firms with
    no earnings 8-K within +/-1 day (a date fixed effect; no beta estimation).
  * News proxy: the announcement return R0 (Brandt, Kishore, Santa-Clara &
    Venkatachalam 2008; Chan, Jegadeesh & Lakonishok 1996). No analyst data needed.
  * Event day D: 8-K accepted before 09:30 ET -> that session; after 16:00 -> next
    session; 09:30-16:00 -> intraday (reported separately). Timing check: if the
    abnormal volume of D-1 exceeds that of D, the press release probably preceded
    the 8-K ("timing-suspect"); those are excluded from the main tests.
  * Inference: OLS with standard errors clustered by date; robustness with
    year-by-year slopes (Fama-MacBeth-style mean and t across years).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from event_study import fmt_coef, ols_cluster  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DAILY = RAW / "daily"
OUT = ROOT / "results"
TZ = "America/New_York"
HORIZONS = {"d1": (1, 1), "d2_5": (2, 5), "d6_20": (6, 20), "d21_60": (21, 60)}


# ------------------------------------------------------------------ panel
def load_prices():
    spy = pd.read_csv(DAILY / "SPY.csv", parse_dates=["date"]).set_index("date")
    cal = spy.index[spy.index >= "2004-06-01"]
    gap, intra, vol, dvol = {}, {}, {}, {}
    for f in sorted(DAILY.glob("*.csv")):
        t = f.stem
        if t in ("SPY", "_VIX"):
            continue
        d = pd.read_csv(f, parse_dates=["date"]).drop_duplicates("date").set_index("date").reindex(cal)
        fac = d["adjclose"] / d["close"]
        o, c = d["open"] * fac, d["adjclose"]
        ok = (d["open"] > 0) & (d["close"] > 0) & (d["adjclose"] > 0)
        o, c = o.where(ok), c.where(ok)
        g = np.log(o / c.shift(1)).where(ok & ok.shift(1, fill_value=False))
        i = np.log(c / o).where(ok)
        # Yahoo occasionally reports open = previous close or bad prints; drop absurd values
        gap[t] = g.where(g.abs() < 0.7)
        intra[t] = i.where(i.abs() < 0.7)
        vol[t] = d["volume"].where(d["volume"] > 0)
        dvol[t] = (d["volume"] * d["close"]).where(d["volume"] > 0)
    G, I, V, DV = (pd.DataFrame(x) for x in (gap, intra, vol, dvol))
    vix = pd.read_csv(DAILY / "_VIX.csv", parse_dates=["date"]).set_index("date")["close"].reindex(cal).ffill()
    spy_cc = np.log(spy["adjclose"]).diff().reindex(cal)
    return G, I, V, DV, vix, spy_cc


def assign_events(cal: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    f = pd.read_csv(RAW / "filings_full.csv")
    f = f[f["ticker"].isin(tickers)].copy()
    f["t"] = pd.to_datetime(f["accepted_utc"], utc=True, errors="coerce").dt.tz_convert(TZ)
    f = f.dropna(subset=["t"])
    f["items"] = f["items"].fillna("").astype(str)
    f["earn"] = f["items"].str.split(",").apply(lambda x: "2.02" in x)
    hhmm = f["t"].dt.strftime("%H:%M")
    f["timing"] = np.where(hhmm < "09:30", "pre-market", np.where(hhmm >= "16:00", "after-close", "intraday"))
    day = f["t"].dt.tz_localize(None).dt.normalize()
    cal_arr = cal.values
    # pre-market & intraday -> first session on/after that calendar day; after-close -> strictly after
    side = np.where(f["timing"] == "after-close", "right", "left")
    idx = np.array([np.searchsorted(cal_arr, d.to_datetime64(), side=s) for d, s in zip(day, side)])
    f = f[idx < len(cal)].copy()
    f["D"] = cal[idx[idx < len(cal)]]
    f["file_weekday"] = f["t"].dt.weekday
    f["year"] = f["D"].dt.year
    return f


def build(min_year=2005):
    G, I, V, DV, vix, spy_cc = load_prices()
    cal = G.index
    tick = list(G.columns)
    fil = assign_events(cal, tick)
    E = fil[fil["earn"] & (fil["year"] >= min_year)].sort_values("t")
    E = E.drop_duplicates(["ticker", "D"], keep="first")  # one event per firm-day (8-K/A duplicates)

    # contamination mask: earnings event within +/-1 session
    pos = {d: k for k, d in enumerate(cal)}
    col = {t: k for k, t in enumerate(tick)}
    mask = np.zeros(G.shape, dtype=bool)
    for r in E.itertuples():
        k = pos[r.D]
        mask[max(k - 1, 0) : k + 2, col[r.ticker]] = True
    clean = ~mask
    CC = G + I
    mkt = {name: M.where(clean).mean(axis=1) for name, M in (("gap", G), ("intra", I), ("cc", CC))}
    AG, AI, ACC = G.sub(mkt["gap"], axis=0), I.sub(mkt["intra"], axis=0), CC.sub(mkt["cc"], axis=0)
    csum = ACC.fillna(0).cumsum()
    nobs = ACC.notna().astype(int).cumsum()

    # control sample (for excess-variance and placebo): clean firm-days with a valid gap
    def window(k, j, a, b):
        lo, hi = k + a, k + b
        if hi >= len(cal) or lo < 1:
            return np.nan
        n = nobs.iat[hi, j] - nobs.iat[lo - 1, j]
        if n < (b - a + 1) * 0.8:
            return np.nan
        return csum.iat[hi, j] - csum.iat[lo - 1, j]

    vol_base = V.rolling(55, min_periods=20).median().shift(6)
    dv_base = DV.rolling(60, min_periods=20).median().shift(1)
    n_same_day = E.groupby("D").size()
    rows = []
    for r in E.itertuples():
        k, j = pos[r.D], col[r.ticker]
        if k < 61 or not np.isfinite(AG.iat[k, j]) or not np.isfinite(AI.iat[k, j]):
            continue
        row = {
            "ticker": r.ticker, "D": r.D, "year": r.year, "timing": r.timing, "form": r.form,
            "items": r.items, "url": r.url, "file_weekday": r.file_weekday,
            "gap": AG.iat[k, j], "intra": AI.iat[k, j],
            "pre1": ACC.iat[k - 1, j], "pre5": window(k, j, -5, -1),
            "abvol": V.iat[k, j] / vol_base.iat[k, j],
            "abvol_prev": V.iat[k - 1, j] / vol_base.iat[k, j],
            "dvol": dv_base.iat[k, j],
            "n_same_day": n_same_day.get(r.D, 1),
            "vix": vix.iat[k - 1],
            "mkt_prior20": spy_cc.iloc[k - 20 : k].sum(),
        }
        for name, (a, b) in HORIZONS.items():
            row[name] = window(k, j, a, b)
        rows.append(row)
    P = pd.DataFrame(rows)
    P["R0"] = np.where(P["timing"] == "intraday", P["intra"], P["gap"] + P["intra"])
    P["size_q"] = P.groupby("year")["dvol"].transform(lambda s: pd.qcut(s, 3, labels=["small", "mid", "large"]))
    P["timing_suspect"] = (P["timing"] != "intraday") & (P["abvol_prev"] > P["abvol"])

    # control firm-days: random 5% of clean days for variance benchmarks
    rng = np.random.default_rng(0)
    ks, js = np.where(clean[61:-61])
    pick = rng.choice(len(ks), size=min(200_000, len(ks)), replace=False)
    C = pd.DataFrame({"k": ks[pick] + 61, "j": js[pick]})
    C["gap"] = AG.values[C.k, C.j]
    C["intra"] = AI.values[C.k, C.j]
    for name, (a, b) in HORIZONS.items():
        C[name] = [window(k, j, a, b) for k, j in zip(C.k, C.j)]
    C["year"] = cal[C.k].year
    C["abvol"] = V.values[C.k, C.j] / vol_base.values[C.k, C.j]
    C = C.dropna(subset=["gap", "intra"])
    return P, C, fil


# ------------------------------------------------------------------ analyses
def per_year_slopes(d, y, x="R0"):
    out = []
    for yr, g in d.groupby("year"):
        g = g.dropna(subset=[y, x])
        if len(g) < 40:
            continue
        X = np.column_stack([np.ones(len(g)), g[x]])
        out.append((yr, np.linalg.lstsq(X, g[y], rcond=None)[0][1], len(g)))
    s = pd.DataFrame(out, columns=["year", "slope", "n"])
    fm_t = s["slope"].mean() / (s["slope"].std(ddof=1) / np.sqrt(len(s)))
    return s, s["slope"].mean(), fm_t


def wins(s, p=0.005):
    lo, hi = s.quantile([p, 1 - p])
    return s.clip(lo, hi)


def report(P, C, fil) -> str:
    L = []
    w = L.append
    for c in ["gap", "intra", "R0", "pre1", "pre5", *HORIZONS]:
        P[c] = wins(P[c])
    P["d1_5"] = P["d1"] + P["d2_5"]
    P["d1_20"] = P["d1_5"] + P["d6_20"]
    P["d1_60"] = P["d1_20"] + P["d21_60"]
    cl = lambda d: d["D"].astype(str).values  # noqa: E731

    w(f"Earnings 8-K events (item 2.02), {P['year'].min()}-{P['year'].max()}: {len(P):,} "
      f"across {P['ticker'].nunique()} firms; control firm-days sampled: {len(C):,}")

    # ---- A. sample & timing
    w("\n## A. Timing of earnings 8-Ks over time (share of events)")
    tab = pd.crosstab(P["year"] // 5 * 5, P["timing"], normalize="index").round(3)
    tab["timing-suspect (overnight)"] = P[P["timing"] != "intraday"].groupby(P["year"] // 5 * 5)["timing_suspect"].mean().round(3)
    tab["n"] = P.groupby(P["year"] // 5 * 5).size()
    tab.index = [f"{y}-{y + 4}" for y in tab.index]
    w(tab.to_string())
    w("  timing-suspect = D-1 abnormal volume > D: press release probably preceded the 8-K. Excluded below.")

    M = P[(P["timing"] != "intraday") & ~P["timing_suspect"]].copy()
    w(f"\nMain sample (overnight, timing-consistent): {len(M):,} events")

    # ---- B. speed / efficiency over time
    w("\n## B. Speed of price discovery by period (share of 60-day excess variance; H4)")
    cum = {"open": ["gap"], "close D": ["gap", "intra"], "D+1": ["gap", "intra", "d1"],
           "D+5": ["gap", "intra", "d1", "d2_5"], "D+20": ["gap", "intra", "d1", "d2_5", "d6_20"],
           "D+60": ["gap", "intra", "d1", "d2_5", "d6_20", "d21_60"]}
    for lo, hi in ((2005, 2009), (2010, 2014), (2015, 2019), (2020, 2023), (2024, 2026)):
        e = M[(M["year"] >= lo) & (M["year"] <= hi)].dropna(subset=cum["D+60"])
        c = C[(C["year"] >= lo) & (C["year"] <= hi)].dropna(subset=cum["D+60"])
        if len(e) < 50:
            continue
        ex = {k: (e[v].sum(axis=1) ** 2).mean() - (c[v].sum(axis=1) ** 2).mean() for k, v in cum.items()}
        base = ex["close D"]
        w(f"  {lo}-{hi} n={len(e):5d}  " + "  ".join(f"{k}: {ex[k] / base:5.0%}" for k in cum)
          + f"   (day-0 excess vol ≈ {np.sqrt(max(base, 0)) * 1e4:.0f} bps)")
    w("  Normalised to day-0 close = 100%. Use up to D+5 only: beyond that, event firms are in their quiet")
    w("  post-earnings weeks while random control days include future earnings days, so the long-horizon")
    w("  'excess variance' turns negative for reasons unrelated to price discovery.")
    sh = M.assign(open_share=M["gap"].abs() / (M["gap"].abs() + M["intra"].abs()))
    w("  Median |gap| / (|gap| + |intraday D|) by period: " + ", ".join(
        f"{lo}-{hi}: {sh[(sh.year >= lo) & (sh.year <= hi)]['open_share'].median():.0%}"
        for lo, hi in ((2005, 2009), (2010, 2014), (2015, 2019), (2020, 2023), (2024, 2026))))

    # ---- C. drift asymmetry
    w("\n## C. Drift after the announcement, by R0 quintile (abnormal, bps; H1)")
    M["q"] = M.groupby("year")["R0"].transform(lambda s: pd.qcut(s, 5, labels=False, duplicates="drop") + 1)
    tab = M.groupby("q")[["R0", "intra", "d1", "d1_5", "d1_20", "d1_60"]].mean().mul(1e4).round(0)
    tab["n"] = M.groupby("q").size()
    w(tab.to_string())
    for y in ("d1", "d1_5", "d1_20", "d1_60"):
        out = []
        for lab, d in (("all", M), ("good (R0>0)", M[M["R0"] > 0]), ("bad (R0<0)", M[M["R0"] < 0])):
            d = d.dropna(subset=[y])
            b, se = ols_cluster(d[["R0"]].values, d[y].values, cl(d))
            out.append(f"{lab} {fmt_coef(b, se)}")
        w(f"  {y:6s} on R0: " + " | ".join(out))
    w("  Slope > 0 = continuation (under-reaction); < 0 = reversal.")

    w("\n  Year-by-year slope of d1_20 on R0 (Fama-MacBeth-style):")
    for lab, d in (("good", M[M["R0"] > 0]), ("bad", M[M["R0"] < 0])):
        s, m, t = per_year_slopes(d, "d1_20")
        w(f"    {lab}: mean slope {m:+.3f} (t across {len(s)} years = {t:+.2f}); "
          f"positive in {(s['slope'] > 0).mean():.0%} of years")
    s_good, _, _ = per_year_slopes(M[M["R0"] > 0], "d1_5")
    s_bad, _, _ = per_year_slopes(M[M["R0"] < 0], "d1_5")
    yy = s_good.merge(s_bad, on="year", suffixes=("_good", "_bad"))
    w("    d1_5 slope by year (good | bad): " + ", ".join(
        f"{int(r.year)}: {r.slope_good:+.2f}|{r.slope_bad:+.2f}" for r in yy.itertuples()))

    # ---- D. day-0 intraday given the gap (open overreaction; H5)
    w("\n## D. Day-0 intraday return given the overnight gap (H5: attention-driven opens reverse?)")
    for lab, d in (("all", M), ("good gap>0", M[M["gap"] > 0]), ("bad gap<0", M[M["gap"] < 0])):
        b, se = ols_cluster(d[["gap"]].values, d["intra"].values, cl(d))
        w(f"  intra on gap, {lab:11s}: {fmt_coef(b, se)}  n={len(d)}")
    M["att_hi"] = M["abvol"] > M.groupby("year")["abvol"].transform("median")
    for lab, d in M[M["gap"] > 0].groupby("att_hi"):
        b, se = ols_cluster(d[["gap"]].values, d["intra"].values, cl(d))
        w(f"  gap>0, {'high' if lab else 'low '} abnormal volume: intra on gap {fmt_coef(b, se)}  n={len(d)}")
    w("  2026 one-season result for comparison: bad-news gaps bounced in the first 30 min (−0.11, t=−2.15).")

    # ---- E. conditioning variables (H2, H3, H7, size, timing)
    w("\n## E. What conditions the delayed response?  d1_20 = a + b·R0 + c·R0·Z (Z standardised or 0/1)")
    M["friday"] = (M["file_weekday"] == 4).astype(float)
    M["busy"] = M.groupby("year")["n_same_day"].transform(lambda s: (s > s.quantile(0.8)).astype(float))
    M["hi_vix"] = (M["vix"] > M["vix"].median()).astype(float)
    M["mkt_up"] = (M["mkt_prior20"] > 0).astype(float)
    M["small"] = (M["size_q"] == "small").astype(float)
    M["premkt"] = (M["timing"] == "pre-market").astype(float)
    for z, lab in (("friday", "Friday filing (H3)"), ("busy", "busy day: top-20% same-day count (H2)"),
                   ("hi_vix", "VIX above median (H7)"), ("mkt_up", "market up prior 20d (H7)"),
                   ("small", "small (bottom tercile $vol)"), ("premkt", "pre-market vs after-close")):
        d = M.dropna(subset=["d1_20", z])
        X = np.column_stack([d["R0"], d["R0"] * d[z], d[z]])
        b, se = ols_cluster(X, d["d1_20"].values, cl(d))
        w(f"  {lab:40s} R0 {fmt_coef(b, se, 1)}   R0×Z {fmt_coef(b, se, 2)}   share Z=1: {d[z].mean():.0%}")
    # immediate response: |R0| by group (lower = weaker immediate reaction)
    w("  Immediate response, median |R0| (bps): " + ", ".join(
        f"{lab}: {M[M[z] == 1]['R0'].abs().median() * 1e4:.0f} vs {M[M[z] == 0]['R0'].abs().median() * 1e4:.0f}"
        for z, lab in (("friday", "Fri"), ("busy", "busy"), ("hi_vix", "hiVIX"), ("small", "small"))))

    # asymmetry by regime
    w("\n  Asymmetry by regime: d1_5 slope on R0 (good | bad)")
    for z, lab in (("hi_vix", "VIX"), ("mkt_up", "market prior 20d")):
        for v in (0, 1):
            d = M[M[z] == v]
            g, b_ = d[d["R0"] > 0].dropna(subset=["d1_5"]), d[d["R0"] < 0].dropna(subset=["d1_5"])
            bg, sg = ols_cluster(g[["R0"]].values, g["d1_5"].values, cl(g))
            bb, sb = ols_cluster(b_[["R0"]].values, b_["d1_5"].values, cl(b_))
            w(f"    {lab} {'high/up' if v else 'low/down'}: good {fmt_coef(bg, sg)} | bad {fmt_coef(bb, sb)}")

    # ---- F. tradable tests (enter at D close; information known at entry)
    w("\n## F. Tradable test: enter at the close of D in the direction of R0, top/bottom quintile (bps)")
    for hor in ("d1", "d1_5", "d1_20"):
        out = []
        for lab, d in (("long Q5", M[M["q"] == 5]), ("short Q1", M[M["q"] == 1])):
            d = d.dropna(subset=[hor])
            sign = 1 if "long" in lab else -1
            pnl = sign * d[hor].values * 1e4
            b, se = ols_cluster(np.zeros((len(pnl), 0)), pnl, cl(d))
            out.append(f"{lab}: {b[0]:+6.1f} (t={b[0] / se[0]:+.2f})")
        w(f"  hold {hor:6s} " + " | ".join(out))
    d = M[M["q"] == 5].dropna(subset=["d1"])
    yr = d.groupby("year")["d1"].mean().mul(1e4)
    w("  long Q5, next-day abnormal return by year (bps): " + ", ".join(f"{y}: {v:+.0f}" for y, v in yr.items()))
    w(f"  positive in {(yr > 0).mean():.0%} of years; 2026 = {yr.get(2026, np.nan):+.0f} bps")

    # ---- G. earnings announcement premium (H6) and placebo
    w("\n## G. Earnings announcement premium (H6): mean abnormal return regardless of news (bps)")
    for c in ("pre5", "gap", "intra", "d1", "d2_5"):
        d = M.dropna(subset=[c])
        b, se = ols_cluster(np.zeros((len(d), 0)), d[c].values * 1e4, cl(d))
        w(f"  {c:6s}: {b[0]:+6.1f} (t={b[0] / se[0]:+.2f})")
    w("\n## H. Placebo: same regressions on large non-event gaps (control firm-days, top/bottom 10% |gap|)")
    Cq = C[C["gap"].abs() > C["gap"].abs().quantile(0.9)].dropna(subset=["d1"]).copy()
    Cq["R0"] = Cq["gap"] + Cq["intra"]
    Cq = Cq.dropna(subset=["d2_5"])
    for lab, d in (("good", Cq[Cq["R0"] > 0]), ("bad", Cq[Cq["R0"] < 0])):
        b, se = ols_cluster(d[["R0"]].values, (d["d1"] + d["d2_5"]).values, d["k"].astype(str).values)
        w(f"  d1_5 on R0, {lab}: {fmt_coef(b, se)}  n={len(d)}")

    w("\n## I. Is the H5 'open reversal' just open-price measurement error? Placebo on no-news days")
    w("  (error e in the open enters gap as +e and intraday as -e -> mechanical negative slope)")
    Cg = C[C["gap"] > 0].dropna(subset=["abvol"]).copy()
    Cg["att_hi"] = Cg["abvol"] > Cg.groupby("year")["abvol"].transform("median")
    for lab, d in Cg.groupby("att_hi"):
        b, se = ols_cluster(d[["gap"]].values, d["intra"].values, d["k"].astype(str).values)
        w(f"  control days gap>0, {'high' if lab else 'low '} abnormal volume: intra on gap {fmt_coef(b, se)}  n={len(d)}")
    big = Cg[Cg["gap"] > Cg["gap"].quantile(0.9)]
    b, se = ols_cluster(big[["gap"]].values, big["intra"].values, big["k"].astype(str).values)
    w(f"  control days, top-10% gaps only: intra on gap {fmt_coef(b, se)}  n={len(big)}")

    w("\n## J. Survivorship check: universe = today's largest firms, so older events are more")
    w("   selected on ex-post success. A survivorship artefact should shrink toward recent periods.")
    rows = []
    for lo, hi in ((2005, 2009), (2010, 2014), (2015, 2019), (2020, 2023), (2024, 2026)):
        d = M[(M["year"] >= lo) & (M["year"] <= hi)]
        r = {"period": f"{lo}-{hi}", "n": len(d)}
        for lab, dd in (("good", d[d["R0"] > 0]), ("bad", d[d["R0"] < 0])):
            for y in ("d1", "d1_5", "d1_20"):
                dd2 = dd.dropna(subset=[y])
                b, se = ols_cluster(dd2[["R0"]].values, dd2[y].values, cl(dd2))
                r[f"{lab} {y}"] = f"{b[1]:+.3f} ({b[1] / se[1]:+.1f})"
        b, se = ols_cluster(np.zeros((len(d), 0)), (d["gap"] + d["intra"]).values * 1e4, cl(d))
        r["mean R0 bps"] = f"{b[0]:+.0f} ({b[0] / se[0]:+.1f})"
        rows.append(r)
    w(pd.DataFrame(rows).set_index("period").to_string())
    w("  cells: slope of post-event abnormal return on R0 (t). 'mean R0' = announcement premium (t).")
    return "\n".join(L)


def main():
    np.seterr(divide="ignore", invalid="ignore")
    OUT.mkdir(exist_ok=True)
    P, C, fil = build()
    P.to_csv(OUT / "long_panel.csv.gz", index=False)
    C.to_csv(OUT / "long_controls.csv.gz", index=False)
    txt = report(P, C, fil)
    print(txt)
    (OUT / "long_event_study.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
