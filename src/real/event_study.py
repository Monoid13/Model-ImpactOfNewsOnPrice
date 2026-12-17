"""Real-data event study: SEC 8-K filings -> overnight gap and intraday path.

Run after fetch_data.py:   python src/real/event_study.py

Design
------
* Universe: largest US filers on EDGAR (SEC company_tickers.json order ~ size).
* Events: 8-K / 8-K/A accepted outside regular hours (16:00 -> 09:30 ET)
  are assigned to the next session D. Intraday filings are analysed separately.
* Abnormal return: r_i - beta_i * r_SPY (beta_i from intraday 5-min returns),
  then minus the same-session mean of control firms (removes residual market
  exposure left by the Epps-effect downward bias in intraday betas).
* Controls: same-firm sessions with no 8-K on D-1 or D.
* Inference: OLS with standard errors clustered by date (news clusters in
  earnings season, so i.i.d. errors would overstate significance).

Questions answered
------------------
1. How much bigger are overnight gaps on 8-K nights, by item type?
2. Speed: what share of the news-driven excess variance is already in the
   opening price, and how much arrives in the first 5/30/60 minutes?
3. Continuation vs reversal after the open (under/over-reaction),
   by direction (good vs bad news) and firm size.
4. "Ambiguity": does high early volatility per unit of gap predict reversal?
5. Leakage: does the pre-filing return predict the gap direction?
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
TZ = "America/New_York"

ITEM_PRIORITY = [
    ("2.02", "earnings (2.02)"),
    ("5.02", "exec/board change (5.02)"),
    ("1.01", "material agreement (1.01)"),
    ("2.01", "M&A completed (2.01)"),
    ("7.01", "Reg FD disclosure (7.01)"),
    ("8.01", "other events (8.01)"),
    ("5.07", "shareholder vote (5.07)"),
]


def category(items: str) -> str:
    items = str(items)
    for code, name in ITEM_PRIORITY:
        if code in items.split(","):
            return name
    return "other"


# ------------------------------------------------------------------ bars
def load_bars(ticker: str, interval: str = "5m") -> pd.DataFrame | None:
    f = RAW / f"bars_{interval}" / f"{ticker}.csv"
    if not f.exists():
        return None
    b = pd.read_csv(f)
    if len(b) < 500:
        return None
    b["ts"] = pd.to_datetime(b["ts"], utc=True).dt.tz_convert(TZ)
    b = b[(b["ts"].dt.time >= pd.Timestamp("09:30").time()) & (b["ts"].dt.time < pd.Timestamp("16:00").time())]
    b["date"] = b["ts"].dt.date
    return b.reset_index(drop=True)


def session_table(b: pd.DataFrame) -> pd.DataFrame:
    """Per-session prices at key times (5-min bars, bar timestamp = start)."""
    t = b["ts"].dt.strftime("%H:%M")
    g = b.groupby("date")
    s = pd.DataFrame(
        {
            "open": g["open"].first(),
            "close": g["close"].last(),
            "volume": g["volume"].sum(),
        }
    )

    def at(hhmm):  # close of the bar that *ends* at hhmm
        start = (pd.Timestamp(hhmm) - pd.Timedelta(minutes=5)).strftime("%H:%M")
        return b[t == start].set_index("date")["close"]

    for name, hhmm in (("p0935", "09:35"), ("p1000", "10:00"), ("p1030", "10:30"), ("p1500", "15:00")):
        s[name] = at(hhmm)
    early = b[t < "10:00"].copy()
    early["r"] = np.log(early["close"]).groupby(early["date"]).diff()
    s["rv30"] = np.sqrt((early["r"] ** 2).groupby(early["date"]).sum())
    s["vol30"] = early.groupby("date")["volume"].sum()
    s["prev_close"] = s["close"].shift(1)
    s["next_close"] = s["close"].shift(-1)
    return s.dropna(subset=["open", "close"])


def log_returns(s: pd.DataFrame) -> pd.DataFrame:
    L = np.log
    return pd.DataFrame(
        {
            "pre_last60": L(s["prev_close"] / s["p1500"].shift(1)),
            "gap": L(s["open"] / s["prev_close"]),
            "o5": L(s["p0935"] / s["open"]),
            "o30": L(s["p1000"] / s["open"]),
            "o60": L(s["p1030"] / s["open"]),
            "rest": L(s["close"] / s["p1000"]),
            "day": L(s["close"] / s["open"]),
            "next": L(s["next_close"] / s["close"]),
            "rv30": s["rv30"],
            "vol30": s["vol30"],
            "volume": s["volume"],
        },
        index=s.index,
    )


def intraday_beta(b: pd.DataFrame, spy: pd.DataFrame) -> float:
    x = spy.set_index("ts")["close"]
    y = b.set_index("ts")["close"]
    j = pd.concat([np.log(y).diff(), np.log(x).diff()], axis=1, join="inner").dropna()
    j = j[j.index.time != pd.Timestamp("09:30").time()]  # drop overnight jumps
    if len(j) < 300:
        return 1.0
    c = np.cov(j.iloc[:, 0], j.iloc[:, 1])
    return float(np.clip(c[0, 1] / c[1, 1], 0, 3))


# ------------------------------------------------------------------ stats
def ols_cluster(X: np.ndarray, y: np.ndarray, cl: np.ndarray):
    """OLS with cluster-robust (by date) standard errors."""
    X = np.column_stack([np.ones(len(X)), X])
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(cl):
        m = cl == c
        u = X[m].T @ e[m]
        meat += np.outer(u, u)
    G, n, k = len(np.unique(cl)), len(y), X.shape[1]
    adj = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    V = adj * XtX_inv @ meat @ XtX_inv
    return b, np.sqrt(np.diag(V))


def winsor(s: pd.Series, p=0.01) -> pd.Series:
    lo, hi = s.quantile([p, 1 - p])
    return s.clip(lo, hi)


def fmt_coef(b, se, i=1):
    t = b[i] / se[i] if se[i] > 0 else np.nan
    star = "***" if abs(t) > 2.58 else "**" if abs(t) > 1.96 else "*" if abs(t) > 1.645 else ""
    return f"{b[i]:+.3f} (t={t:+.2f}){star}"


# ------------------------------------------------------------------ build panel
def build_panel():
    fil = pd.read_csv(RAW / "filings.csv")
    fil["t"] = pd.to_datetime(fil["accepted_utc"], utc=True).dt.tz_convert(TZ)
    uni_rank = {t: i for i, t in enumerate(pd.read_json(RAW / "company_tickers.json").T.drop_duplicates("cik_str")["ticker"])}

    spy_b = load_bars("SPY")
    spy = log_returns(session_table(spy_b))
    sessions = np.array(sorted(spy.index))

    panels, intraday = [], []
    for ticker, fl in fil.groupby("ticker"):
        b = load_bars(ticker)
        if b is None:
            continue
        beta = intraday_beta(b, spy_b)
        r = log_returns(session_table(b))
        r = r.join(spy, rsuffix="_m", how="inner")
        for c in ("pre_last60", "gap", "o5", "o30", "o60", "rest", "day", "next"):
            r[c] = r[c] - beta * r[c + "_m"]
        r = r[[c for c in r.columns if not c.endswith("_m")]]
        r["ticker"], r["beta"], r["size_rank"] = ticker, beta, uni_rank.get(ticker, 9999)

        # map each filing to a session
        fl = fl[(fl["t"] >= pd.Timestamp(sessions[0], tz=TZ) - pd.Timedelta(days=4))]
        r["event"], r["category"], r["items"] = False, "", ""
        contaminated = set()
        for f in fl.itertuples():
            d, hhmm = f.t.date(), f.t.strftime("%H:%M")
            if "09:30" <= hhmm < "16:00" and f.t.weekday() < 5:
                intraday.append({"ticker": ticker, "t": f.t, "items": f.items, "category": category(f.items)})
                contaminated.update({d})
                nxt = sessions[sessions > d]
                if len(nxt):
                    contaminated.add(nxt[0])
                continue
            # overnight: next session strictly after acceptance
            idx = np.searchsorted(sessions, d, side="right" if hhmm >= "16:00" else "left")
            if idx >= len(sessions):
                continue
            D = sessions[idx]
            contaminated.add(D)
            if idx > 0:
                contaminated.add(sessions[idx - 1])
            if D in r.index:
                r.loc[D, "event"] = True
                prev = r.loc[D, "items"]
                r.loc[D, "items"] = f"{prev},{f.items}" if prev else str(f.items)
        r["category"] = r["items"].map(lambda s: category(s) if s else "")
        r["control"] = ~r.index.isin(list(contaminated))
        panels.append(r.reset_index(names="date"))

    P = pd.concat(panels, ignore_index=True).dropna(subset=["gap", "o30", "rest"])
    for c in ("pre_last60", "gap", "o5", "o30", "o60", "rest", "day", "next"):
        P[c] = winsor(P[c], 0.005)
        # Date-matched benchmark: subtract the same-session mean of control firms.
        # Needed because intraday betas are biased toward zero (Epps effect:
        # median 5-min beta ~0.6), so beta-adjusted returns keep market exposure.
        cm = P[P["control"]].groupby("date")[c].mean()
        P[c] = P[c] - P["date"].map(cm)
    return P, pd.DataFrame(intraday)


# ------------------------------------------------------------------ analyses
def report(P: pd.DataFrame, intraday: pd.DataFrame) -> str:
    lines = []
    w = lines.append
    E, C = P[P["event"]], P[P["control"]]
    w(f"Sample: {P['ticker'].nunique()} firms, {P['date'].nunique()} sessions "
      f"({P['date'].min()} to {P['date'].max()})")
    w(f"Overnight 8-K events: {len(E)}   control firm-sessions: {len(C)}   intraday 8-Ks: {len(intraday)}")

    # 1. Magnitude by category
    w("\n## 1. Abnormal overnight gap size by 8-K type (bps)")
    base = C["gap"].abs().median() * 1e4
    rows = []
    for cat, g in E.groupby("category"):
        if len(g) < 8:
            continue
        rows.append((cat, len(g), g["gap"].abs().median() * 1e4, g["gap"].abs().mean() * 1e4,
                     g["gap"].abs().median() * 1e4 / base, (g["volume"] / g.groupby("ticker")["volume"].transform("size")).size))
    tab = pd.DataFrame(rows, columns=["category", "n", "median |gap|", "mean |gap|", "x control median", "_"]).drop(columns="_")
    tab.loc[len(tab)] = ["control (no 8-K)", len(C), base, C["gap"].abs().mean() * 1e4, 1.0]
    w(tab.sort_values("median |gap|", ascending=False).round(1).to_string(index=False))

    # Abnormal volume vs the firm's own control median
    medvol = C.groupby("ticker")["volume"].median()
    E = E.assign(abn_vol=E["volume"] / E["ticker"].map(medvol))
    w("\nMedian abnormal volume on event day (x firm's normal): "
      + ", ".join(f"{k}: {v:.2f}" for k, v in E.groupby("category")["abn_vol"].median().items() if (E["category"] == k).sum() >= 8))

    # 2. Speed of absorption: excess variance accumulation
    w("\n## 2. Speed of price discovery (share of event-day excess variance, from previous close)")
    cum = {
        "open": ["gap"],
        "+5 min": ["gap", "o5"],
        "+30 min": ["gap", "o30"],
        "+60 min": ["gap", "o60"],
        "close": ["gap", "day"],
        "next close": ["gap", "day", "next"],
    }
    for label, sub in (("earnings (2.02)", E[E["category"] == "earnings (2.02)"]), ("non-earnings 8-K", E[E["category"] != "earnings (2.02)"])):
        if len(sub) < 10:
            continue
        ev = {k: (sub[v].sum(axis=1) ** 2).mean() for k, v in cum.items()}
        cv = {k: (C[v].sum(axis=1) ** 2).mean() for k, v in cum.items()}
        excess = {k: ev[k] - cv[k] for k in cum}
        tot = excess["close"]
        # bootstrap (by date) the excess variance at the close to check it is non-zero
        rng = np.random.default_rng(0)
        dates = sub["date"].unique()
        boots = []
        for _ in range(300):
            pick = rng.choice(dates, len(dates))
            s2 = pd.concat([sub[sub["date"] == d] for d in pick])
            boots.append((s2[cum["close"]].sum(axis=1) ** 2).mean() - cv["close"])
        lo = np.percentile(boots, 5)
        if lo <= 0:
            w(f"  {label:18s} n={len(sub):4d}  excess variance not distinguishable from zero "
              f"(≈{np.sqrt(max(tot, 0)) * 1e4:.0f} bps, 90% CI lower bound ≤ 0): speed shares not meaningful")
            continue
        w(f"  {label:18s} n={len(sub):4d}  " + "  ".join(f"{k}: {excess[k] / tot:5.0%}" for k in cum)
          + f"   (excess vol at close ≈ {np.sqrt(max(tot, 0)) * 1e4:.0f} bps)")
    w("  >100% at intermediate times = overshoot that later reverses.")

    # 3. Continuation / reversal regressions
    w("\n## 3. After the open: continuation (+) or reversal (−)?  y = β·gap, clustered by date")
    for ycol, ylab in (("o30", "open→10:00"), ("rest", "10:00→close"), ("next", "next day")):
        out = []
        for lab, d in (("8-K events", E), ("controls", C), ("earnings", E[E["category"] == "earnings (2.02)"]),
                       ("bad news (gap<0)", E[E["gap"] < 0]), ("good news (gap>0)", E[E["gap"] > 0])):
            d = d.dropna(subset=[ycol])
            if len(d) < 15:
                continue
            b, se = ols_cluster(d[["gap"]].values, d[ycol].values, d["date"].astype(str).values)
            out.append(f"{lab} {fmt_coef(b, se)} n={len(d)}")
        w(f"  {ylab:12s}: " + " | ".join(out))

    # size split
    med_rank = E["size_rank"].median()
    for lab, d in (("larger half", E[E["size_rank"] <= med_rank]), ("smaller half", E[E["size_rank"] > med_rank])):
        b, se = ols_cluster(d[["gap"]].values, (d["o30"] + d["rest"]).values, d["date"].astype(str).values)
        w(f"  open→close on gap, {lab:12s}: {fmt_coef(b, se)} n={len(d)}")

    # 3b. Tradable version: enter at 10:00 in the direction of the gap
    w("\n## 3b. Tradable test: at 10:00 ET, trade in the direction of the overnight gap (bps per trade)")
    w("  Information set at entry: gap + first 30 min. Costs = round-trip, applied per trade.")
    for lab, d in (("all 8-K, |gap|>top tercile", E[E["gap"].abs() > E["gap"].abs().quantile(2 / 3)]),
                   ("earnings, all", E[E["category"] == "earnings (2.02)"]),
                   ("earnings, gap>0 only (long)", E[(E["category"] == "earnings (2.02)") & (E["gap"] > 0)]),
                   ("earnings, gap<0 only (short)", E[(E["category"] == "earnings (2.02)") & (E["gap"] < 0)]),
                   ("controls, |gap|>top tercile", C[C["gap"].abs() > C["gap"].abs().quantile(2 / 3)])):
        for hor, ycols in (("to close", ["rest"]), ("to next close", ["rest", "next"])):
            dd = d.dropna(subset=ycols)
            pnl = (np.sign(dd["gap"]) * dd[ycols].sum(axis=1)).values * 1e4
            b, se = ols_cluster(np.zeros((len(pnl), 0)), pnl, dd["date"].astype(str).values)
            hit = (pnl > 0).mean()
            w(f"  {lab:30s} {hor:14s} gross {b[0]:+6.1f} (t={b[0] / se[0]:+.2f})  net@10bps {b[0] - 10:+6.1f}  "
              f"hit {hit:.0%}  n={len(pnl)}")

    # 4. Ambiguity: early volatility relative to gap
    w("\n## 4. Ambiguity: does early volatility per unit of gap predict reversal?")
    Eb = E[E["gap"].abs() > E["gap"].abs().quantile(0.25)].copy()
    Eb["amb"] = Eb["rv30"] / Eb["gap"].abs()
    Eb["high_amb"] = Eb["amb"] > Eb["amb"].median()
    for lab, d in Eb.groupby("high_amb"):
        b, se = ols_cluster(d[["gap"]].values, d["rest"].values, d["date"].astype(str).values)
        w(f"  {'high' if lab else 'low ':4s} ambiguity: rest-of-day on gap {fmt_coef(b, se)} n={len(d)}")
    X = np.column_stack([Eb["gap"], Eb["gap"] * Eb["high_amb"]])
    b, se = ols_cluster(X, Eb["rest"].values, Eb["date"].astype(str).values)
    w(f"  interaction gap×high_amb: {fmt_coef(b, se, 2)}")

    # 4b. idea B on real data: first 5 minutes as a label
    w("\n## 4b. Does the first 5 minutes after the open predict the rest of the day?")
    for lab, d in (("8-K events", E), ("controls", C)):
        d = d.dropna(subset=["o5"])
        y = (d["day"] - d["o5"]).values
        b, se = ols_cluster(d[["gap", "o5"]].values, y, d["date"].astype(str).values)
        w(f"  {lab:10s}: rest-of-day on [gap, first5m]: gap {fmt_coef(b, se, 1)}, first5m {fmt_coef(b, se, 2)}  n={len(d)}")

    # 5. Leakage
    w("\n## 5. Leakage test: does the last hour before the close predict the overnight gap?")
    for lab, d in (("8-K events", E), ("earnings", E[E["category"] == "earnings (2.02)"]), ("controls", C)):
        d = d.dropna(subset=["pre_last60"])
        b, se = ols_cluster(d[["pre_last60"]].values, d["gap"].values, d["date"].astype(str).values)
        agree = (np.sign(d["pre_last60"]) == np.sign(d["gap"])).mean()
        w(f"  {lab:10s}: gap on prev-last-hour {fmt_coef(b, se)}  sign agreement {agree:.1%}  n={len(d)}")

    # intraday filings summary
    if len(intraday):
        w("\n## 6. Intraday 8-K filings (accepted 09:30–16:00 ET)")
        w("  " + ", ".join(f"{k}: {v}" for k, v in intraday["category"].value_counts().items()))
        share = len(intraday) / (len(intraday) + len(E))
        w(f"  Only {share:.0%} of 8-K filing-sessions are intraday: firms time disclosures outside market hours.")
    return "\n".join(lines)


def intraday_profile(intraday: pd.DataFrame) -> str:
    """Abnormal |return| and volume around intraday filings, 1-min bars."""
    spy = load_bars("SPY", "1m")
    if spy is None or intraday.empty:
        return ""
    spy_r = np.log(spy.set_index("ts")["close"]).diff()
    lags = np.arange(-30, 61)
    absr, vol, used = [], [], 0
    for ev in intraday.itertuples():
        b = load_bars(ev.ticker, "1m")
        if b is None:
            continue
        b = b.set_index("ts")
        r = np.log(b["close"]).diff() - spy_r.reindex(b.index).fillna(0)
        r[b.index.time == pd.Timestamp("09:30").time()] = np.nan
        # baseline: same firm, same minute-of-day, all other days
        mod = b.index.strftime("%H:%M")
        base_r = r.abs().groupby(mod).median()
        base_v = b["volume"].groupby(mod).median()
        t0 = ev.t.floor("min")
        if t0 not in b.index:
            continue
        i0 = b.index.get_loc(t0)
        if i0 - 30 < 0 or i0 + 60 >= len(b) or b.index[i0 - 30].date() != t0.date() or b.index[i0 + 60].date() != t0.date():
            continue
        win = b.index[i0 - 30 : i0 + 61]
        m = win.strftime("%H:%M")
        absr.append((r.loc[win].abs().values / base_r.reindex(m).values))
        vol.append(b["volume"].loc[win].values / base_v.reindex(m).values)
        used += 1
    if not used:
        return "\n## 6b. Intraday 1-min profile: no filings with a full [-30, +60] min window in 1-min data."
    A, V = np.nanmedian(np.array(absr), 0), np.nanmedian(np.array(vol), 0)
    out = [f"\n## 6b. Intraday 1-min profile around acceptance (n={used}; median ratio to same-minute baseline)"]
    for lo, hi in ((-30, -11), (-10, -1), (0, 0), (1, 2), (3, 5), (6, 15), (16, 30), (31, 60)):
        s = (lags >= lo) & (lags <= hi)
        out.append(f"  t∈[{lo:+d},{hi:+d}] min: |AR| x{np.nanmean(A[s]):.2f}   volume x{np.nanmean(V[s]):.2f}")
    return "\n".join(out)


def main():
    OUT.mkdir(exist_ok=True)
    P, intraday = build_panel()
    P.to_csv(OUT / "panel_8k.csv.gz", index=False)
    txt = report(P, intraday) + "\n" + intraday_profile(intraday)
    print(txt)
    (OUT / "event_study_8k.txt").write_text(txt + "\n")


if __name__ == "__main__":
    sys.exit(main())
