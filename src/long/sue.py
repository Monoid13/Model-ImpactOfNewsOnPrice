"""Fundamental earnings surprise (SUE from SEC XBRL) vs the price reaction, 2010-2026.

Run after fetch_xbrl.py and event_study_daily.py:   python src/long/sue.py

SUE (Bernard & Thomas 1990; seasonal random walk):
    dEPS_q = EPS_q - EPS_{q-4}           (quarterly diluted EPS, basic if missing)
    SUE_q  = dEPS_q / std(dEPS over the previous 4-8 quarters)
Scale-free, so it does not need split-consistent prices. Ranked into deciles within
each calendar quarter (robust to outliers and residual split noise).

Matching: the first overnight, timing-consistent earnings 8-K of the firm whose
event day D falls 1-100 days after the fiscal quarter end.

Tests
  U1 price reaction R0 by SUE decile: does the market respond to the fundamental news?
  U2 classic PEAD: drift (d1..d60) by SUE decile, top minus bottom, by period
  U3 horse race: d1_20 / d1_60 on [SUE rank, R0 rank] (Brandt et al. 2008: EAR beats SUE)
  U4 disagreement: good fundamentals but negative price reaction (and the reverse). Who is right?
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from event_study import fmt_coef, ols_cluster  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "results"
PERIODS = ((2010, 2014), (2015, 2019), (2020, 2023), (2024, 2026))


def build_sue() -> pd.DataFrame:
    x = pd.read_csv(RAW / "xbrl_eps.csv", parse_dates=["start", "end"])
    x["days"] = (x["end"] - x["start"]).dt.days
    x = x[(x["days"] >= 80) & (x["days"] <= 100)]  # quarterly durations only
    x["pref"] = (x["concept"] == "EarningsPerShareDiluted").astype(int)
    x = x.sort_values("pref", ascending=False).drop_duplicates(["cik", "end"])
    out = []
    for cik, g in x.sort_values("end").groupby("cik"):
        g = g.set_index("end")["val"]
        ends = g.index
        d = {}
        for e in ends:
            prev = ends[(ends >= e - pd.Timedelta(days=380)) & (ends <= e - pd.Timedelta(days=350))]
            if len(prev):
                d[e] = g[e] - g[prev[-1]]
        if len(d) < 6:
            continue
        de = pd.Series(d).sort_index()
        sd = de.shift(1).rolling(8, min_periods=4).std()
        s = pd.DataFrame({"cik": cik, "end": de.index, "eps": g.reindex(de.index).values, "deps": de.values,
                          "sue": (de / sd).values})
        out.append(s)
    S = pd.concat(out).replace([np.inf, -np.inf], np.nan).dropna(subset=["sue"])
    S["sue"] = S["sue"].clip(-20, 20)
    return S


def main():
    S = build_sue()
    sic = pd.read_csv(RAW / "sic.csv")[["ticker", "cik"]]
    S = S.merge(sic, on="cik")
    P = pd.read_csv(OUT / "long_panel.csv.gz", parse_dates=["D"])
    M = P[(P["timing"] != "intraday") & ~P["timing_suspect"]].copy()
    for c in ("R0", "d1", "d2_5", "d6_20", "d21_60"):
        M[c] = M[c].clip(*M[c].quantile([0.005, 0.995]))
    M["d1_5"] = M["d1"] + M["d2_5"]
    M["d1_20"] = M["d1_5"] + M["d6_20"]
    M["d1_60"] = M["d1_20"] + M["d21_60"]

    # match each fiscal quarter to the first earnings event 1-100 days after quarter end
    M = M.sort_values("D")
    rows = []
    ev = {t: g[["D"]].assign(i=g.index) for t, g in M.groupby("ticker")}
    for r in S.itertuples():
        g = ev.get(r.ticker)
        if g is None:
            continue
        lag = (g["D"] - r.end).dt.days
        hit = g[(lag >= 1) & (lag <= 100)]
        if len(hit):
            rows.append((hit["i"].iloc[0], r.sue, r.deps, r.end))
    J = pd.DataFrame(rows, columns=["i", "sue", "deps", "end"]).drop_duplicates("i").set_index("i")
    E = M.join(J, how="inner")
    E["qtr"] = E["end"].dt.to_period("Q")
    E["sue_dec"] = E.groupby("qtr")["sue"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) + 1)
    E["sue_rank"] = E.groupby("qtr")["sue"].rank(pct=True) - 0.5
    E["r0_rank"] = E.groupby("qtr")["R0"].rank(pct=True) - 0.5
    E = E[E["year"] >= 2010]
    cl = lambda d: d["D"].astype(str).values  # noqa: E731
    L = [f"Earnings events with XBRL SUE: {len(E):,} ({E['ticker'].nunique()} firms, {E['year'].min()}-{E['year'].max()})"]
    L.append(f"  rank correlation SUE vs R0: {E['sue'].rank().corr(E['R0'].rank()):.3f}")

    L.append("\n## U1/U2. By SUE decile: announcement reaction and drift (abnormal, bps)")
    tab = E.groupby("sue_dec")[["R0", "d1", "d1_5", "d1_20", "d1_60"]].mean().mul(1e4).round(0)
    tab["n"] = E.groupby("sue_dec").size()
    L.append(tab.to_string())
    L.append("  Top minus bottom SUE decile (t, clustered by date):")
    for y in ("R0", "d1", "d1_5", "d1_20", "d1_60"):
        d = E[E["sue_dec"].isin([1, 10])].dropna(subset=[y])
        b, se = ols_cluster((d[["sue_dec"]] == 10).astype(float).values, d[y].values * 1e4, cl(d))
        L.append(f"    {y:6s}: {b[1]:+7.1f} bps (t={b[1] / se[1]:+.2f})")
    L.append("  By period, D10-D1 for d1_60 (classic PEAD) and R0:")
    for a, b_ in PERIODS:
        d = E[(E.year >= a) & (E.year <= b_) & E["sue_dec"].isin([1, 10])].dropna(subset=["d1_60"])
        x = (d[["sue_dec"]] == 10).astype(float).values
        b1, s1 = ols_cluster(x, d["d1_60"].values * 1e4, cl(d))
        b0, s0 = ols_cluster(x, d["R0"].values * 1e4, cl(d))
        L.append(f"    {a}-{b_}: R0 {b0[1]:+6.0f} (t={b0[1] / s0[1]:+.1f})   d1_60 {b1[1]:+6.0f} (t={b1[1] / s1[1]:+.1f})  n={len(d)}")

    L.append("\n## U3. Horse race: drift on [SUE rank, R0 rank] (ranks in [-0.5, 0.5]; coefficient = top-minus-bottom, bps)")
    for y in ("d1", "d1_5", "d1_20", "d1_60"):
        d = E.dropna(subset=[y])
        b, se = ols_cluster(d[["sue_rank", "r0_rank"]].values, d[y].values * 1e4, cl(d))
        L.append(f"  {y:6s}: SUE {fmt_coef(b, se, 1)}   R0 {fmt_coef(b, se, 2)}")
    for a, b_ in PERIODS:
        d = E[(E.year >= a) & (E.year <= b_)].dropna(subset=["d1_20"])
        b, se = ols_cluster(d[["sue_rank", "r0_rank"]].values, d["d1_20"].values * 1e4, cl(d))
        L.append(f"    {a}-{b_} d1_20: SUE {fmt_coef(b, se, 1)}   R0 {fmt_coef(b, se, 2)}")

    L.append("\n## U4. Disagreement between fundamentals and price (top/bottom 30% within quarter)")
    hiS, loS = E["sue_rank"] > 0.2, E["sue_rank"] < -0.2
    hiR, loR = E["r0_rank"] > 0.2, E["r0_rank"] < -0.2
    for lab, msk in (("good SUE, good price", hiS & hiR), ("good SUE, BAD price", hiS & loR),
                     ("bad SUE, GOOD price", loS & hiR), ("bad SUE, bad price", loS & loR)):
        d = E[msk].dropna(subset=["d1_60"])
        parts = []
        for y in ("R0", "d1_5", "d1_20", "d1_60"):
            b, se = ols_cluster(np.zeros((len(d), 0)), d[y].values * 1e4, cl(d))
            parts.append(f"{y} {b[0]:+6.0f} (t={b[0] / se[0]:+.1f})")
        L.append(f"  {lab:22s} n={len(d):5d}  " + "  ".join(parts))
    L.append("  If drift follows SUE when they disagree, the price reaction was wrong (fundamentals win);"
             " if it follows R0, the market knew something EPS did not show (e.g. guidance).")
    txt = "\n".join(L)
    print(txt)
    (OUT / "long_sue.txt").write_text(txt + "\n")
    E.to_csv(OUT / "long_sue_panel.csv.gz", index=False)


if __name__ == "__main__":
    main()
