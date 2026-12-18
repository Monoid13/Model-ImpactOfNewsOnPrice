"""Who trades on news? Short selling around earnings announcements (FINRA Reg SHO, 2018-2026).

Run after fetch_shortvol.py and event_study_daily.py:   python src/long/shortvol_study.py

Short ratio SR = short volume / total volume reported to FINRA (off-exchange trades).
Abnormal SR = SR minus the firm's own mean SR over sessions -60..-20 before the
event (firm-specific level differences and market makers' steady short share net out).

S1 Anticipation (Christophe, Ferri & Angel 2004): does abnormal shorting in days -5..-1
   predict the DIRECTION of the announcement reaction R0?  (vs. pre-event total
   volume, which predicted only its size: section 13 of the findings)
S2 Processing (Engelberg, Reed & Ringgenberg 2012): does shorting on the reaction day
   (D) and the day after predict the post-announcement drift, beyond R0?
S3 General: does a firm's abnormal SR today predict its next-day and next-5-day
   abnormal return (all firm-days)? Extremes vs the middle (Zhu 2024).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_study import fmt_coef, ols_cluster  # noqa: E402
from matrices import build_mats, window  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "results"


def main():
    sv = pd.read_csv(RAW / "shortvol.csv.gz", parse_dates=["date"])
    sv = sv[sv["total"] > 0]
    sv["sr"] = (sv["short"] / sv["total"]).clip(0, 1)
    SR = sv.pivot_table(index="date", columns="ticker", values="sr")
    m = build_mats()
    SR = SR.reindex(index=m.cal, columns=m.tick)
    base = SR.rolling(41, min_periods=25).mean().shift(20)  # sessions -60..-20
    ab = (SR - base).to_numpy()
    sd = SR.rolling(41, min_periods=25).std().shift(20).to_numpy()

    P = pd.read_csv(OUT / "long_panel.csv.gz", parse_dates=["D"])
    M = P[(P.timing != "intraday") & ~P.timing_suspect & (P.D >= "2018-09-01")].copy()
    rows = []
    for r in M.itertuples():
        k, j = m.pos.get(r.D), m.col.get(r.ticker)
        if k is None or j is None or k + 21 >= len(m.cal):
            continue
        pre = np.nanmean(ab[k - 5 : k, j])
        rows.append({"ticker": r.ticker, "D": r.D, "year": r.year, "R0": r.R0, "pre_sr": pre,
                     "pre_sr_z": pre / sd[k, j] if sd[k, j] > 0 else np.nan,
                     "d0_sr": ab[k, j], "d1_sr": ab[k + 1, j], "abvol": r.abvol, "pre5": r.pre5,
                     "d2_5": window(m, k, j, 2, 5), "d2_20": window(m, k, j, 2, 20), "d1": m.ACC[k + 1, j],
                     "d1_20": window(m, k, j, 1, 20)})
    E = pd.DataFrame(rows).dropna(subset=["pre_sr", "d0_sr"])
    for c in ("R0", "d1", "d2_5", "d2_20", "d1_20"):
        E[c] = E[c].clip(*E[c].quantile([0.005, 0.995]))
    for c in ("pre_sr", "pre_sr_z", "d0_sr", "d1_sr"):
        E[c] = E[c].clip(*E[c].quantile([0.01, 0.99]))
    z = lambda s: (s - s.mean()) / s.std()  # noqa: E731
    cl = lambda d: d["D"].astype(str).values  # noqa: E731
    L = [f"Earnings events with FINRA short volume: {len(E):,} ({E['ticker'].nunique()} firms, "
         f"{E['D'].min().date()}..{E['D'].max().date()}); mean short ratio {sv['sr'].mean():.1%}"]

    L.append("\n## S1. Anticipation: does pre-announcement abnormal shorting (days -5..-1) predict the reaction?")
    b, se = ols_cluster(z(E[["pre_sr"]]).values, E["R0"].values * 1e4, cl(E))
    L.append(f"  R0 (bps) on z(pre abnormal SR): {fmt_coef(b, se)}   (negative = shorts anticipate bad news)")
    d = E.dropna(subset=["pre5"])
    b2, se2 = ols_cluster(np.column_stack([z(d["pre_sr"]), d["pre5"] * 1e4]), d["R0"].values * 1e4, cl(d))
    L.append(f"  ... controlling for the prior 5-day abnormal return (shorts lean against run-ups): "
             f"SR {fmt_coef(b2, se2, 1)}  pre5 {fmt_coef(b2, se2, 2)}")
    L.append(f"  corr(pre abnormal SR, pre 5-day return) = {d['pre_sr'].corr(d['pre5']):+.3f}")
    b, se = ols_cluster(z(E[["pre_sr"]]).values, (E["R0"] < 0).astype(float).values, cl(E))
    L.append(f"  P(bad news) on z(pre abnormal SR):  {fmt_coef(b, se)}")
    b, se = ols_cluster(z(E[["pre_sr"]]).values, E["R0"].abs().values * 1e4, cl(E))
    L.append(f"  |R0| (bps) on z(pre abnormal SR):  {fmt_coef(b, se)}   (size, not direction)")
    E["pre_q"] = pd.qcut(E["pre_sr"], 5, labels=False) + 1
    t = E.groupby("pre_q").agg(pre_sr=("pre_sr", "mean"), R0_bps=("R0", "mean"), bad_share=("R0", lambda s: (s < 0).mean()),
                               n=("R0", "size"))
    t["pre_sr"] = (t["pre_sr"] * 100).round(2)
    t["R0_bps"] = (t["R0_bps"] * 1e4).round(1)
    t["bad_share"] = t["bad_share"].round(3)
    L.append("  by quintile of pre-event abnormal SR (percentage points):")
    L.append(t.to_string())

    L.append("\n## S2. Processing: does shorting on/after the reaction day predict the drift? (controls: R0)")
    for y in ("d2_5", "d2_20"):
        d = E.dropna(subset=[y, "d1_sr"])
        X = np.column_stack([d["R0"] * 1e4, z(d["d0_sr"]), z(d["d1_sr"])])
        b, se = ols_cluster(X, d[y].values * 1e4, cl(d))
        L.append(f"  {y:5s} (bps) on [R0, z(SR day 0), z(SR day 1)]: SR0 {fmt_coef(b, se, 2)}  SR1 {fmt_coef(b, se, 3)}")
    for lab, d in (("bad news R0<0", E[E.R0 < 0]), ("good news R0>0", E[E.R0 > 0])):
        d = d.dropna(subset=["d2_20", "d1_sr"])
        X = np.column_stack([d["R0"] * 1e4, z(d["d1_sr"])])
        b, se = ols_cluster(X, d["d2_20"].values * 1e4, cl(d))
        L.append(f"  {lab:14s}: d2_20 on z(SR day 1): {fmt_coef(b, se, 2)}  n={len(d)}")
    L.append("  How do shorts respond to the news itself? abnormal SR on day 0 / day 1 by R0 sign (pp):")
    for lab, d in (("bad", E[E.R0 < 0]), ("good", E[E.R0 > 0])):
        L.append(f"    {lab}: day0 {d['d0_sr'].mean() * 100:+.2f}  day1 {d['d1_sr'].mean() * 100:+.2f}")

    # S3 all firm-days: abnormal SR today -> next-day and next-5-day abnormal return
    L.append("\n## S3. All firm-days (no events within +/-1): abnormal SR today -> future abnormal returns")
    k0 = m.pos[SR.index[SR.notna().any(axis=1)][0]] + 61
    rng = np.random.default_rng(0)
    K = rng.integers(k0, len(m.cal) - 7, 300_000)
    J = rng.integers(0, len(m.tick), 300_000)
    keep = ~m.earn_mask[K, J]
    K, J = K[keep], J[keep]
    df = pd.DataFrame({"k": K, "sr": ab[K, J], "r0": m.ACC[K, J], "r1": m.ACC[K + 1, J],
                       "r5": [window(m, k, j, 1, 5) for k, j in zip(K, J)]}).dropna()
    df["sr"] = df["sr"].clip(*df["sr"].quantile([0.01, 0.99]))
    for y in ("r1", "r5"):
        b, se = ols_cluster(z(df[["sr"]]).values, df[y].values * 1e4, df["k"].astype(str).values)
        L.append(f"  {y} (bps) on z(abnormal SR): {fmt_coef(b, se)}  n={len(df):,}")
        b, se = ols_cluster(np.column_stack([z(df["sr"]), df["r0"] * 1e4]), df[y].values * 1e4, df["k"].astype(str).values)
        L.append(f"     + control for same-day return (reversal): SR {fmt_coef(b, se, 1)}  r0 {fmt_coef(b, se, 2)}")
    df["q"] = pd.qcut(df["sr"], 10, labels=False) + 1
    t = df.groupby("q")[["r1", "r5"]].mean().mul(1e4).round(1)
    L.append("  next-day / next-5-day abnormal return by decile of abnormal SR (bps; pooled deciles):")
    L.append(t.T.to_string())
    txt = "\n".join(L)
    print(txt)
    (OUT / "long_shortvol.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
