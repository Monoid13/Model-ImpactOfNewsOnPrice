"""Intra-industry information transfer from earnings announcements (2005-2026).

Run after event_study_daily.py (needs data/raw/sic.csv):   python src/long/spillover.py

Peers = same 3-digit SIC within the universe (>= 3 firms, else 2-digit), excluding
the announcer and any peer with its own earnings 8-K within +/-1 session of D.
Peer returns are equal-weighted abnormal returns (date fixed effect, as in
event_study_daily.py).

S1 transfer: peer gap_D, intra_D, d1, d2_5 on the announcer's news (R0, gap)
S2 speed: share of the transfer that is late (after day 0), by period and peer size
S3 tradable: at D close, long peers of top-quintile announcers / short peers of bottom
S4 late announcers (Thomas & Zhang 2008): for peers that announce within 2-20 sessions
   after an early announcer, does the price move they made on the early announcer's
   day (their "transfer reaction") predict their own announcement return?
   Negative = the market over-reacted to the transferred news.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_study import fmt_coef, ols_cluster  # noqa: E402
from event_study_daily import OUT, RAW, assign_events, load_prices  # noqa: E402

PERIODS = ((2005, 2009), (2010, 2014), (2015, 2019), (2020, 2023), (2024, 2026))


def main():
    np.seterr(divide="ignore", invalid="ignore")
    G, I, V, DV, vix, spy_cc = load_prices()
    cal, tick = G.index, list(G.columns)
    pos = {d: k for k, d in enumerate(cal)}
    col = {t: k for k, t in enumerate(tick)}
    fil = assign_events(cal, tick)
    Eall = fil[fil["earn"]].drop_duplicates(["ticker", "D"])
    mask = np.zeros(G.shape, dtype=bool)
    for r in Eall.itertuples():
        k = pos[r.D]
        mask[max(k - 1, 0) : k + 2, col[r.ticker]] = True
    CC = G + I
    mkt = {n: M.where(~mask).mean(axis=1) for n, M in (("g", G), ("i", I), ("c", CC))}
    AG = G.sub(mkt["g"], axis=0).to_numpy(copy=True)
    AI = I.sub(mkt["i"], axis=0).to_numpy(copy=True)
    ACC = CC.sub(mkt["c"], axis=0).to_numpy(copy=True)
    for A in (AG, AI, ACC):
        lo, hi = np.nanquantile(A, [0.001, 0.999])
        np.clip(A, lo, hi, out=A)
    dvol_rank = DV.rolling(60, min_periods=20).median().rank(axis=1, pct=True).values

    sic = pd.read_csv(RAW / "sic.csv").dropna(subset=["sic"])
    sic["s3"] = sic["sic"].astype(int).astype(str).str.zfill(4).str[:3]
    sic["s2"] = sic["s3"].str[:2]
    n3 = sic["s3"].map(sic["s3"].value_counts())
    sic["grp"] = np.where(n3 >= 4, "3:" + sic["s3"], "2:" + sic["s2"])
    grp = dict(zip(sic["ticker"], sic["grp"]))
    members = {g: [col[t] for t in d["ticker"] if t in col] for g, d in sic.groupby("grp")}

    P = pd.read_csv(OUT / "long_panel.csv.gz", parse_dates=["D"])
    M = P[(P["timing"] != "intraday") & ~P["timing_suspect"]].copy()
    rows = []
    for r in M.itertuples():
        g = grp.get(r.ticker)
        if g is None:
            continue
        k, ja = pos[r.D], col[r.ticker]
        if k + 6 >= len(cal):
            continue
        peers = [j for j in members[g] if j != ja and not mask[k, j]]
        if len(peers) < 2:
            continue
        pj = np.array(peers)
        out = {"ticker": r.ticker, "D": r.D, "year": r.year, "R0": r.R0, "gap": r.gap, "grp": g,
               "n_peers": len(pj),
               "p_gap": np.nanmean(AG[k, pj]), "p_intra": np.nanmean(AI[k, pj]),
               "p_d1": np.nanmean(ACC[k + 1, pj]), "p_d2_5": np.nanmean(np.nansum(ACC[k + 2 : k + 6, pj], axis=0))}
        small = pj[dvol_rank[k, pj] < 0.5]
        large = pj[dvol_rank[k, pj] >= 0.5]
        for lab, s in (("small", small), ("large", large)):
            out[f"p_d1_{lab}"] = np.nanmean(ACC[k + 1, s]) if len(s) else np.nan
            out[f"p_d0_{lab}"] = np.nanmean(AG[k, s] + AI[k, s]) if len(s) else np.nan
        rows.append(out)
    S = pd.DataFrame(rows).dropna(subset=["p_gap", "p_intra", "p_d1"])
    S["p_d0"] = S["p_gap"] + S["p_intra"]
    cl = lambda d: d["D"].astype(str).values  # noqa: E731
    L = [f"Announcer events with >=2 clean industry peers: {len(S):,} ({S['grp'].nunique()} industry groups; "
         f"median {S['n_peers'].median():.0f} peers)"]

    L.append("\n## S1. Information transfer: peer abnormal return on the announcer's news (slope; bps/bps)")
    for y, lab in (("p_gap", "peer open gap D"), ("p_intra", "peer open->close D"), ("p_d0", "peer day 0 total"),
                   ("p_d1", "peer next day D+1"), ("p_d2_5", "peer D+2..D+5")):
        d = S.dropna(subset=[y])
        b, se = ols_cluster(d[["R0"]].values, d[y].values, cl(d))
        bg, seg = ols_cluster(d[d.R0 > 0][["R0"]].values, d[d.R0 > 0][y].values, cl(d[d.R0 > 0]))
        bb, seb = ols_cluster(d[d.R0 < 0][["R0"]].values, d[d.R0 < 0][y].values, cl(d[d.R0 < 0]))
        L.append(f"  {lab:20s} all {fmt_coef(b, se)} | good {fmt_coef(bg, seg)} | bad {fmt_coef(bb, seb)}")
    L.append("  Peer intraday on announcer's overnight gap (does the peer catch up during day 0?):")
    b, se = ols_cluster(S[["gap", "p_gap"]].values, S["p_intra"].values, cl(S))
    L.append(f"    p_intra on [announcer gap, peer gap]: announcer gap {fmt_coef(b, se, 1)}, peer's own gap {fmt_coef(b, se, 2)}")

    L.append("\n## S2. Speed of transfer: late (D+1..D+5) share of total peer response, by period")
    for a, bnd in PERIODS:
        d = S[(S.year >= a) & (S.year <= bnd)].dropna(subset=["p_d2_5"])
        if len(d) < 100:
            continue
        coefs = {}
        for y in ("p_gap", "p_intra", "p_d1", "p_d2_5"):
            b, se = ols_cluster(d[["R0"]].values, d[y].values, cl(d))
            coefs[y] = (b[1], b[1] / se[1])
        tot = sum(v[0] for v in coefs.values())
        L.append(f"  {a}-{bnd} n={len(d):5d}  " + "  ".join(f"{k[2:]}: {v[0]:+.3f} (t={v[1]:+.1f})" for k, v in coefs.items())
                 + f"   late share (d1+d2_5)/total = {(coefs['p_d1'][0] + coefs['p_d2_5'][0]) / tot:.0%}")
    L.append("  By peer size (dollar-volume rank within universe that day):")
    for lab in ("small", "large"):
        d = S.dropna(subset=[f"p_d1_{lab}", f"p_d0_{lab}"])
        b0, s0 = ols_cluster(d[["R0"]].values, d[f"p_d0_{lab}"].values, cl(d))
        b1, s1 = ols_cluster(d[["R0"]].values, d[f"p_d1_{lab}"].values, cl(d))
        L.append(f"    {lab} peers: day 0 {fmt_coef(b0, s0)}  next day {fmt_coef(b1, s1)}  late/total {b1[1] / (b0[1] + b1[1]):.0%}")

    L.append("\n## S3. Tradable: at D close, long peers of top-quintile R0 announcers, short peers of bottom (bps)")
    S["q"] = S.groupby("year")["R0"].transform(lambda s: pd.qcut(s, 5, labels=False, duplicates="drop") + 1)
    for y in ("p_d1", "p_d2_5"):
        for qq, sgn, lab in ((5, 1, "long peers of Q5"), (1, -1, "short peers of Q1")):
            d = S[S.q == qq].dropna(subset=[y])
            b, se = ols_cluster(np.zeros((len(d), 0)), sgn * d[y].values * 1e4, cl(d))
            L.append(f"  {y:7s} {lab:18s}: {b[0]:+6.1f} (t={b[0] / se[0]:+.2f}) n={len(d)}")

    # S4 late announcers
    L.append("\n## S4. Late announcers (Thomas & Zhang 2008): does the peer's transfer reaction predict its own announcement?")
    # per-ticker sorted announcement positions -> vectorised lookup with searchsorted
    ev_pos, ev_r0 = {}, {}
    for t, g in M.assign(k=M["D"].map(pos)).sort_values("k").groupby("ticker"):
        ev_pos[t], ev_r0[t] = g["k"].to_numpy(), g["R0"].to_numpy()
    late = []
    for r in S.itertuples():
        k = pos[r.D]
        for j in members[r.grp]:
            t = tick[j]
            if t == r.ticker or t not in ev_pos:
                continue
            ks = ev_pos[t]
            i = np.searchsorted(ks, k + 2)
            if i < len(ks) and ks[i] <= k + 20:
                late.append((r.D, r.year, r.R0, AG[k, j] + AI[k, j], ev_r0[t][i]))
    late = [dict(zip(("D", "year", "early_R0", "transfer", "own_R0"), x)) for x in late]
    Lt = pd.DataFrame(late).dropna()
    if len(Lt) > 200:
        b, se = ols_cluster(Lt[["transfer", "early_R0"]].values, Lt["own_R0"].values, cl(Lt))
        L.append(f"  own announcement R0 on [peer's transfer-day return, early announcer R0]: "
                 f"transfer {fmt_coef(b, se, 1)}, early R0 {fmt_coef(b, se, 2)}  n={len(Lt):,}")
        L.append("  transfer < 0 = the late announcer's price over-reacted to the early news (reverses at its own"
                 " announcement); early R0 > 0 = early news still not fully priced.")
    txt = "\n".join(L)
    print(txt)
    (OUT / "long_spillover.txt").write_text(txt + "\n")
    S.to_csv(OUT / "long_spillover_panel.csv.gz", index=False)


if __name__ == "__main__":
    main()
