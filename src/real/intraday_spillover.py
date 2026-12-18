"""Intraday propagation clock: how fast do industry peers absorb an announcer's
earnings news during the trading day?  (5-minute bars, Oct-Dec 2026)

Run:  python src/real/intraday_spillover.py   (needs data/raw/bars_5m, sic.csv, filings.csv)

For each overnight earnings 8-K (announcer A, session D), peers = same industry
group (3-digit SIC, else 2-digit) with no 8-K of their own on D-1/D. For each
checkpoint h in {open, 09:35, 09:45, 10:00, 10:30, 11:00, 12:00, 14:00, close}:
    peer CAR(prev close -> h) = equal-weighted peer return minus the same-time
    mean of all control firms (date-time fixed effect)
and regress it on A's overnight gap. The slope path b(h) is the transfer clock;
b(h)/b(close) is the share absorbed by h. A slope that keeps rising after the
open means peers adjust slowly: the announcer's gap, known at 09:30, predicts
the peers' move later in the day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from event_study import RAW, OUT, TZ, fmt_coef, load_bars, ols_cluster

CHECK = ["09:30", "09:35", "09:45", "10:00", "10:30", "11:00", "12:00", "14:00", "16:00"]


def price_grid(b: pd.DataFrame) -> pd.DataFrame:
    """Per date: open, and the close of the bar ending at each checkpoint."""
    t = b["ts"].dt.strftime("%H:%M")
    out = pd.DataFrame({"09:30": b.groupby("date")["open"].first(), "16:00": b.groupby("date")["close"].last()})
    for hhmm in CHECK[1:-1]:
        start = (pd.Timestamp(hhmm) - pd.Timedelta(minutes=5)).strftime("%H:%M")
        out[hhmm] = b[t == start].set_index("date")["close"]
    out["prev_close"] = out["16:00"].shift(1)
    return out


def main():
    sic = pd.read_csv(RAW / "sic.csv").dropna(subset=["sic"])
    sic["s3"] = sic["sic"].astype(int).astype(str).str.zfill(4).str[:3]
    n3 = sic["s3"].map(sic["s3"].value_counts())
    sic["grp"] = np.where(n3 >= 4, "3:" + sic["s3"], "2:" + sic["s3"].str[:2])
    grp = dict(zip(sic["ticker"], sic["grp"]))

    # cumulative log return prev close -> checkpoint, per ticker x date
    cars = {}
    for t in grp:
        b = load_bars(t)
        if b is None:
            continue
        g = price_grid(b)
        cars[t] = pd.DataFrame({h: np.log(g[h] / g["prev_close"]) for h in CHECK})
    tick = list(cars)
    print(f"firms with 5-min bars and SIC: {len(tick)}")

    fil = pd.read_csv(RAW / "filings.csv")
    fil["t"] = pd.to_datetime(fil["accepted_utc"], utc=True).dt.tz_convert(TZ)
    dates = sorted(set().union(*[set(c.index) for c in cars.values()]))
    darr = np.array(dates)
    # session each filing affects (overnight -> next session; intraday -> same session)
    contaminated, events = set(), []
    for f in fil.itertuples():
        d, hhmm = f.t.date(), f.t.strftime("%H:%M")
        if "09:30" <= hhmm < "16:00":
            i = np.searchsorted(darr, d)
        else:
            i = np.searchsorted(darr, d, side="right" if hhmm >= "16:00" else "left")
        if i >= len(darr):
            continue
        D = darr[i]
        contaminated.update({(f.ticker, D), (f.ticker, darr[i - 1]) if i else (f.ticker, D)})
        if "2.02" in str(f.items).split(",") and not ("09:30" <= hhmm < "16:00"):
            events.append((f.ticker, D))
    events = sorted(set(events))

    # date-time fixed effect from control firm-days
    long = pd.concat({t: c for t, c in cars.items()}, names=["ticker", "date"]).reset_index()
    long["clean"] = [(t, d) not in contaminated for t, d in zip(long["ticker"], long["date"])]
    for h in CHECK:
        lo, hi = long[h].quantile([0.001, 0.999])
        long[h] = long[h].clip(lo, hi)
    fe = long[long["clean"]].groupby("date")[CHECK].mean()
    ab = long.set_index(["ticker", "date"])[CHECK] - fe.reindex(long["date"]).set_axis(
        pd.MultiIndex.from_frame(long[["ticker", "date"]]))
    members = {}
    for t in tick:
        members.setdefault(grp[t], []).append(t)

    rows = []
    for a, D in events:
        if (a, D) not in ab.index or a not in grp:
            continue
        peers = [p for p in members[grp[a]] if p != a and (p, D) not in contaminated and (p, D) in ab.index]
        if len(peers) < 2:
            continue
        pv = ab.loc[[(p, D) for p in peers]].mean()
        rows.append({"ann": a, "D": D, "gap": ab.loc[(a, D), "09:30"], "n_peers": len(peers),
                     **{f"peer_{h}": pv[h] for h in CHECK}})
    S = pd.DataFrame(rows).dropna()
    L = [f"Overnight earnings announcers with >=2 clean peers: {len(S)} (median {S['n_peers'].median():.0f} peers), "
         f"{S['D'].min()} to {S['D'].max()}"]
    L.append("\n## Peer CAR (prev close -> h) on announcer's overnight gap: the transfer clock")
    final = None
    res = []
    for h in CHECK:
        b, se = ols_cluster(S[["gap"]].values, S[f"peer_{h}"].values, S["D"].astype(str).values)
        res.append((h, b[1], se[1]))
    final = res[-1][1]
    for h, b, se in res:
        L.append(f"  {h}: slope {b:+.4f} (t={b / se:+.2f})   share of close-to-close transfer: {b / final:5.0%}")
    # tradable: peer return 09:35 -> close on announcer gap (info known at 09:30)
    S["peer_post"] = S["peer_16:00"] - S["peer_09:35"]
    S["peer_pre"] = S["peer_09:35"]
    b, se = ols_cluster(S[["gap", "peer_pre"]].values, S["peer_post"].values, S["D"].astype(str).values)
    L.append(f"\n  peer 09:35->close on [announcer gap, peer's own move to 09:35]: announcer gap {fmt_coef(b, se, 1)}, "
             f"peer own {fmt_coef(b, se, 2)}")
    for lab, d in (("good (gap>0)", S[S.gap > 0]), ("bad (gap<0)", S[S.gap < 0])):
        b, se = ols_cluster(d[["gap"]].values, d["peer_post"].values, d["D"].astype(str).values)
        L.append(f"  {lab}: peer 09:35->close on announcer gap {fmt_coef(b, se)} n={len(d)}")
    txt = "\n".join(L)
    print(txt)
    (OUT / "intraday_spillover.txt").write_text(txt + "\n")
    S.to_csv(OUT / "intraday_spillover_panel.csv", index=False)


if __name__ == "__main__":
    main()
