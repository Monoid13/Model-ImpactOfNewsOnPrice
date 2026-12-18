"""How different kinds of corporate news move prices: 8-K items, 2005-2026.

Run:  python src/long/item_study.py      -> results/long_items.txt

Events: 8-Ks of universe firms with exactly ONE substantive item (9.01 exhibits
ignored), no earnings item, and no earnings 8-K within +/-2 sessions (so the
reaction is not an earnings reaction). Event day and timing as in
event_study_daily.py. Reaction R0 = gap + open->close for filings outside market
hours; the full close-to-close day for intraday filings.

Per item: frequency, timing (after-close / pre-market / intraday / Friday after
the close), median |R0| relative to no-news days, mean R0 (direction), abnormal
volume, and drift (mean d1_20, and slope of d1_20 on R0), with date-clustered
standard errors.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from event_study import fmt_coef, ols_cluster  # noqa: E402
from event_study_daily import OUT  # noqa: E402
from matrices import build_mats, window  # noqa: E402

NAMES = {
    "1.01": "material agreement", "1.02": "agreement terminated", "1.03": "bankruptcy/receivership",
    "2.01": "acquisition/disposal completed", "2.03": "new debt obligation", "2.04": "debt acceleration trigger",
    "2.05": "restructuring/exit costs", "2.06": "material impairment", "3.01": "delisting notice/transfer",
    "3.02": "unregistered equity sale", "3.03": "change to security holder rights", "4.01": "auditor change",
    "4.02": "non-reliance (restatement)", "5.01": "change in control", "5.02": "officer/director change",
    "5.03": "bylaws/fiscal year change", "5.05": "code of ethics change", "5.07": "shareholder vote results",
    "7.01": "Reg FD disclosure", "8.01": "other events",
}


def main():
    m = build_mats()
    f = m.fil[(m.fil["year"] >= 2005) & ~m.fil["earn"]].copy()
    f["subst"] = f["items"].str.split(",").apply(lambda x: [i for i in x if i and i != "9.01"])
    f = f[f["subst"].str.len() == 1].copy()
    f["item"] = f["subst"].str[0]
    f = f.sort_values("t").drop_duplicates(["ticker", "D", "item"])
    rows = []
    for r in f.itertuples():
        k, j = m.pos[r.D], m.col[r.ticker]
        if k < 61 or k + 21 >= len(m.cal) or m.earn_mask[max(k - 1, 0) : k + 2, j].any():
            continue
        g, i = m.AG[k, j], m.AI[k, j]
        if not (np.isfinite(g) and np.isfinite(i)):
            continue
        R0 = g + i  # same for intraday filings: the whole announcement day close-to-close
        rows.append({"ticker": r.ticker, "D": r.D, "year": r.year, "item": r.item, "timing": r.timing,
                     "fri_night": r.file_weekday == 4 and r.timing == "after-close",
                     "R0": R0, "abvol": m.V[k, j] / m.VB[k, j],
                     # the 8-K may lag the event by up to 4 business days: include the pre-filing window
                     "car_m4_0": window(m, k, j, -4, 0),
                     "abvol_pre": np.nanmax(m.V[k - 4 : k, j]) / m.VB[k, j],
                     "d1": m.ACC[k + 1, j], "d1_20": window(m, k, j, 1, 20)})
    E = pd.DataFrame(rows).dropna(subset=["d1_20"])
    lo, hi = E["R0"].quantile([0.005, 0.995])
    E["R0"] = E["R0"].clip(lo, hi)
    E["d1_20"] = E["d1_20"].clip(*E["d1_20"].quantile([0.005, 0.995]))
    normal = np.nanmedian(np.abs(m.ACC[~m.earn_mask]))
    # normal 5-day |CAR|: from random clean firm-days
    rng = np.random.default_rng(0)
    ks, js = rng.integers(70, len(m.cal) - 30, 50_000), rng.integers(0, len(m.tick), 50_000)
    normal5 = np.nanmedian([abs(window(m, k, j, -4, 0)) for k, j in zip(ks, js) if not m.earn_mask[k, j]])
    cl = lambda d: d["D"].astype(str).values  # noqa: E731

    out = []
    for item, d in E.groupby("item"):
        if len(d) < 40:
            continue
        b0, s0 = ols_cluster(np.zeros((len(d), 0)), d["R0"].values * 1e4, cl(d))
        b1, s1 = ols_cluster(np.zeros((len(d), 0)), d["d1_20"].values * 1e4, cl(d))
        b2, s2 = ols_cluster(d[["R0"]].values, d["d1_20"].values, cl(d))
        out.append({
            "item": item, "what": NAMES.get(item, ""), "n": len(d),
            "after-close": (d["timing"] == "after-close").mean(), "intraday": (d["timing"] == "intraday").mean(),
            "Fri night": d["fri_night"].mean(),
            "|R0| x normal": d["R0"].abs().median() / normal,
            "|CAR-4,0| x normal": d["car_m4_0"].abs().median() / normal5,
            "pre-filing vol peak": (d["abvol_pre"] > d["abvol"]).mean(),
            "mean R0 bps": b0[0], "t R0": b0[0] / s0[0],
            "abvol": d["abvol"].median(),
            "drift d1_20 bps": b1[0], "t drift": b1[0] / s1[0],
            "drift slope on R0": b2[1], "t slope": b2[1] / s2[1],
        })
    T = pd.DataFrame(out).sort_values("|R0| x normal", ascending=False)
    pd.set_option("display.width", 250)
    L = [f"Single-item, non-earnings 8-Ks (2005-2026), clean of earnings within +/-2 sessions: {len(E):,} events, "
         f"{E['ticker'].nunique()} firms. Normal median |abnormal daily return| = {normal * 1e4:.0f} bps.\n"]
    fmt = {c: "{:.0%}".format for c in ("after-close", "intraday", "Fri night", "pre-filing vol peak")}
    L.append(T.to_string(index=False, formatters={**fmt, **{c: "{:.2f}".format for c in ("|R0| x normal", "|CAR-4,0| x normal", "abvol",
             "drift slope on R0")}, **{c: "{:+.1f}".format for c in ("mean R0 bps", "t R0", "drift d1_20 bps",
             "t drift", "t slope")}}))

    # strategic timing: are value-destroying items filed at low-attention times?
    L.append("\n## Strategic timing: mean announcement return by filing time (all single-item non-earnings 8-Ks)")
    for lab, d in (("intraday", E[E.timing == "intraday"]), ("pre-market", E[E.timing == "pre-market"]),
                   ("after-close Mon-Thu", E[(E.timing == "after-close") & ~E.fri_night]),
                   ("Friday after close", E[E.fri_night])):
        b, s = ols_cluster(np.zeros((len(d), 0)), d["R0"].values * 1e4, cl(d))
        L.append(f"  {lab:22s} mean R0 {b[0]:+6.1f} bps (t={b[0] / s[0]:+.2f})  n={len(d):,}")
    L.append("  Lower mean return for Friday-night filings = worse news is released when attention is low"
             " (deHaan, Shevlin & Thornock).")

    # drift by direction across all items
    L.append("\n## Drift after non-earnings news (all items pooled): d1_20 on R0")
    for lab, d in (("good R0>0", E[E.R0 > 0]), ("bad R0<0", E[E.R0 < 0])):
        b, s = ols_cluster(d[["R0"]].values, d["d1_20"].values, cl(d))
        L.append(f"  {lab}: {fmt_coef(b, s)}  n={len(d):,}")
    txt = "\n".join(L)
    print(txt)
    (OUT / "long_items.txt").write_text(txt + "\n")
    E.to_csv(OUT / "long_items_panel.csv.gz", index=False)


if __name__ == "__main__":
    main()
