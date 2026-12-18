"""Year-by-year diagnostics and figures for the long-sample study.

Run after event_study_daily.py:   python src/long/robustness.py

1. Day-0 continuation net of open-price noise: per year, slope(intra ~ gap) on
   earnings days minus the same slope on no-news control days. Open-price error
   biases both slopes equally negative, so the difference isolates the news effect.
2. Post-day-0 drift (d1, d1_5) on R0 by year, good vs bad news.
3. Speed: median share of the day-0 reaction already in the opening gap, by year.
Figures: results/fig_long_*.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from event_study import fmt_coef, ols_cluster  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def slope(d, y, x):
    d = d.dropna(subset=[x, y])
    if len(d) < 30:
        return np.nan, np.nan
    X = np.column_stack([np.ones(len(d)), d[x]])
    b = np.linalg.lstsq(X, d[y], rcond=None)[0]
    e = d[y] - X @ b
    se = np.sqrt(np.sum(e**2) / (len(d) - 2) / np.sum((d[x] - d[x].mean()) ** 2))
    return b[1], se


def main():
    P = pd.read_csv(OUT / "long_panel.csv.gz", parse_dates=["D"])
    C = pd.read_csv(OUT / "long_controls.csv.gz")
    for df in (P, C):
        for c in ("gap", "intra", "d1", "d2_5"):
            lo, hi = df[c].quantile([0.005, 0.995])
            df[c] = df[c].clip(lo, hi)
    M = P[(P["timing"] != "intraday") & ~P["timing_suspect"]].copy()
    M["d1_5"] = M["d1"] + M["d2_5"]
    L = []

    # 1. day-0 continuation net of open noise
    rows = []
    for yr in sorted(M["year"].unique()):
        for sign, lab in ((1, "good"), (-1, "bad")):
            e = M[(M["year"] == yr) & (np.sign(M["gap"]) == sign)]
            c = C[(C["year"] == yr) & (np.sign(C["gap"]) == sign)]
            c = c[c["gap"].abs() > c["gap"].abs().quantile(0.8)]  # comparable (large) gaps
            be, se_e = slope(e, "intra", "gap")
            bc, se_c = slope(c, "intra", "gap")
            rows.append({"year": yr, "news": lab, "event": be, "control": bc, "net": be - bc,
                         "se": np.sqrt(se_e**2 + se_c**2), "n": len(e)})
    R = pd.DataFrame(rows)
    L.append("## R1. Day-0 continuation (open->close on gap), event minus no-news control slope, by year")
    piv = R.pivot(index="year", columns="news", values="net").round(3)
    L.append(piv.to_string())
    for lab in ("good", "bad"):
        s = R[R["news"] == lab]["net"].dropna()
        t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
        rank = (s.rank(ascending=False)[R[(R["news"] == lab)]["year"].values == 2026]).iloc[0] if 2026 in R["year"].values else np.nan
        L.append(f"  {lab}: mean net slope {s.mean():+.3f} (t across {len(s)} yrs {t:+.2f}); "
                 f"2026 = {R[(R.news == lab) & (R.year == 2026)]['net'].iloc[0]:+.3f}, rank {int(rank)} of {len(s)}")

    # 2. pooled net day-0 continuation with clustered SEs
    E2 = M.assign(ev=1.0)
    C2 = C[C["gap"].abs() > C["gap"].abs().quantile(0.8)].assign(ev=0.0, D=lambda d: d["k"].astype(str))
    for sign, lab in ((1, "good"), (-1, "bad")):
        d = pd.concat([E2[np.sign(E2.gap) == sign][["gap", "intra", "ev", "D"]],
                       C2[np.sign(C2.gap) == sign][["gap", "intra", "ev", "D"]]])
        X = np.column_stack([d["gap"], d["gap"] * d["ev"], d["ev"]])
        b, se = ols_cluster(X, d["intra"].values, d["D"].astype(str).values)
        L.append(f"  pooled {lab}: gap×event (news-specific day-0 continuation) {fmt_coef(b, se, 2)}")

    # 3. speed by year
    M["open_share"] = M["gap"].abs() / (M["gap"].abs() + M["intra"].abs())
    sp = M.groupby("year")["open_share"].median()
    big = M[M["gap"].abs() > M.groupby("year")["gap"].transform(lambda s: s.abs().quantile(0.5))]
    sp_big = big.groupby("year").apply(lambda g: g["gap"].abs().sum() / (g["gap"] + g["intra"]).abs().sum())
    L.append("\n## R2. Speed: median |gap|/(|gap|+|intra|) by year: " + ", ".join(f"{y}: {v:.0%}" for y, v in sp.items()))
    b = np.polyfit(sp.index, sp.values, 1)[0]
    L.append(f"  linear trend {b * 10:+.1%} per decade")

    txt = "\n".join(L)
    print(txt)
    (OUT / "long_robustness.txt").write_text(txt + "\n")

    # ---------- figures
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    ax.plot(sp.index, sp.values * 100, color=BLUE, lw=2, marker="o", ms=4, mec="white", mew=1)
    ax.plot(sp.index, np.polyval(np.polyfit(sp.index, sp.values * 100, 1), sp.index), color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_ylabel("% of day-0 move in the opening gap (median)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Earnings news is increasingly priced before the open", loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, f"Overnight earnings 8-Ks, timing-consistent, n={len(M):,}; |gap|/(|gap|+|open→close|).",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_long_speed.png")

    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    for lab, col, off in (("good", BLUE, -0.18), ("bad", ORANGE, 0.18)):
        r = R[R["news"] == lab]
        ax.errorbar(r["year"] + off, r["net"], yerr=1.96 * r["se"], fmt="o", color=col, ms=4, lw=1, capsize=0,
                    label=f"{'good' if lab == 'good' else 'bad'} news (gap {'>' if lab == 'good' else '<'} 0)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvspan(2025.5, 2026.5, color=GRID, zorder=0)
    ax.annotate("intraday study\nseason", (2026, ax.get_ylim()[1] * 0.85), ha="center", fontsize=8, color=INK2)
    ax.set_ylabel("slope: open→close on gap\n(event minus no-news days)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Continuation after the open in most years; 2026 is typical", loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, "Positive = continuation after the open. Event minus no-news slope removes open-price noise but is an upper\n"
             "bound (no-news gaps also revert for liquidity reasons). Whiskers: 95% CI.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig_long_day0_continuation.png")


if __name__ == "__main__":
    main()
