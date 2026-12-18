"""Results and figures for the report.

Usage:  python src/analysis.py      ->  results/summary.txt, figures/*.png

Main sample: announcements released outside trading hours whose volume did not peak
the day before (otherwise the news probably came out before the 8-K was filed).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PERIODS = [(2005, 2009), (2010, 2014), (2015, 2019), (2020, 2026)]
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def ols(x, y, clusters):
    """Slope of y on x with standard errors clustered by date (announcements bunch up in
    earnings season, so ordinary standard errors would be too small)."""
    X = np.column_stack([np.ones(len(x)), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = sum(np.outer(X[g].T @ e[g], X[g].T @ e[g]) for g in pd.Series(range(len(y))).groupby(clusters).indices.values())
    se = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))
    return b[1], se[1]


def mean_t(y, clusters):
    """Mean of y with a date-clustered standard error."""
    e = y - y.mean()
    meat = sum(e[g].sum() ** 2 for g in pd.Series(range(len(y))).groupby(clusters).indices.values())
    se = np.sqrt(meat) / len(y)
    return y.mean(), se


def main():
    out = []
    E = pd.read_csv(ROOT / "data" / "events.csv")
    for c in ["gap", "intraday", "R0", "d1", "d1_5", "d1_20", "d1_60"]:
        E[c] = E[c].clip(*E[c].quantile([0.005, 0.995]))  # limit the influence of extreme days
    out.append(f"Earnings announcements: {len(E):,} from {E['ticker'].nunique()} firms, {E['year'].min()}-{E['year'].max()}")
    tab = pd.crosstab(pd.cut(E["year"], [2004, 2009, 2014, 2019, 2026], labels=["2005-09", "2010-14", "2015-19", "2020-26"]),
                      E["timing"], normalize="index").round(2)
    out.append("\nWhen companies release earnings (share of announcements):\n" + tab.to_string())

    M = E[(E["timing"] != "during trading") & ~E["early_volume"]].copy()
    out.append(f"\nMain sample (released outside trading hours, timing checked): {len(M):,}")

    # 1. Speed: how much of the day-0 move is already in the opening price?
    M["open_share"] = M["gap"].abs() / (M["gap"].abs() + M["intraday"].abs())
    speed = M.groupby("year")["open_share"].median()
    trend = np.polyfit(speed.index, speed.values, 1)[0]
    out.append("\n1. Share of the announcement-day move already in the opening price (median by year):")
    out.append("   " + ", ".join(f"{y}: {v:.0%}" for y, v in speed.items()))
    out.append(f"   trend: {trend * 10:+.1%} per decade")

    # 2. Drift after the announcement day, by size of the reaction
    M["q"] = M.groupby("year")["R0"].transform(lambda s: pd.qcut(s, 5, labels=False) + 1)
    drift = M.groupby("q")[["R0", "d1", "d1_5", "d1_20", "d1_60"]].mean() * 1e4
    out.append("\n2. Average abnormal return (bps) by quintile of the announcement-day reaction R0:")
    out.append(drift.round(0).to_string())

    # 3. Good vs bad news, by period: slope of 20-day drift on the announcement reaction
    out.append("\n3. Slope of the 20-day drift on R0 (positive = prices keep moving in the same direction):")
    slopes = []
    for a, b in PERIODS:
        for news, d in (("good", M[(M.R0 > 0) & M.year.between(a, b)]), ("bad", M[(M.R0 < 0) & M.year.between(a, b)])):
            d = d.dropna(subset=["d1_20"])
            s, se = ols(d["R0"].values, d["d1_20"].values, d["D"].values)
            slopes.append((f"{a}-{b}", news, s, se))
            out.append(f"   {a}-{b} {news:4s} news: {s:+.3f} (t = {s / se:+.1f}, n = {len(d):,})")

    # 4. Placebo: big moves on days without news. If survivorship bias created the drift,
    #    these would drift too.
    P = pd.read_csv(ROOT / "data" / "placebo.csv")
    P = P[P["R0"].abs() > P["R0"].abs().quantile(0.9)]
    out.append("\n4. Placebo, biggest 10% of moves on days with no earnings news (slope of 20-day drift):")
    for news, d in (("up", P[P.R0 > 0]), ("down", P[P.R0 < 0])):
        s, se = ols(d["R0"].values, d["d1_20"].values, d["date"].values)
        out.append(f"   {news:4s} moves: {s:+.3f} (t = {s / se:+.1f}, n = {len(d):,})")

    # 5. Is it tradable? Buy the top quintile at the close of the reaction day, hold 20 days.
    out.append("\n5. Buy the top-quintile reactions at the close, hold 20 days (abnormal return, bps, before costs):")
    for a, b in PERIODS:
        d = M[(M.q == 5) & M.year.between(a, b)].dropna(subset=["d1_20"])
        m, se = mean_t(d["d1_20"].values * 1e4, d["D"].values)
        out.append(f"   {a}-{b}: {m:+.0f} bps (t = {m / se:+.1f}, n = {len(d):,})")

    text = "\n".join(out)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "summary.txt").write_text(text + "\n")

    # Figures
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.plot(speed.index, speed.values * 100, color=BLUE, marker="o", lw=2)
    ax.plot(speed.index, np.polyval(np.polyfit(speed.index, speed.values * 100, 1), speed.index), color=GREY, ls="--", lw=1)
    ax.set_ylabel("% of day-0 move in the opening gap")
    ax.set_title("More of the earnings reaction now happens before the open", loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "1_speed.png")

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.bar(drift.index, drift["d1_20"], color=BLUE)
    for q, v in drift["d1_20"].items():
        ax.annotate(f"{v:+.0f}", (q, v), xytext=(0, 3 if v >= 0 else -12), textcoords="offset points", ha="center")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylim(drift["d1_20"].min() - 12, drift["d1_20"].max() + 10)
    ax.set_xticks(drift.index, ["Q1\n(worst news)", "Q2", "Q3", "Q4", "Q5\n(best news)"])
    ax.set_ylabel("abnormal return, days 1-20 (bps)")
    ax.set_title("Good news keeps drifting for weeks; bad news only for days", loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "2_drift_by_quintile.png")

    S = pd.DataFrame(slopes, columns=["period", "news", "slope", "se"])
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    x = np.arange(len(PERIODS))
    for news, colour, off in (("good", BLUE, -0.18), ("bad", ORANGE, 0.18)):
        s = S[S.news == news]
        ax.bar(x + off, s["slope"], width=0.34, color=colour, label=f"{news} news")
        ax.errorbar(x + off, s["slope"], yerr=1.96 * s["se"], fmt="none", ecolor=GREY, capsize=3)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x, [f"{a}-{b}" for a, b in PERIODS])
    ax.set_ylabel("slope of 20-day drift on R0")
    ax.legend(frameon=False)
    ax.set_title("Good news drifts more than bad news in every period", loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "3_drift_by_period.png")


if __name__ == "__main__":
    main()
