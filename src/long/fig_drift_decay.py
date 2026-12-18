"""Figure: post-earnings drift when fundamentals (SUE) and price (R0) agree, by period."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from event_study import ols_cluster  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
PERIODS = ((2010, 2014), (2015, 2019), (2020, 2023), (2024, 2026))


def main():
    E = pd.read_csv(OUT / "long_sue_panel.csv.gz", parse_dates=["D"])
    groups = (("good SUE + good price", (E.sue_rank > 0.2) & (E.r0_rank > 0.2), BLUE, -0.17),
              ("bad SUE + bad price", (E.sue_rank < -0.2) & (E.r0_rank < -0.2), ORANGE, 0.17))
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    x = np.arange(len(PERIODS))
    for lab, m, colr, off in groups:
        vals, errs = [], []
        for a, b in PERIODS:
            d = E[m & (E.year >= a) & (E.year <= b)].dropna(subset=["d1_20"])
            c, s = ols_cluster(np.zeros((len(d), 0)), d["d1_20"].values * 1e4, d["D"].astype(str).values)
            vals.append(c[0])
            errs.append(1.96 * s[0])
        ax.bar(x + off, vals, width=0.32, color=colr, label=lab)
        ax.errorbar(x + off, vals, yerr=errs, fmt="none", ecolor=INK2, lw=1, capsize=3)
        for xi, v in zip(x + off, vals):
            ax.annotate(f"{v:+.0f}", (xi + 0.16, v), xytext=(2, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [f"{a}–{b}" for a, b in PERIODS])
    ax.set_ylabel("abnormal return, days 1–20 (bps)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Large-cap earnings drift disappeared after 2020", loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, "Earnings 8-Ks with XBRL SUE; top/bottom 30% of both SUE and announcement return within quarter.\n"
             "Whiskers: 95% CI, clustered by date. Universe = today's ~1,000 largest filers (older periods: survivorship).",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig_long_drift_decay.png")


if __name__ == "__main__":
    main()
