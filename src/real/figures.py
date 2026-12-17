"""Figures for the real-data 8-K study (static PNGs in results/)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from event_study import OUT  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1-2 (validated palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
})


def absorption(P: pd.DataFrame):
    C = P[P["control"]]
    E = P[P["event"]]
    cum = [("prev\nclose", []), ("open", ["gap"]), ("+5m", ["gap", "o5"]), ("+30m", ["gap", "o30"]),
           ("+60m", ["gap", "o60"]), ("close", ["gap", "day"]), ("next\nclose", ["gap", "day", "next"])]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    for lab, sub, col in (("Earnings 8-K (item 2.02)", E[E["category"] == "earnings (2.02)"], BLUE),
                          ("Other 8-K items", E[E["category"] != "earnings (2.02)"], ORANGE)):
        ex = []
        for _, cols in cum:
            if not cols:
                ex.append(0.0)
                continue
            ex.append((sub[cols].sum(axis=1) ** 2).mean() - (C[cols].sum(axis=1) ** 2).mean())
        share = np.array(ex) / ex[5]
        x = np.arange(len(cum))
        ax.plot(x, share * 100, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.5)
        ax.annotate(f"{lab} (n={len(sub)})", (x[-1], share[-1] * 100), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.annotate(f"{share[1]:.0%}", (1, share[1] * 100), xytext=(-8, 8), textcoords="offset points",
                    ha="right", color=INK, fontsize=9)
    ax.axhline(100, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xticks(range(len(cum)), [c[0] for c in cum])
    ax.set_ylabel("% of event-day excess variance")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.2, len(cum) + 1.8)
    ax.set_title("How fast 8-K news gets into prices (filed outside market hours)", loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, "Excess variance = E[CAR²] events − E[CAR²] same-firm control sessions. "
             "745 US firms, Oct–Dec 2026, 5-min bars.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_absorption.png")


def asymmetry(P: pd.DataFrame):
    E = P[P["event"] & (P["category"] == "earnings (2.02)")].copy()
    E["post"] = E["rest"] + E["next"]
    q = pd.qcut(E["gap"], 5, labels=False)
    g = E.groupby(q).agg(gap=("gap", "median"), post=("post", "mean"), se=("post", "sem"), n=("post", "size"))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    x = np.arange(len(g))
    ax.bar(x, g["post"] * 1e4, color=BLUE, width=0.6)
    ax.errorbar(x, g["post"] * 1e4, yerr=1.96 * g["se"] * 1e4, fmt="none", ecolor=INK2, lw=1, capsize=3)
    for i, r in enumerate(g.itertuples()):
        ax.annotate(f"{r.post * 1e4:+.0f}", (i + 0.3, r.post * 1e4), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [f"Q{i + 1}\nmedian gap {v * 1e4:+.0f} bps" for i, v in enumerate(g["gap"])], fontsize=8)
    ax.set_ylabel("Abnormal return 10:00 → next close (bps)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("After earnings, good-news gaps keep drifting; bad-news gaps don't", loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, f"Earnings 8-Ks filed outside market hours, sorted into gap quintiles (n={len(E)}). "
             "Bars: mean, whiskers: 95% CI (i.i.d.; clustered tests in results/).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_gap_quintiles.png")


if __name__ == "__main__":
    P = pd.read_csv(OUT / "panel_8k.csv.gz", parse_dates=["date"])
    absorption(P)
    asymmetry(P)
    print("saved figures to", OUT)
