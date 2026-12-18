"""When did large-cap earnings drift stop? Rolling estimates around candidate break dates.

Run after sue.py:   python src/long/drift_break.py   -> results/long_drift_break.txt, fig_long_drift_break.png

Rolling 8-quarter windows (step 1 quarter) of
  (a) the good-news 20-day drift slope on R0 (all overnight earnings events, 2005-2026)
  (b) the 20-day drift of 'agree-good' events (top-30% SUE and top-30% R0), 2011-2026
Candidate breaks: Oct 2019 (zero-commission retail brokerage), Mar 2020 (COVID),
Nov 2022 (ChatGPT; LLM adoption, Lopez-Lira & Tang 2026). Also a simple sup-t
search for the single break quarter in (b).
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
from event_study import ols_cluster  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results"
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def rolling(df, fn, start, end):
    qs = pd.period_range(start, end, freq="Q")
    out = []
    for i in range(len(qs) - 7):
        lo, hi = qs[i].start_time, qs[i + 7].end_time
        d = df[(df.D >= lo) & (df.D <= hi)]
        if len(d) > 100:
            b, se = fn(d)
            out.append((qs[i + 7].end_time, b, se, len(d)))
    return pd.DataFrame(out, columns=["end", "b", "se", "n"])


def main():
    P = pd.read_csv(OUT / "long_panel.csv.gz", parse_dates=["D"])
    M = P[(P.timing != "intraday") & ~P.timing_suspect].copy()
    for c in ("R0", "d1", "d2_5", "d6_20"):
        M[c] = M[c].clip(*M[c].quantile([0.005, 0.995]))
    M["d1_20"] = M.d1 + M.d2_5 + M.d6_20
    G = M[M.R0 > 0].dropna(subset=["d1_20"])

    def slope(d):
        b, se = ols_cluster(d[["R0"]].values, d["d1_20"].values, d.D.astype(str).values)
        return b[1], se[1]

    A = rolling(G, slope, "2005Q1", "2026Q4")
    S = pd.read_csv(OUT / "long_sue_panel.csv.gz", parse_dates=["D"])
    S = S[(S.sue_rank > 0.2) & (S.r0_rank > 0.2)].dropna(subset=["d1_20"])

    def mean(d):
        b, se = ols_cluster(np.zeros((len(d), 0)), d["d1_20"].values * 1e4, d.D.astype(str).values)
        return b[0], se[0]

    B = rolling(S, mean, "2011Q1", "2026Q4")
    L = ["## Rolling 8-quarter windows (window end shown)",
         "  (a) good-news d1_20 slope on R0      (b) agree-good 20-day drift, bps"]
    m = A.merge(B, on="end", how="outer", suffixes=("_a", "_b")).sort_values("end")
    for r in m.itertuples():
        a = f"{r.b_a:+.3f} (t={r.b_a / r.se_a:+.1f})" if pd.notna(r.b_a) else "      ."
        b = f"{r.b_b:+6.0f} (t={r.b_b / r.se_b:+.1f})" if pd.notna(r.b_b) else "      ."
        L.append(f"  {r.end.date()}  {a:22s}  {b}")

    # single-break search on agree-good events: maximise |t| of the before-after difference
    best = None
    for q in pd.period_range("2015Q1", "2024Q4", freq="Q"):
        x = (S.D >= q.start_time).astype(float).values[:, None]
        b, se = ols_cluster(x, S["d1_20"].values * 1e4, S.D.astype(str).values)
        t = b[1] / se[1]
        if best is None or abs(t) > abs(best[1]):
            best = (q, t, b[0], b[0] + b[1])
    L.append(f"\n  Best single break (agree-good drift): {best[0]}  before {best[2]:+.0f} bps -> after {best[3]:+.0f} bps"
             f"  (t of change {best[1]:+.2f}; a searched break overstates significance: sup-t critical values ~3)")
    for lab, q in (("zero-commission Oct 2019", "2019Q4"), ("COVID Mar 2020", "2020Q1"), ("ChatGPT Nov 2022", "2022Q4")):
        x = (S.D >= pd.Period(q).start_time).astype(float).values[:, None]
        b, se = ols_cluster(x, S["d1_20"].values * 1e4, S.D.astype(str).values)
        L.append(f"  break at {lab:24s}: before {b[0]:+.0f} -> after {b[0] + b[1]:+.0f} bps (t={b[1] / se[1]:+.2f})")
    txt = "\n".join(L)
    print(txt)
    (OUT / "long_drift_break.txt").write_text(txt + "\n")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    ax.fill_between(B.end, B.b - 1.96 * B.se, B.b + 1.96 * B.se, color=BLUE, alpha=0.15, lw=0)
    ax.plot(B.end, B.b, color=BLUE, lw=2)
    ax.axhline(0, color=INK2, lw=0.8)
    for x, lab in (("2019-10-01", "zero-commission"), ("2020-03-01", "COVID"), ("2022-11-30", "ChatGPT")):
        ax.axvline(pd.Timestamp(x), color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.annotate(lab, (pd.Timestamp(x), ax.get_ylim()[0]), xytext=(-3, 8), textcoords="offset points",
                    fontsize=8, color=INK2, rotation=90, va="bottom", ha="right")
    ax.set_ylabel("20-day drift after agree-good news (bps)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Drift collapsed in 2020, partly revived in 2023–24, gone by 2026", loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, "Events with top-30% SUE and top-30% announcement return; 8-quarter windows (plotted at window end);"
             " band: 95% CI.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_long_drift_break.png")


if __name__ == "__main__":
    main()
