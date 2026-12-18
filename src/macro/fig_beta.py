"""Figure: average daily return by beta decile, announcement vs other days (Savor & Wilson 2014 replication)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
txt = (OUT / "macro_study.txt").read_text().splitlines()
i = next(k for k, l in enumerate(txt) if l.startswith("  Mean daily return by beta decile"))
ann = [float(x) for x in txt[i + 2].split()[2:]]
oth = [float(x) for x in txt[i + 3].split()[2:]]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
x = np.arange(1, 11)
ax.bar(x - 0.2, ann, width=0.38, color=BLUE, label="FOMC / jobs / CPI announcement days")
ax.bar(x + 0.2, oth, width=0.38, color=ORANGE, label="all other days")
ax.set_xticks(x, [f"D{k}" for k in x])
ax.set_xlabel("pre-estimated market beta decile (D1 = lowest)")
ax.set_ylabel("mean daily return (bps)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.set_title("Beta pays only when macro news arrives", loc="left", color=INK, fontsize=11)
fig.text(0.01, 0.01, "~1,000 large US stocks, 2005-2026; beta from the prior 252 days vs SPY. Replicates Savor & Wilson (2014).",
         fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "fig_macro_beta.png")
