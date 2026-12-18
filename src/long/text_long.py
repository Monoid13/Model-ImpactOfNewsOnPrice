"""Multi-year test of press-release text features (guidance raise, LM tone).

Run after event_study_daily.py:   python src/long/text_long.py --per-year 400

Takes a stratified random sample of overnight, timing-consistent earnings 8-Ks
(up to --per-year per year), downloads Exhibit 99 from EDGAR (cached), computes
the same features as src/real/text_features.py, and tests whether they predict
  (a) the announcement reaction R0 (gap + day-0 intraday), and
  (b) the post-announcement drift (d1, d1_5, d1_20) controlling for R0,
overall and by period. In the Oct-Dec 2026 intraday sample: tone useless, "guidance raised"
predicts the gap and the first 30 minutes after the open.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from event_study import fmt_coef, ols_cluster  # noqa: E402
from text_features import exhibit_text, features, lm_sets  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results"
PERIODS = ((2005, 2009), (2010, 2014), (2015, 2019), (2020, 2023), (2024, 2026))


def safe(url):
    try:
        return exhibit_text(url)
    except Exception:  # noqa: BLE001
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-year", type=int, default=400)
    args = ap.parse_args()

    P = pd.read_csv(OUT / "long_panel.csv.gz", parse_dates=["D"])
    M = P[(P["timing"] != "intraday") & ~P["timing_suspect"]].copy()
    S = M.sample(frac=1.0, random_state=1).groupby("year").head(args.per_year)  # stratified random sample
    print(f"sampling {len(S)} press releases ({S['year'].min()}-{S['year'].max()})", flush=True)

    texts = []
    with ThreadPoolExecutor(2) as ex:
        for i, t in enumerate(ex.map(safe, S["url"])):
            texts.append(t)
            if i % 500 == 0:
                print(f"  {i}/{len(S)}", flush=True)
    pos, neg, unc = lm_sets()
    F = pd.DataFrame([features(t, pos, neg, unc) if len(t) > 500 else {} for t in texts], index=S.index)
    S = S.join(F).dropna(subset=["lm_tone"])
    for c in ("R0", "d1", "d2_5", "d6_20"):
        lo, hi = S[c].quantile([0.005, 0.995])
        S[c] = S[c].clip(lo, hi)
    S["d1_5"] = S["d1"] + S["d2_5"]
    S["d1_20"] = S["d1_5"] + S["d6_20"]
    S.to_csv(OUT / "long_text_panel.csv.gz", index=False)

    L = [f"Press releases with text: {len(S)} ({S['year'].min()}-{S['year'].max()}); "
         f"guidance-raise flag = 1 in {S['guidance'].mean():.0%}"]
    L.append("  share flagged by period: " + ", ".join(
        f"{a}-{b}: {S[(S.year >= a) & (S.year <= b)]['guidance'].mean():.0%}" for a, b in PERIODS))
    cl = lambda d: d["D"].astype(str).values  # noqa: E731
    z = lambda s: (s - s.mean()) / s.std()  # noqa: E731

    L.append("\n## T1. Text -> announcement reaction R0 (bps per 1-sd feature)")
    for col in ("guidance", "lm_tone", "lm_neg", "lm_unc", "num_density"):
        b, se = ols_cluster(z(S[[col]]).values, S["R0"].values * 1e4, cl(S))
        per = []
        for a, bb in PERIODS:
            d = S[(S.year >= a) & (S.year <= bb)]
            if len(d) > 100:
                b2, se2 = ols_cluster(z(d[[col]]).values, d["R0"].values * 1e4, cl(d))
                per.append(f"{a}-{bb}: {b2[1]:+.0f} (t={b2[1] / se2[1]:+.1f})")
        L.append(f"  {col:12s} all {fmt_coef(b, se)}   | " + ", ".join(per))

    L.append("\n## T2. Text -> drift AFTER day 0, controlling for R0 (bps per 1-sd feature)")
    for y in ("d1", "d1_5", "d1_20"):
        d = S.dropna(subset=[y])
        for col in ("guidance", "lm_tone", "lm_unc"):
            X = np.column_stack([d["R0"].values * 1e4, z(d[col]).values])
            b, se = ols_cluster(X, d[y].values * 1e4, cl(d))
            L.append(f"  {y:6s} on [R0, {col:9s}]: R0 {fmt_coef(b, se, 1)}  {col} {fmt_coef(b, se, 2)}")

    L.append("\n## T3. Guidance raise x reaction: drift d1_5 by group (bps)")
    S["good"] = S["R0"] > 0
    tab = S.groupby(["good", "guidance"])["d1_5"].agg(["mean", "count"])
    tab["mean"] = (tab["mean"] * 1e4).round(1)
    L.append(tab.to_string())
    txt = "\n".join(L)
    print(txt)
    (OUT / "long_text.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
