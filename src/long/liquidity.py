"""Volume, volatility and (attempted) spreads around earnings announcements, 2005-2026.

Run after event_study_daily.py:   python src/long/liquidity.py

Measures in event time (lags -10..+10), relative to each event's baseline window
(lags -60..-20):
  * volatility: squared log range (ln H - ln L)^2 (Parkinson)
  * volume
  * effective spread: Abdi & Ranaldo (2017) close-high-low estimator,
        s^2 = 4 E[(c_t - eta_t)(c_t - eta_{t+1})],  eta = (ln H + ln L)/2
    averaged across events, s = sqrt(max(s^2, 0)).
    CAVEAT (found here): for large caps the estimator is too noisy (true spreads
    of a few bps are swamped by volatility). Reported, but not interpreted.

Test (Lee, Mucklow & Ready 1993): does pre-announcement abnormal volume scale with
the size of the coming price move (anticipation / informed trading)?
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "real"))
from event_study import fmt_coef, ols_cluster  # noqa: E402

RAW, OUT = ROOT / "data" / "raw", ROOT / "results"
DAILY = RAW / "daily"
LAGS = np.arange(-10, 11)
PERIODS = ((2005, 2009), (2010, 2014), (2015, 2019), (2020, 2023), (2024, 2026))
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def main():
    np.seterr(divide="ignore", invalid="ignore")
    P = pd.read_csv(OUT / "long_panel.csv.gz", parse_dates=["D"])
    M = P[(P["timing"] != "intraday") & ~P["timing_suspect"]].reset_index(drop=True)
    spy = pd.read_csv(DAILY / "SPY.csv", parse_dates=["date"]).set_index("date")
    cal = spy.index[spy.index >= "2004-06-01"]
    pos = {d: k for k, d in enumerate(cal)}

    rows = []  # event x lag
    for t, ev in M.groupby("ticker"):
        f = DAILY / f"{t}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, parse_dates=["date"]).drop_duplicates("date").set_index("date").reindex(cal)
        ok = (d["high"] > 0) & (d["low"] > 0) & (d["close"] > 0) & (d["high"] >= d["low"])
        h, l, c = (np.log(d[x].where(ok)).to_numpy() for x in ("high", "low", "close"))
        eta = (h + l) / 2
        prod = 4 * (c - eta) * (c - np.roll(eta, -1))
        prod[-1] = np.nan
        rng2 = (h - l) ** 2
        vol = d["volume"].where(d["volume"] > 0).to_numpy()
        for i, r in ev.iterrows():
            k = pos.get(r.D)
            if k is None or k < 61 or k + 11 >= len(cal):
                continue
            base = slice(k - 60, k - 19)
            # medians for range and volume: the profile reports medians, and a mean of a skewed
            # squared range would put a typical day at ~0.7x "baseline"
            b_prod, b_rng, b_vol = np.nanmean(prod[base]), np.nanmedian(rng2[base]), np.nanmedian(vol[base])
            if not (np.isfinite(b_rng) and b_rng > 0 and np.isfinite(b_vol)):
                continue
            for L in LAGS:
                rows.append((i, L, prod[k + L], b_prod, rng2[k + L] / b_rng, vol[k + L] / b_vol))
    X = pd.DataFrame(rows, columns=["ev", "lag", "prod", "b_prod", "rng_rel", "vol_rel"]).replace([np.inf, -np.inf], np.nan)
    for c in ("prod", "b_prod"):
        X[c] = X[c].clip(*X[c].quantile([0.001, 0.999]))
    X = X.join(M[["year", "R0", "D"]], on="ev")

    def profile(d):
        g = d.groupby("lag")
        s = np.sqrt(np.clip(g["prod"].mean(), 0, None)) / np.sqrt(max(d["b_prod"].mean(), 1e-12))
        return pd.DataFrame({"vol_rel": g["rng_rel"].median(), "volume_rel": g["vol_rel"].median(),
                             "spread_rel (noisy)": s})

    L_ = [f"Events: {X['ev'].nunique():,} overnight, timing-consistent earnings 8-Ks (2005-2026)."]
    allp = profile(X)
    L_.append("\n## L1. Event-time profile: median volatility and volume relative to the event's own baseline")
    L_.append(allp.loc[[-10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10]].round(2).to_string())
    L_.append("  spread column: Abdi-Ranaldo estimator; jumps between adjacent days -> too noisy for large caps.")

    L_.append("\n## L2. By period: volatility and volume, day -1 and day 0 (x baseline)")
    for a, b in PERIODS:
        p = profile(X[(X.year >= a) & (X.year <= b)])
        L_.append(f"  {a}-{b}: vol pre(-3..-1) {p.loc[-3:-1, 'vol_rel'].mean():.2f}  day-1 {p.loc[-1, 'vol_rel']:.2f}  "
                  f"day0 {p.loc[0, 'vol_rel']:.1f}  day+1 {p.loc[1, 'vol_rel']:.2f} | volume day-1 "
                  f"{p.loc[-1, 'volume_rel']:.2f}  day0 {p.loc[0, 'volume_rel']:.2f}  day+1 {p.loc[1, 'volume_rel']:.2f}")

    pre = X[X.lag.isin([-3, -2, -1])].groupby("ev").agg(pre_vol=("vol_rel", "mean"), pre_rng=("rng_rel", "mean"))
    E = M.join(pre, how="inner").dropna(subset=["pre_vol", "R0"])
    E["log_pre_vol"] = np.log(E["pre_vol"].clip(0.05, 20))
    E["absR0"] = E["R0"].abs().clip(upper=E["R0"].abs().quantile(0.995))
    cl = E["D"].astype(str).values
    L_.append("\n## L3. Does pre-announcement activity anticipate the size of the coming move? (clustered by date)")
    b, se = ols_cluster(E[["absR0"]].values * 100, E["log_pre_vol"].values, cl)
    L_.append(f"  log(abnormal volume, days -3..-1) on |R0| (per 1% move): {fmt_coef(b, se)}  n={len(E):,}")
    b, se = ols_cluster(E[["absR0"]].values * 100, np.log(E["pre_rng"].clip(0.01, 50)).values, cl)
    L_.append(f"  log(abnormal range volatility, days -3..-1) on |R0|:       {fmt_coef(b, se)}")
    b, se = ols_cluster(np.sign(E[["R0"]]).values, E["log_pre_vol"].values, cl)
    L_.append(f"  log pre-volume on sign(R0) (+ = more pre-trading before good news): {fmt_coef(b, se)}")
    for a, b_ in PERIODS:
        d = E[(E.year >= a) & (E.year <= b_)]
        bb, ss = ols_cluster(d[["absR0"]].values * 100, d["log_pre_vol"].values, d["D"].astype(str).values)
        L_.append(f"    {a}-{b_}: pre-volume on |R0| {fmt_coef(bb, ss)}  n={len(d):,}")
    L_.append("  Positive = more trading in the 3 days before announcements that turn out to move prices more"
              " (anticipation, positioning, or leakage; Lee, Mucklow & Ready 1993).")
    txt = "\n".join(L_)
    print(txt)
    (OUT / "long_liquidity.txt").write_text(txt + "\n")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    for col_, lab, colr in (("vol_rel", "volatility (high-low range²)", BLUE), ("volume_rel", "volume", ORANGE)):
        ax.plot(allp.index, allp[col_], color=colr, lw=2, marker="o", ms=4, mec="white", mew=1,
                label=f"{lab}: day 0 = {allp.loc[0, col_]:.1f}x")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_ylim(0.6, 7)
    ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_yscale("log")
    ax.set_yticks([0.7, 1, 1.5, 2, 3, 5], ["0.7", "1", "1.5", "2", "3", "5"])
    ax.minorticks_off()
    ax.set_xlabel("trading days relative to the earnings announcement (day 0 = first session after release)")
    ax.set_ylabel("median, x pre-event baseline (log)")
    ax.set_xlim(-10.5, 10.5)
    ax.set_xticks(range(-10, 11, 2))
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Activity builds two days early, peaks on day 0, normal within a week", loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, f"{X['ev'].nunique():,} overnight earnings 8-Ks, 2005-2026; baseline = lags -60..-20.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_long_volume_vol.png")


if __name__ == "__main__":
    main()
