"""Turn filings and prices into one row per earnings announcement.

Usage:  python src/build_events.py      ->  data/events.csv, data/placebo.csv

For each announcement we measure (all in log returns, minus the market):
    gap       previous close -> open on the reaction day (news released overnight)
    intraday  open -> close on the reaction day
    R0        gap + intraday: the announcement-day reaction
    d1        the next day
    d1_5      days 1-5 after the reaction day
    d1_20     days 1-20
    d1_60     days 1-60

"Minus the market" = minus the average return that day of all stocks in the sample
that did not report earnings within one day. This removes market-wide moves without
having to estimate betas.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def load_prices():
    firms = pd.read_csv(DATA / "firms.csv")["ticker"]
    opens, closes, vols = {}, {}, {}
    for t in firms:
        f = DATA / "prices" / f"{t}.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f, parse_dates=["date"]).drop_duplicates("date").set_index("date")
        p = p[(p["open"] > 0) & (p["close"] > 0)]
        adj = p["adjclose"] / p["close"]  # dividend adjustment factor
        opens[t], closes[t], vols[t] = p["open"] * adj, p["adjclose"], p["volume"]
    O, C, V = pd.DataFrame(opens), pd.DataFrame(closes), pd.DataFrame(vols)
    O, C, V = (x.loc["2004-06-01":] for x in (O, C, V))
    gap = np.log(O / C.shift(1))
    intra = np.log(C / O)
    # drop obviously bad prints (a single day can't move more than 70% in either leg here)
    gap, intra = gap.where(gap.abs() < 0.7), intra.where(intra.abs() < 0.7)
    return gap, intra, V


def reaction_days(filings, dates):
    """Map each filing to the trading day on which the market first sees it."""
    t = pd.to_datetime(filings["accepted_utc"], utc=True).dt.tz_convert("America/New_York")
    hhmm = t.dt.strftime("%H:%M")
    day = t.dt.tz_localize(None).dt.normalize()
    filings = filings.assign(t=t, day=day, timing=np.select(
        [hhmm < "09:30", hhmm >= "16:00"], ["before open", "after close"], "during trading"))
    # before the open -> same day (or next trading day); after the close -> next trading day
    side = np.where(filings["timing"] == "after close", "right", "left")
    idx = np.array([dates.searchsorted(d, side=s) for d, s in zip(filings["day"], side)])
    filings = filings[idx < len(dates)].copy()
    filings["D"] = dates[idx[idx < len(dates)]]
    return filings


def main():
    gap, intra, V = load_prices()
    dates, tickers = gap.index, gap.columns
    pos = {d: i for i, d in enumerate(dates)}
    col = {t: j for j, t in enumerate(tickers)}

    f = pd.read_csv(DATA / "earnings_8k.csv")
    f = reaction_days(f[f["ticker"].isin(tickers)], dates)
    f = f.sort_values("t").drop_duplicates(["ticker", "D"])
    f = f[f["D"].dt.year >= 2005]

    # market adjustment: subtract the same-day mean of stocks with no earnings within 1 day
    busy = np.zeros(gap.shape, dtype=bool)
    for r in f.itertuples():
        k = pos[r.D]
        busy[max(k - 1, 0):k + 2, col[r.ticker]] = True
    daily = gap + intra
    ab_gap = gap - gap.where(~busy).mean(axis=1).values[:, None]
    ab_intra = intra - intra.where(~busy).mean(axis=1).values[:, None]
    ab_day = (daily - daily.where(~busy).mean(axis=1).values[:, None]).to_numpy()
    cum = np.nancumsum(np.nan_to_num(ab_day), axis=0)  # for quick window sums

    def window(k, j, a, b):  # sum of abnormal daily returns over days k+a .. k+b
        if k + b >= len(dates):
            return np.nan
        return cum[k + b, j] - cum[k + a - 1, j]

    vol_base = V.rolling(55, min_periods=20).median().shift(6).to_numpy()
    vol = V.to_numpy()
    rows = []
    for r in f.itertuples():
        k, j = pos[r.D], col[r.ticker]
        g, i = ab_gap.iat[k, j], ab_intra.iat[k, j]
        if k < 61 or not (np.isfinite(g) and np.isfinite(i)):
            continue
        rows.append({
            "ticker": r.ticker, "D": r.D.date(), "year": r.D.year, "timing": r.timing,
            "gap": g, "intraday": i, "R0": g + i,
            "d1": window(k, j, 1, 1), "d1_5": window(k, j, 1, 5),
            "d1_20": window(k, j, 1, 20), "d1_60": window(k, j, 1, 60),
            # if volume peaked the day before, the press release probably came out before the 8-K
            "early_volume": vol[k - 1, j] > vol[k, j],
            "abnormal_volume": vol[k, j] / vol_base[k, j],
        })
    E = pd.DataFrame(rows)
    E.to_csv(DATA / "events.csv", index=False)
    print(f"events: {len(E):,} from {E['ticker'].nunique()} firms, {E['year'].min()}-{E['year'].max()}")

    # placebo: random stock-days with no earnings nearby, used to check survivorship bias
    rng = np.random.default_rng(0)
    K = rng.integers(61, len(dates) - 61, 200_000)
    J = rng.integers(0, len(tickers), 200_000)
    keep = ~busy[K, J]
    P = pd.DataFrame({"year": dates[K[keep]].year, "R0": ab_day[K[keep], J[keep]],
                      "d1_20": [window(k, j, 1, 20) for k, j in zip(K[keep], J[keep])],
                      "date": dates[K[keep]].date}).dropna()
    P.to_csv(DATA / "placebo.csv", index=False)


if __name__ == "__main__":
    main()
