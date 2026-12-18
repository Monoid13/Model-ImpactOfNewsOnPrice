"""Shared daily abnormal-return matrices (dates x tickers) for the long-sample studies.

Abnormal = raw - same-day equal-weighted mean of universe firms with no earnings
8-K within +/-1 session (date fixed effect), as in event_study_daily.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from event_study_daily import assign_events, load_prices


@dataclass
class Mats:
    cal: pd.DatetimeIndex
    tick: list
    pos: dict
    col: dict
    AG: np.ndarray   # abnormal gap
    AI: np.ndarray   # abnormal open->close
    ACC: np.ndarray  # abnormal close->close
    CS: np.ndarray   # cumulative sum of ACC (NaN -> 0) for window sums
    V: np.ndarray    # volume
    VB: np.ndarray   # baseline volume (median of t-60..t-6)
    earn_mask: np.ndarray  # earnings 8-K within +/-1 session
    fil: pd.DataFrame      # all 8-K filings with D, timing


def build_mats(clip=0.001) -> Mats:
    np.seterr(divide="ignore", invalid="ignore")
    G, I, V, DV, vix, spy_cc = load_prices()
    cal, tick = G.index, list(G.columns)
    pos = {d: k for k, d in enumerate(cal)}
    col = {t: k for k, t in enumerate(tick)}
    fil = assign_events(cal, tick)
    mask = np.zeros(G.shape, dtype=bool)
    for r in fil[fil["earn"]].drop_duplicates(["ticker", "D"]).itertuples():
        k = pos[r.D]
        mask[max(k - 1, 0) : k + 2, col[r.ticker]] = True
    CC = G + I
    out = []
    for M in (G, I, CC):
        A = M.sub(M.where(~mask).mean(axis=1), axis=0).to_numpy(copy=True)
        lo, hi = np.nanquantile(A, [clip, 1 - clip])
        np.clip(A, lo, hi, out=A)
        out.append(A)
    AG, AI, ACC = out
    CS = np.nancumsum(np.nan_to_num(ACC), axis=0)
    VB = V.rolling(55, min_periods=20).median().shift(6).to_numpy()
    return Mats(cal, tick, pos, col, AG, AI, ACC, CS, V.to_numpy(), VB, mask, fil)


def window(m: Mats, k: int, j: int, a: int, b: int) -> float:
    """Sum of abnormal close-to-close returns over sessions k+a .. k+b."""
    lo, hi = k + a, k + b
    if lo < 1 or hi >= len(m.cal):
        return np.nan
    return m.CS[hi, j] - m.CS[lo - 1, j]
