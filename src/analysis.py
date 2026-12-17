"""Analysis pipeline for news -> intraday price response.

Run:  python src/analysis.py

Works on any (events, paths) pair with the schema produced by simulate.py,
so real data can be dropped in via load_events() / load_prices().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulate import simulate_events

HORIZONS = [0.1, 0.5, 1, 5, 30, 60, 300, 600 - 0.1]  # seconds


# ---------------------------------------------------------------- data hooks
def load_events() -> pd.DataFrame:
    """Replace with real events: event_id, day, sentiment, + optional features."""
    raise NotImplementedError


def load_prices() -> pd.DataFrame:
    """Replace with real windows: event_id, t (s from event), mid_bps, ofi, cancels."""
    raise NotImplementedError


# ---------------------------------------------------------------- helpers
def wide(paths: pd.DataFrame, col: str) -> pd.DataFrame:
    return paths.pivot(index="event_id", columns="t", values=col)


def car_at(mid: pd.DataFrame, h: float, start: float = 0.0) -> pd.Series:
    cols = mid.columns.values
    i0 = np.searchsorted(cols, start - 1e-9)
    i1 = np.searchsorted(cols, h - 1e-9)
    return mid.iloc[:, i1] - mid.iloc[:, i0]


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta


def r2_oos(X_tr, y_tr, X_te, y_te) -> float:
    b = ols(X_tr, y_tr)
    pred = np.column_stack([np.ones(len(X_te)), X_te]) @ b
    return 1 - np.sum((y_te - pred) ** 2) / np.sum((y_te - y_tr.mean()) ** 2)


def kmeans(X: np.ndarray, k: int, seed: int = 0, iters: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # k-means++ init
    C = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    C = np.array(C)
    for _ in range(iters):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)
        newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return lab


# ---------------------------------------------------------------- analyses
def event_study(events, mid):
    print("\n=== 1. Intraday event study (CAR in bps, by sentiment tercile) ===")
    terc = pd.qcut(events.set_index("event_id")["sentiment"], 3, labels=["neg", "neu", "pos"])
    out = {}
    for h in HORIZONS:
        c = car_at(mid, h)
        out[f"{h:g}s"] = c.groupby(terc, observed=True).mean()
    tab = pd.DataFrame(out).round(2)
    pre = car_at(mid, 0, start=-60).groupby(terc, observed=True).mean().round(2)
    tab.insert(0, "pre-60s", pre)
    print(tab.to_string())
    print("(non-zero 'pre-60s' on real data would indicate leakage/anticipation)")


def surprise_vs_sentiment(events, mid):
    print("\n=== 2. Out-of-sample R^2: what explains the 10-min move? ===")
    ev = events.set_index("event_id")
    y = car_at(mid, HORIZONS[-1]).loc[ev.index].values
    train = (ev["day"] < 175).values  # time-based split, never random
    specs = {
        "sentiment only": ["sentiment"],
        "surprise": ["surprise"],
        "surprise x novelty": ["sxn"],
        "surprise x novelty + disagreement": ["sxn", "disagreement"],
    }
    ev = ev.assign(sxn=ev["surprise"] * ev["novelty"])
    for name, cols in specs.items():
        X = ev[cols].values
        print(f"  {name:38s} R2_oos = {r2_oos(X[train], y[train], X[~train], y[~train]):6.3f}")
    print("  On real data, 'expected' would come from analyst consensus, options IV,")
    print("  or an LLM asked to forecast the headline from prior news (idea A).")


def first_500ms_classifier(events, paths, mid):
    print("\n=== 3. Read the market's first 500 ms as a label (idea B) ===")
    win = paths[(paths["t"] >= 0) & (paths["t"] < 0.5)]
    feat = win.groupby("event_id").agg(ofi=("ofi", "sum"), cancels=("cancels", "sum"))
    base_cancel = paths[paths["t"] < 0].groupby("event_id")["cancels"].mean() * 5
    feat["cancel_ratio"] = feat["cancels"] / base_cancel
    first = car_at(mid, 0.5)
    later = car_at(mid, HORIZONS[-1], start=0.5)
    feat["continuation"] = np.sign(first) == np.sign(later)
    feat["regime"] = np.where(
        feat["cancel_ratio"] > feat["cancel_ratio"].median(),
        "liquidity withdrawal",
        "aggressive flow",
    )
    feat["abs_later"] = later.abs()
    feat["ofi_dir_correct"] = np.sign(feat["ofi"]) == np.sign(later)
    tab = feat.groupby("regime").agg(
        continuation_rate=("continuation", "mean"),
        ofi_predicts_sign=("ofi_dir_correct", "mean"),
        mean_abs_move_after=("abs_later", "mean"),
        n=("continuation", "size"),
    )
    print(tab.round(3).to_string())
    print("  Expectation: aggressive-flow events continue; withdrawal events are noisier.")


def reaction_shapes(events, mid, k=4):
    print(f"\n=== 4. Reaction-shape taxonomy: k-means on normalised paths (k={k}) ===")
    post = mid.loc[:, (mid.columns >= 0)]
    # Downsample to 1 s and use log-spaced points to give the early seconds weight.
    grid = np.unique(np.round(np.geomspace(0.1, 599.9, 40), 1))
    cols = post.columns.values
    idx = np.searchsorted(cols, grid - 1e-9)
    P = post.iloc[:, idx].values
    final = P[:, -1:]
    keep = np.abs(final[:, 0]) > 2  # only events with a meaningful net move
    Z = P[keep] / final[keep]  # 1.0 = fully absorbed
    Z = np.clip(Z, -2, 3)
    lab = kmeans(Z, k)
    ev = events.set_index("event_id").loc[mid.index[keep]]
    df = pd.DataFrame(
        {
            "cluster": lab,
            "frac_at_1s": Z[:, np.searchsorted(grid, 1)],
            "frac_at_30s": Z[:, np.searchsorted(grid, 30)],
            "peak_frac": Z.max(1),
            "disagreement": ev["disagreement"].values,
            "novelty": ev["novelty"].values,
        }
    )
    tab = df.groupby("cluster").agg(
        n=("cluster", "size"),
        frac_at_1s=("frac_at_1s", "median"),
        frac_at_30s=("frac_at_30s", "median"),
        peak_frac=("peak_frac", "median"),
        disagreement=("disagreement", "mean"),
        novelty=("novelty", "mean"),
    )
    print(tab.round(2).to_string())
    print("  frac = share of the final 10-min move reached by that time.")
    print("  Fast clusters (high frac_at_1s) should have low disagreement;")
    print("  peak_frac >> 1 marks overshoot-then-reversal.")


def main():
    events, paths = simulate_events(n_events=600, seed=42)
    mid = wide(paths, "mid_bps")
    event_study(events, mid)
    surprise_vs_sentiment(events, mid)
    first_500ms_classifier(events, paths, mid)
    reaction_shapes(events, mid)


if __name__ == "__main__":
    main()
