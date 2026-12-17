"""Synthetic news-event simulator for testing the analysis pipeline.

Each event gets a window of mid-prices and order-book flow sampled every
100 ms, from PRE seconds before the headline to POST seconds after.

Latent drivers per event (see docs/brainstorm.md):
    sentiment     observed tone of the headline, in [-1, 1]
    expected      the tone the market had already priced in
    novelty       1 = brand-new information, 0 = rehash of old news
    disagreement  how ambiguous the news is to market participants

Price mechanism:
    info       = (sentiment - expected) * novelty * IMPACT   permanent move
    informed traders absorb `info` quickly when disagreement is low and
    slowly (staircase) when it is high;
    sentiment traders push the price by a temporary amount proportional
    to raw sentiment, which then decays away (overshoot / reversal);
    market makers widen spreads and cancel quotes when disagreement is high,
    which raises volatility after the event.

These are hypotheses built into the simulator. Results on this data test
the tooling only, not the hypotheses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DT = 0.1  # seconds per step
PRE = 60  # seconds before event
POST = 600  # seconds after event
IMPACT = 60.0  # bps of permanent move per unit of surprise
SENTIMENT_PUSH = 12.0  # bps of temporary push per unit of raw sentiment
BASE_VOL = 0.08  # bps per sqrt(step)


def _time_grid() -> np.ndarray:
    return np.arange(-PRE, POST, DT)


def simulate_events(n_events: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, paths).

    events: one row per event, with latent drivers and the 'day' it occurred.
    paths:  long table [event_id, t, mid_bps, ofi, cancels], where mid_bps is
            the log mid-price in basis points relative to t = 0.
    """
    rng = np.random.default_rng(seed)
    t = _time_grid()
    after = t >= 0

    events = pd.DataFrame(
        {
            "event_id": np.arange(n_events),
            "day": np.sort(rng.integers(0, 250, n_events)),
            "sentiment": np.tanh(rng.normal(0, 0.8, n_events)),
            "novelty": rng.beta(2, 2, n_events),
            "disagreement": rng.beta(2, 3, n_events),
        }
    )
    # The market's prior is correlated with the eventual tone (leaks, forecasts).
    events["expected"] = np.clip(
        0.6 * events["sentiment"] + rng.normal(0, 0.35, n_events), -1, 1
    )
    events["surprise"] = events["sentiment"] - events["expected"]
    events["info_bps"] = events["surprise"] * events["novelty"] * IMPACT

    rows = []
    for ev in events.itertuples(index=False):
        d = ev.disagreement
        # Informed absorption: speed falls with disagreement (tau from 0.2s to ~60s).
        tau_info = 0.2 + 60 * d**2
        info_path = np.where(after, ev.info_bps * (1 - np.exp(-np.maximum(t, 0) / tau_info)), 0)

        # Sentiment traders: temporary push rising in ~5s and decaying over ~2min.
        push = SENTIMENT_PUSH * ev.sentiment * (1 - 0.7 * ev.novelty)
        tt = np.maximum(t, 0)
        temp_path = np.where(after, push * (1 - np.exp(-tt / 5)) * np.exp(-tt / 120), 0)

        # Volatility: spike after news, larger with disagreement, decaying.
        vol = BASE_VOL * np.where(after, 1 + (1 + 4 * d) * np.exp(-tt / 90), 1)
        noise = np.cumsum(rng.normal(0, 1, t.size) * vol)
        noise -= noise[np.searchsorted(t, 0)]

        mid = info_path + temp_path + noise

        # Order flow imbalance (signed aggressive volume) follows the
        # price change with noise; cancellations spike with disagreement.
        dmid = np.diff(mid, prepend=mid[0])
        ofi = dmid * (1 - 0.8 * d) * 5 + rng.normal(0, 1, t.size)
        cancel_rate = np.where(after, 1 + 10 * d * np.exp(-tt / 2), 1)
        cancels = rng.poisson(cancel_rate * 3)

        rows.append(
            pd.DataFrame(
                {
                    "event_id": ev.event_id,
                    "t": t,
                    "mid_bps": mid,
                    "ofi": ofi,
                    "cancels": cancels,
                }
            )
        )

    paths = pd.concat(rows, ignore_index=True)
    return events, paths


if __name__ == "__main__":
    ev, p = simulate_events(50)
    print(ev.head())
    print(p.head())
