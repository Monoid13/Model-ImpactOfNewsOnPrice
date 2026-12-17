# How News Moves Prices at High Frequency: Research Notes & Brainstorm

> See `research_review.md` for the sourced literature review and the ranked list of ideas that came out of it.

## 1. The core question, made precise

"Does news move prices?" is too vague to test. A useful decomposition:

```
Δp(t, t+h) = f( surprise , attention , liquidity , who-trades , regime ) + noise
```

- **Surprise**: how different the news is from what the market already priced in.
- **Attention**: how many participants notice it, and how fast.
- **Liquidity**: how much the order book can absorb before price moves.
- **Who trades on it**: fast algos, slow funds, retail. Each group moves the price over a different horizon.
- **Regime**: volatility level, time of day, earnings season, macro stress.

At HFT horizons (ms to minutes) the main questions are **when** the price moves, **how** it gets there (jump, staircase, overshoot then reversal) and **through which channel** (quote revision vs. aggressive trades). Direction alone is not enough.

## 2. What the literature already establishes (short version)

| Finding | Representative work | Implication for us |
|---|---|---|
| Macro announcements are absorbed in seconds; most of the move is quote revision, not trading | Andersen, Bollerslev, Diebold & Vega (2003); Fleming & Remolona (1999) | Measure at the quote level, not trade prices |
| Media pessimism predicts short-term returns that then reverse | Tetlock (2007) | Sentiment carries noise-trader pressure as well as information |
| Domain-specific dictionaries beat generic sentiment | Loughran & McDonald (2011) | "Liability", "tax", "crude" are not negative in finance |
| HFTs trade ahead of and in the direction of news, using machine-readable feeds | Brogaard, Hendershott & Riordan (2014); Groß-Klußmann & Hautsch (2011) | The "first move" is fast; slower signals must come from the second-order effects |
| Stale news (rehashes) still moves prices, then reverses | Tetlock (2011) | Novelty is a separate variable from sentiment |
| Attention is limited: Friday or busy-day announcements cause underreaction | DellaVigna & Pollet (2009); Hirshleifer, Lim & Teoh (2009) | Competing news volume is a feature |
| LLM embeddings / LLM-judged sentiment predict returns better than lexicons | Lopez-Lira & Tang (JFE 2026); Chen, Kelly & Xiu (2022); Didisheim et al. (NBER 2026) | Strong baseline, but alpha decays as everyone adopts it |

Takeaway: *naive sentiment → return* is a crowded, mostly arbitraged signal at HFT speed. The interesting work is in **conditioning variables** and **mechanism**.

## 3. The "big dataset" route (the baseline everyone does)

1. Timestamped news (Dow Jones/RavenPack/Bloomberg Event-Driven Feeds, Benzinga, SEC EDGAR filings with acceptance timestamps, GDELT for free).
2. Tick data (TAQ / LOBSTER / Databento / Polygon).
3. Align timestamps, compute sentiment and returns over horizons h ∈ {100ms, 1s, 10s, 1m, 5m, 30m, close}.
4. Regress / train a model.

**Pitfalls that kill most of these projects:**
- **Timestamp truth**: vendor timestamp ≠ when traders saw it. EDGAR "acceptance time" vs. dissemination time differ by seconds to minutes. Use the earliest public timestamp and test robustness with a lag.
- **Look-ahead in NLP**: an LLM trained on 2024 text "knows" what happened after 2020 headlines. Use point-in-time models, or restrict to dates after the model's cutoff.
- **Confounding**: news clusters around earnings and macro days. Use control windows matched on time of day and volatility.
- **Microstructure noise**: bid-ask bounce dominates sub-second trade returns, so use mid-quote or micro-price.

## 4. Creative ideas (beyond "bigger dataset + bigger model")

### A. Measure surprise, not sentiment
- **Prediction-error surprise**: before the headline, ask a point-in-time LLM to predict the headline (or its sentiment) using only prior news. Surprise = distance between prediction and actual. Positive news that was *expected* should do nothing.
- **Novelty score**: embedding distance from the last N days of news on the same firm. Splits "new information" from "rehash" (Tetlock 2011 at the tick level).
- **Options-implied prior**: the pre-event implied-vol term structure tells you how big a move the market *expected*. Normalise the realised move by it (realised/implied ratio). Earnings and FDA events are good tests.

### B. Read the market's reaction as a classifier
Do not predict price from text. Use **the order book's first 500 ms as a label of how the market interpreted the news**, then predict the next 5 minutes.
- If the first move came from quote cancellations (liquidity withdrawal) → information is ambiguous → expect volatility, not drift.
- If it came from aggressive marketable orders on one side → informed consensus → expect continuation.
This turns a noisy NLP problem into a microstructure problem where HFT data is very informative.

### C. Disagreement as a feature
- Run several models (lexicon, FinBERT, 2–3 LLM prompts) on the same headline. **Dispersion of their scores ≈ disagreement among investors.**
- Hypothesis: high model disagreement → higher volume, wider spreads and more reversal; low disagreement → a clean jump.
- Same idea across *sources*: the same event framed differently by Reuters vs. Twitter vs. Reddit.

### D. Propagation through the economic graph
- Build a supplier/customer/competitor graph (from 10-K "major customers" sections, or co-mention in news).
- News on firm A → measure lagged response in B, C, D. Cohen & Frazzini (2008) found slow propagation at monthly horizons. Is it seconds now? Which links are still slow (small-cap suppliers, foreign listings, ADRs)?
- Also **ETF ↔ constituent** lead-lag: news on a big constituent moves the ETF, which drags unrelated constituents (a "contagion by index membership" artefact that then reverses).

### E. Natural experiments (causality, not correlation)
- **Feed outages / delays**: days when a news vendor's feed lagged gives exogenous variation in *who* saw news first.
- **Scheduled vs. unscheduled**: the timing of scheduled events (CPI 8:30:00) is known in advance, so you can study pure information arrival without the "why now?" selection.
- **Trading halts around news (LULD, news-pending halts)**: the price discovery happens in the reopening auction. Compare the auction's imbalance with text-based predictions.
- **Duplicate wires**: identical content arriving via two channels milliseconds apart. Which one does price follow? This reveals the market's actual information source.
- **Embargo leaks**: price moves *before* the official timestamp. Map pre-announcement drift by news type to see where leakage happens.

### F. Language form, not just content
- **Hedging / uncertainty words** ("may", "expects", "approximately") vs. definitive statements.
- **Headline length, numbers present, all-caps, "BREAKING"**: machine-readable cues that fast algos key on.
- **Numerical surprise extraction**: parse "EPS $1.23 vs. est. $1.10" and compute the standardised surprise directly. This is often better than any sentiment model.
- **Management voice on earnings calls**: audio pitch/tone (Mayew & Venkatachalam 2012). Low-latency speech-to-text on live calls is an underexplored HFT signal.

### G. Reaction shape taxonomy (unsupervised)
- Cluster the post-news mid-price paths (normalised, 0–10 min) using DTW / functional PCA.
- Expected archetypes: *instant jump*, *staircase* (slow diffusion), *overshoot-reversal*, *fizzle*, *delayed reaction*.
- Then ask which news features predict the **shape**. This is a more useful target for execution than the sign alone.

### H. Synthetic & agent-based approaches
- **Agent-based simulator**: market makers, informed fast traders, slow sentiment traders, noise traders. Calibrate to match observed reaction shapes, then run counterfactuals: "what if HFT latency were 10x slower?" "what if 50% of traders used the same LLM?"
- **LLM-generated counterfactual headlines**: take a real headline and perturb one element (number, hedge word, source). This generates controlled stimuli; a model trained on real data should respond monotonically. It is a robustness test for the NLP layer.

### I. Crowding of the news signal itself
- As more funds trade on the same LLM sentiment, reactions should get faster and then overshoot. Track the **half-life of the news-to-price response over the years**: a direct measure of how arbitraged news trading has become.
- Test whether reactions are bigger for news that LLMs *agree* on (crowded) vs. news only humans can parse (tables, images, PDFs).

### J. Cross-asset & alternative clocks
- Measure the same event in the stock, its options (IV jump, skew change), its CDS, and sector futures. Which market leads tells you *where informed traders go* (often options for leverage, or futures for liquidity).
- Use **event time** (number of trades or volume) instead of clock time. News days run faster, and volume-clock returns are closer to Gaussian.

## 5. Suggested research roadmap

| Phase | Goal | Data | Output |
|---|---|---|---|
| 0 | Build the pipeline on synthetic data (see `src/`) | Simulator | Event-study tools, reaction-shape clustering, tested end to end |
| 1 | Replicate a known result | Scheduled macro (CPI, NFP) + futures/ETF ticks | Seconds-scale absorption curve |
| 2 | Firm-level baseline | EDGAR 8-K + TAQ/LOBSTER | Sentiment → mid-quote CAR by horizon |
| 3 | Add surprise / novelty / disagreement (ideas A, C) | Same + embeddings | Show incremental R² over sentiment alone |
| 4 | Microstructure classifier (idea B) and shape taxonomy (idea G) | LOB depth data | Predict the 5-min path from the first 500 ms |
| 5 | Propagation & natural experiments (D, E) | Supply-chain graph, halts | Causal estimates |

**Low-cost data to start:** GDELT (news), SEC EDGAR full-text (filings, exact timestamps), FRED/BLS release calendars, LOBSTER sample files (free NASDAQ LOB samples), Polygon/Databento free tiers.

## 6. Evaluation discipline

- Walk-forward splits by **time**, never random.
- Report results per horizon and per news type. Don't pool them.
- Benchmark against "news arrived, sign unknown" (pure volatility effect) and against "sign = sign of first 100 ms move".
- Include realistic latency: if your signal needs 300 ms of NLP, measure returns from t+300 ms, not t.
- Transaction costs: half-spread + impact at the relevant size. Many news alphas vanish here.

## 7. Prototype in this repo

`src/simulate.py` generates a synthetic mid-price/order-flow stream with news events that carry a latent *surprise*, *novelty* and *disagreement*. `src/analysis.py` runs:
1. an intraday event study (mean absolute CAR by horizon),
2. a comparison of sentiment-only vs. surprise-aware regressions,
3. the "first-500ms order-flow" classifier from idea B,
4. reaction-shape clustering from idea G.

The simulator encodes the hypotheses above, so its results only show that the **tooling** works. It proves nothing about real markets. Swap in real data via `load_events()` / `load_prices()` to test them.

### Example output on simulated data (`python src/analysis.py`, seed 42)

- **Event study**: positive/negative tercile CAR ≈ +9 / −10 bps at 10 min. The move peaks around 30 s and then partly reverses as the temporary sentiment-trader push fades.
- **Out-of-sample R² for the 10-min move**: sentiment alone 0.18 → surprise 0.66 → surprise × novelty 0.73. This is the gap that idea A is designed to measure on real data.
- **First 500 ms**: when the order book shows aggressive flow, the first move continues 72% of the time. When it shows liquidity withdrawal (cancellations), it continues 64% of the time, and the later moves are larger.
- **Shape clusters**: k-means recovers gradual absorption, overshoot-reversal (peak ≈ 3× final, lower disagreement), early-move-reverses and slow-drift groups.

Again: the simulator built these effects in. The point is that the pipeline detects them, so it is ready for real data.
