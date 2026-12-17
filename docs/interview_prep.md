# Interview Prep: News & High-Frequency Price Formation

How to present this project in a quant interview: the pitch, the theory you must know cold, the results on real data, and the hard questions you should expect, with answers.

---

## 1. The 60-second pitch

> "I studied how firm news gets into prices intraday. I built a pipeline that takes every 8-K from SEC EDGAR, with acceptance timestamps to the second, for the 1,000 largest filers and matches it to 1- and 5-minute bars: 1,566 overnight events, 677 of them earnings. Then I ran an event study with same-day control benchmarks and date-clustered standard errors.
>
> Three findings. First, 95% of 8-Ks are filed outside market hours, so the action is the overnight gap and the open. Second, for earnings only ~55% of the information is in the opening price, 74% by 10:00 and 81% by 10:30, so the first hour still matters. Third, the drift is asymmetric: the biggest positive earnings gaps keep drifting about 1.5% to the next day's close, while negative gaps don't. Buying gap-up earnings stocks at 10:00 and holding to the next close made +70 bps per trade gross, t = 2.4, in one season.
>
> On text: generic sentiment tone predicted nothing, because press releases are always spun. A simple 'guidance raised' flag, which I hand-audited for precision, predicted both the gap and the first 30 minutes after the open.
>
> Two things went wrong along the way. Intraday betas were biased low by the Epps effect and inflated my alphas until I added date-matched controls. My 'guidance lowered' regex had 40% precision, which is exactly where an LLM extractor would help. And it's one season, so I treat it as a hypothesis to test on the next one."

Then **stop talking** and let them dig in. Have the numbers from `results/` memorised.

---

## 2. Theory you must know cold

### Event-study mechanics
- **Abnormal return**: `AR_it = r_it − β_i r_mt` (market model). Here β is estimated from intraday 5-min returns, excluding the overnight bar so that news jumps don't contaminate it.
- **CAR** over [t1, t2] = Σ AR. Test with **date-clustered SEs**, because events cluster (earnings season). Clustering by date fixes cross-sectional correlation, which a plain t-test ignores (Kolari & Pynnönen's point).
- **Control group**: same firm, same time-of-day, sessions without news. This controls for intraday U-shaped volatility and firm-specific vol.
- **Excess-variance method for speed**: `E[CAR(0,h)²]_event − E[CAR(0,h)²]_control` = variance due to news. The share reached by horizon h measures how fast price discovery happens. It works without knowing the sign of the news.

### Microstructure models (be ready to derive)
| Model | Key result | Use here |
|---|---|---|
| **Kyle (1985)** | Price impact λ = σ_v / (2σ_u); the informed trader spreads trades out; price is a martingale | News changes σ_v, so λ should rise around news |
| **Glosten–Milgrom (1985)** | Spread compensates for adverse selection: ask − bid grows with P(informed) | Spreads widen right before/after news (liquidity withdrawal) |
| **Cont, Kukanov & Stoikov (2014)** | ΔP ≈ OFI / (2·depth), linear; explains the square-root law via scaling ([arXiv 1011.6402](https://arxiv.org/abs/1011.6402)) | OFI in the first seconds after news is the "market's interpretation" signal |
| **Square-root impact** | Impact ≈ Y·σ·√(Q/V), universal across assets ([Tokyo evidence](https://arxiv.org/pdf/2411.13965)) | Capacity / cost of trading the post-news drift |
| **Micro-price (Stoikov)** | Fair price = mid + adjustment from imbalance and spread | Better t=0 reference than mid or last trade |
| **Hawkes process** | λ(t) = μ + Σ φ(t − t_i); branching ratio n = ∫φ | Split exogenous (news) from endogenous (reflexive) activity |
| **Hasbrouck information share** | Share of the efficient-price variance attributable to each venue | Options vs. stock vs. ETF: who leads on news |

### Behavioural / empirical anchors
- **Underreaction** (drift): limited attention (DellaVigna & Pollet), complexity, small caps, negative news.
- **Overreaction** (reversal): stale news, attention-grabbing news, retail pressure (Tetlock 2011; Da et al.).
- **PEAD is largely gone in large caps** (Martineau 2022, ["Rest in Peace PEAD"](https://cfr.ivo-welch.info/published/papers/martineau2021rest.pdf)), though contested in 2025 work ([UCLA Anderson summary](https://anderson-review.ucla.edu/is-post-earnings-announcement-drift-a-thing-again)). So a null drift result for large caps is *expected*, not a failure.
- **After-hours jumps**: >90% of earnings releases cause an after-hours jump vs. ~3% otherwise ([Christensen, Timmermann & Veliyev, "Warp Speed Price Moves"](https://arxiv.org/html/2601.08962v1)). Use quotes, not trades, after hours, because trading is sparse.
- **Strategic disclosure timing**: worse news comes after hours and on busy days (deHaan, Shevlin & Thornock; [Stanford GSB](https://www.gsb.stanford.edu/insights/ed-dehaan-want-soft-pedal-shaky-earnings-report-dont-file-friday)). This explains why so few 8-Ks are intraday.
- **Guidance > earnings beat**: guidance cuts move prices more than beats do ([Rees & Twedt](https://psc.ky.gov/pscecf/2012-00221/rateintervention@ag.ky.gov/10252012f/Rees_and_Twedt_-_Earnings_Guidance_and_Beating_Analysts_Forecasts_-_2010.pdf)); withdrawing guidance costs ≈ −4% over 3 days ([Wharton WP](https://accounting.wharton.upenn.edu/wp-content/uploads/2015/04/MS_11072017_wharton.pdf)).
- **EDGAR leakage window**: price moves in the 30 min *before* the acceptance timestamp predict the move after ([AEA 2020](https://aeaweb.org/conference/2020/preliminary/paper/ysbrKYQS)); acceptance → public dissemination is usually < 2 min.

---

## 3. Results to quote

Full table and figures: `docs/real_data_findings.md`. Memorise these:

| Number | Meaning |
|---|---|
| 95% | 8-Ks filed outside market hours |
| 5× | earnings overnight gap vs. no-news nights (280 vs 55 bps median) |
| 55% / 74% / 81% | share of earnings-day information priced at open / 10:00 / 10:30 |
| +147 bps | further drift (10:00 → next close) for the top gap quintile (median gap +5.8%) |
| +70 bps, t=2.45, 56% hit | long gap>0 earnings stocks at 10:00 → next close, gross |
| 0.61 | median intraday beta: the Epps effect |
| t = −0.5 vs t = 2.7 | LM tone vs. "guidance raised" flag predicting the post-open move |
| 1.4× volume within 2 min | intraday filings: confirms EDGAR timestamps |

---

## 4. Hard questions, with answers

**Q: Your universe is today's largest firms. Isn't that look-ahead / survivorship bias?**
A: Yes, slightly. Size is measured at the end of the sample. Over a 60-day window the effect on event-day returns is small, but for a longer backtest I'd use point-in-time index membership (CRSP) or rank by market cap as of each date. I'd say this proactively.

**Q: Why cluster by date rather than by firm?**
A: The dominant correlation is cross-sectional: many firms report in the same week and share market/sector shocks the market adjustment doesn't fully remove. With ~40 sessions, cluster counts are smallish, so I'd also check with a wild-cluster bootstrap. Two-way clustering (firm and date) is the conservative choice.

**Q: The gap isn't tradable. What is?**
A: The post-open drift (open → 10:00, 10:00 → close, next day) conditional on information known at the open: the gap, text features, early volatility. That's why the key regressions put the post-open return on the left and control for the gap.

**Q: How do you know the timestamps are right?**
A: EDGAR acceptance times are recorded to the second in UTC. I validated against known after-close releases (Apple 21:30Z = 16:30 ET). Acceptance → public posting is typically < 2 min. In the intraday profile the volume spike starts at t = 0–2 min, which confirms the alignment. Vendor newswire timestamps are a known source of *fake* leakage (Renault's thesis), which is one reason I use EDGAR.

**Q: How would you get a sentiment signal without look-ahead bias?**
A: The LM lexicon is fixed and dated, so no look-ahead. For LLMs: use a chronologically consistent model (ChronoBERT/ChronoGPT), anonymise entities (Glasserman & Lin), or restrict to post-training-cutoff data, and run a memorisation test (Gao, Jiang & Yan).

**Q: Your R² is tiny. So what?**
A: Intraday returns are mostly noise. An R² of 1–2% on a daily cross-section with ~0 cost and large breadth is economically meaningful (fundamental law: IR ≈ IC·√breadth). What matters is out-of-sample stability and whether the signal survives costs: half-spread + square-root impact at realistic size.

**Q: Multiple testing? You tried a lot of specifications.**
A: Yes, so I treat single t ≈ 1.8 results as hypotheses, not findings. I pre-registered the main tests in the simulator stage (the same four analyses). I'd apply Harvey-Liu-Zhu style thresholds (t > 3) for anything I'd trade, and validate on a later period.

**Q: How would you do this with real HFT data?**
A: Use TAQ/ITCH or LOBSTER: (1) micro-price at the acceptance second; (2) OFI and cancellation rates in the first 500 ms as features; (3) a Hawkes model with a news kernel to separate news-driven from self-excited activity; (4) the excess-variance curve at millisecond resolution; (5) options (OPRA) to test where informed traders go first.

**Q: What would you do next / with more resources?**
A: (1) The intraday supply-chain propagation clock: how fast does firm A's 8-K reach its customers and suppliers? (2) A "pure news" surprise via residualised embeddings (Didisheim, Kelly et al. 2026). (3) EDGAR server logs as a machine-vs-human attention measure. (4) An LLM panel's disagreement as an ambiguity measure.

**Q: Your long-only result could just be market beta. How do you know it isn't?**
A: It was, at first! The median intraday beta was 0.61 because of the Epps effect (asynchronous trading biases high-frequency covariances toward zero). Control firms showed +15 bps/day of "abnormal" return. I switched to a date-matched benchmark: subtract the same-session mean of no-news firms, which is a date fixed effect. The good-news drift survived (+70 bps, t=2.45); the "bad news also rises" result disappeared. A further check would be daily or Dimson betas (summing lead/lag betas).

**Q: Why does good news drift but not bad news? That's the opposite of the literature.**
A: Honest answer: it may be regime-specific (one season, a rising market). Candidate explanations: (1) attention: extreme positive surprises attract momentum/retail buying that continues into day 2; (2) bad news is crowded on the short side faster (borrow is available for large caps), while large good news needs balance-sheet capacity to absorb; (3) analysts' revisions arrive on day 2 and are more aggressive upward. I'd test (3) with revision data and (1) with retail order-flow proxies (sub-penny trades, the Boehmer-Jones-Zhang-Zhang method).

**Q: Why did a regex beat a sentiment dictionary?**
A: Management writes every press release in a positive voice, so tone has no variance that correlates with the news. A guidance raise is a hard, forward-looking fact that changes the cash-flow forecast. The lesson generalises: extract the *decision-relevant facts* (guidance, numbers vs. consensus) rather than score the mood. An LLM is the natural extractor, provided you control look-ahead.

**Q: What's the biggest weakness of your study?**
A: Sample length: 60 days of intraday data, so ~40 sessions of clusters, mostly one earnings season. Effects with t ≈ 2 could be season-specific. The fix is more history from a paid vendor. The pipeline is vendor-agnostic.

---

## 5. Quick-fire concepts they may test

- **Variance of CAR over h minutes under the null**: h·σ²_1min (if returns are i.i.d.); with microstructure noise, add 2σ²_noise (bid-ask bounce). This is why you use mid-quotes.
- **Roll (1984) spread estimator**: s = 2√(−Cov(Δp_t, Δp_{t−1})).
- **Amihud illiquidity**: |r| / dollar volume.
- **Realised variance**: Σ r²_i; bipower variation separates jumps from diffusion (Barndorff-Nielsen & Shephard). Use it to detect the news jump.
- **Information ratio**: IR ≈ IC × √breadth (Grinold).
- **Why winsorise?** Fat tails: a handful of ±20% earnings gaps dominate OLS. Winsorising at 0.5% keeps signs and ranks.
- **Why market-adjust with an intraday β?** Daily β over 40 days is noisy; 5-min β has ~3,000 obs per stock. Drop the overnight bar to avoid news jumps.

---

## 6. The C++ feed engine (`cpp/`): questions to expect

**Q: Walk me through the architecture.**
A: The producer thread runs the source (live HTTP poller, replay or simulator) and pushes trivially copyable `Tick`s into a lock-free SPSC ring buffer. The consumer thread pops them and fans out to sinks. One writer per index means acquire/release is enough, with no locks and no CAS in the hot path.

**Q: Why are head and tail on separate cache lines?**
A: False sharing. The producer writes head and the consumer writes tail. On one cache line, every write would invalidate the other core's copy and the line would ping-pong between cores. I also cache the remote index locally, so each side reads the shared atomic only when the queue *looks* full or empty.

**Q: Your first benchmark dropped 80% of ticks. Why, and what did you do?**
A: The consumer was the bottleneck: `std::ostream` formatting with `setprecision` per tick. I switched to `std::to_chars` into a 64 KiB buffer with block writes, which gave ~4× throughput (≈1.8 M ticks/s) and zero drops. I also split the overflow policy: drop for live data (never stall the network thread), block for replay (finite data, must not be lost).

**Q: You report 35 ms queue latency at full speed but 8 µs at 50 k/s. Which is right?**
A: Both. At saturation the queue is always full, so latency = depth ÷ throughput (Little's law: 65,536 ÷ 1.9 M/s ≈ 34 ms). That is queuing delay, not hop cost. At a realistic rate it's the hop: 41 µs with sleep-backoff, 7.7 µs busy-spinning on a shared VM. On an isolated, pinned core an SPSC hop is ~100 ns, and the remaining gap is VM scheduling and clock calls.

**Q: Is Yahoo a real-time feed?**
A: No. It gives polled snapshots from an unofficial endpoint, with vendor delay plus HTTP round-trip. I keep both the vendor and receive timestamps so the delay is measured, not assumed. For research-grade tick data I'd plug Databento/Polygon or ITCH into the same `Source` interface.

**Q: How would you make it production-grade?**
A: Kernel bypass (Onload/ef_vi/DPDK), binary protocols, core pinning and `isolcpus`, huge pages, PTP hardware timestamps, a memory-mapped journal for deterministic replay, and an order-book builder in place of last-price ticks.

---

## 7. The live 8-K monitor (`cpp/build/edgar_monitor`): questions to expect

**Q: What does it do, in one sentence?**
A: It watches SEC EDGAR's live 8-K feed, maps each filing to a ticker, pulls the press release to flag guidance raises, and tracks the market-adjusted price reaction (+1 to +60 min, then the overnight gap and the 10:00 follow-through), alerting when my backtested rule triggers.

**Q: How fast do you see a filing?**
A: The EDGAR Atom feed showed a filing accepted at 17:27:41 ET by 17:30:37, so the feed itself lags about 1–3 minutes, plus my poll interval (15 s). I log detection latency for every filing. A real desk would use the SEC's PDS push feed or a vendor's machine-readable news, where the delay is milliseconds. That gap is exactly why the edge has to be in the *slow* part of the reaction (10:00 → next close), not the first seconds.

**Q: Why a mutex between the EDGAR and price threads when you built a lock-free queue?**
A: Use the right tool for the rate. 8-Ks arrive a few per minute, so a mutex costs nothing measurable, and `Filing` holds strings (not trivially copyable). The lock-free SPSC queue is for the tick path, where rates are high.

**Q: You found a bug while testing it. What was it?**
A: `map.emplace(f.accession, Tracked{std::move(f)})`. Function-argument evaluation order is unspecified, so the move could run before the key was copied, and every filing was keyed on an empty string. Only one row showed up. The empty accession column in the CSV log gave it away. The fix was to copy the key first.

**Q: How do you avoid look-ahead in a live monitor?**
A: A 1-min bar is stamped at its start and used only once it has closed (ts + 60 s ≤ now). The baseline is the last bar closed *before* the acceptance time, and checkpoints use the last bar closed by acceptance + N minutes. The unit tests check this on a synthetic after-close earnings path with known answers.
