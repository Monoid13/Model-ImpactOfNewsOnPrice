# Model-NewsOnHFT

How does news move stock prices at high frequency?

- `docs/long_sample_findings.md`: **22-year out-of-sample test (2005–2026)**: 54k earnings 8-Ks × daily prices; speed of price discovery over time, day-0 continuation (with an open-price-noise correction), good- vs bad-news drift, regime and attention effects, industry information transfer with a 5-minute intraday propagation clock.
- `docs/real_data_findings.md`: **real-data results**. 1,566 SEC 8-K events × intraday bars for 745 US firms: speed of price discovery, asymmetric post-earnings drift, a tradable test with costs, and text (tone vs. guidance) features.
- `docs/interview_prep.md`: pitch, theory to know cold, numbers to memorise, hard questions with answers.
- `docs/research_review.md`: a sourced literature review (speed, leakage, LLMs and look-ahead bias, novelty, attention, propagation, options, Hawkes/agent models, data) with a ranked list of research ideas.
- `docs/brainstorm.md`: research notes covering the literature, pitfalls, creative approaches beyond "big dataset + sentiment", and a roadmap.
- `cpp/`: **C++ live tools**: `edgar_monitor` (live SEC 8-K feed → real-time market-adjusted price reaction, guidance flag, study-rule alerts) and the (Yahoo live polling / bar replay / simulator → lock-free SPSC queue → CSV/console sinks), ~1.8M ticks/s. See `cpp/README.md`.
- `src/simulate.py`: a synthetic tick-level simulator of news events (surprise, novelty, disagreement).
- `src/analysis.py`: an intraday event study, surprise-vs-sentiment regressions, a first-500 ms order-flow classifier, and reaction-shape clustering.

```bash
python src/analysis.py                                # simulated-data pipeline (numpy, pandas)
python src/real/fetch_data.py --n-firms 1000          # SEC EDGAR 8-Ks + Yahoo 1m/5m bars -> data/raw/
cd src/real && python event_study.py && python text_features.py && python figures.py   # -> results/
```

C++ feed engine:

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build -j && (cd cpp/build && ctest)
cpp/build/pricefeed --source yahoo --symbols AAPL,MSFT,NVDA --interval-ms 1000 --out live.csv
cpp/build/edgar_monitor --tickers-file data/raw/company_tickers.json --lookback-min 120
```
