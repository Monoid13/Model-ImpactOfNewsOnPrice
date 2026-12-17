# Model-NewsOnHFT

How does news move stock prices at high frequency?

- `docs/brainstorm.md`: research notes covering the literature, pitfalls, creative approaches beyond "big dataset + sentiment", and a roadmap.
- `src/simulate.py`: a synthetic tick-level simulator of news events (surprise, novelty, disagreement).
- `src/analysis.py`: an intraday event study, surprise-vs-sentiment regressions, a first-500 ms order-flow classifier, and reaction-shape clustering.

```bash
python src/analysis.py   # requires numpy, pandas
```
