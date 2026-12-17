# Model-NewsOnHFT

How does news move stock prices at high frequency?

- `docs/research_review.md`: a sourced literature review (speed, leakage, LLMs and look-ahead bias, novelty, attention, propagation, options, Hawkes/agent models, data) with a ranked list of research ideas.
- `docs/brainstorm.md`: research notes covering the literature, pitfalls, creative approaches beyond "big dataset + sentiment", and a roadmap.
- `src/simulate.py`: a synthetic tick-level simulator of news events (surprise, novelty, disagreement).
- `src/analysis.py`: an intraday event study, surprise-vs-sentiment regressions, a first-500 ms order-flow classifier, and reaction-shape clustering.

```bash
python src/analysis.py   # requires numpy, pandas
```
