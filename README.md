# Model-ImpactOfNewsOnPrice

How news moves stock prices, from milliseconds to months.

## Read

- `docs/long_sample_findings.md`: main results (2005–2026)
- `docs/real_data_findings.md`: intraday study of one earnings season
- `docs/research_review.md`: literature review

## Run

```bash
python src/long/fetch_long.py && python src/long/event_study_daily.py   # long-sample study
cmake -S cpp -B cpp/build && cmake --build cpp/build -j                  # C++ tools
cpp/build/edgar_monitor                                                  # live 8-K monitor
```
