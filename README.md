# Model-ImpactOfNewsOnPrice

How fast do stock prices react to earnings news, and do they keep drifting afterwards? An event study of 28,514 earnings announcements by large US companies, 2005–2026, using free data from SEC EDGAR and Yahoo Finance.

Results are in [REPORT.md](REPORT.md).

## Run it

```bash
pip install -r requirements.txt
SEC_USER_AGENT="Your Name your@email.com" python src/fetch_data.py   # download data (~15 min the first time)
python src/build_events.py                                          # one row per announcement
python src/analysis.py                                              # results/summary.txt and figures/
```

## Files

- `src/fetch_data.py`: downloads earnings filing dates (SEC) and daily prices (Yahoo)
- `src/build_events.py`: works out the reaction day and returns for each announcement
- `src/analysis.py`: tables and figures
- `REPORT.md`: write-up
