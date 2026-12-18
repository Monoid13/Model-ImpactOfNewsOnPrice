# How fast do stock prices absorb earnings news?

## Question

When a company reports earnings, how much of the price reaction happens straight away, and does the price keep drifting in the same direction afterwards? Has this changed between 2005 and 2026?

## Data

- **Earnings dates:** every earnings 8-K filing (item 2.02) from SEC EDGAR, with the exact time the SEC accepted it.
- **Prices:** daily open and close from Yahoo Finance, adjusted for splits and dividends.
- **Firms:** the 500 largest US-listed companies on SEC's ticker list. 363 of them file 8-Ks; the rest are foreign companies, which report on other forms.

This gives 28,514 earnings announcements from 2005 to 2026. Everything is free and can be downloaded with `src/fetch_data.py`.

## Method

1. **Reaction day.** An 8-K accepted before 9:30am counts on that day; one accepted after 4pm counts on the next trading day. I drop the few released during trading hours, and the cases where trading volume peaked the day before (the press release probably came out earlier than the filing). That leaves 22,828 announcements.
2. **Returns.** For the reaction day I split the move into the overnight gap (previous close to open) and the intraday move (open to close). I then add up returns over the next 1, 5, 20 and 60 trading days.
3. **Market adjustment.** From each stock's return I subtract the average return that day of the other stocks in the sample without earnings news.
4. **Drift test.** I regress the 20-day return after the announcement on the announcement-day return, separately for good news (positive reaction) and bad news. A positive slope means prices keep moving in the same direction (under-reaction). Standard errors are clustered by date, because many firms report in the same weeks.

## Results

### 1. The market is getting faster

The share of the announcement-day move already in the opening price rose from about 50% in 2005 to about 60% in 2024–25, roughly 3 percentage points per decade. Companies have also stopped releasing earnings during trading hours: 18% did in 2005–09, 3% in 2020–26.

![speed](figures/1_speed.png)

### 2. Good news drifts, bad news mostly doesn't

Sorting announcements into fifths by the size of the reaction:

| Reaction quintile | Day 0 | Next day | Days 1–5 | Days 1–20 | Days 1–60 |
|---|---|---|---|---|---|
| Q1 (worst news) | −767 bps | −15 | −25 | −13 | −2 |
| Q5 (best news) | +789 bps | +7 | +11 | +40 | +55 |

Stocks with the best news keep rising for weeks: +40 bps over the next 20 trading days. Stocks with the worst news fall a little further for a few days and then recover.

![quintiles](figures/2_drift_by_quintile.png)

### 3. This holds in every period, strongest in 2015–19

The slope of the 20-day drift on the announcement-day return is larger for good news than for bad news in every period. It is significant for good news in 2015–19 (+0.14, t = 3.6) and 2020–26 (+0.10, t = 2.4). For bad news it is never significant.

Buying the top fifth of reactions at the close and holding for 20 days earned +70 bps (t = 3.6) in 2015–19 but only +21 bps (t = 0.9) in 2020–26, before trading costs.

![periods](figures/3_drift_by_period.png)

## Limitations

- **Survivorship bias.** The firms are *today's* largest companies, so firms that did well after good news are over-represented, especially in early years. As a check, I ran the same test on big price moves on days with **no** earnings news. Up-moves show a slope of +0.09 (t = 1.0). That is not significant, but it is similar in size to the good-news result, so survivorship may explain part of it. Fixing this properly needs prices for delisted companies (e.g. CRSP), which aren't free.
- **The news measure is the price reaction itself**, not an earnings surprise against analyst forecasts.
- **Daily data only.** I can't see how prices move within the first minutes after the open.
- **Costs:** the 20-day trading result is before transaction costs.

## Related work

- Bernard & Thomas (1989, 1990): post-earnings-announcement drift.
- Chan, Jegadeesh & Lakonishok (1996); Brandt, Kishore, Santa-Clara & Venkatachalam (2008): drift measured with announcement-day returns.
- DellaVigna & Pollet (2009); Hirshleifer, Lim & Teoh (2009): investor inattention and slower reactions.
- Martineau (2022), "Rest in Peace Post-Earnings Announcement Drift": drift has largely disappeared for large firms.
- deHaan, Shevlin & Thornock (2015): firms time bad news for after hours.
