# Real-Data Findings: SEC 8-K Filings and Intraday Prices

**Data:** every 8-K / 8-K/A filed by the 1,000 largest EDGAR filers, with acceptance timestamps to the second. These are matched to 5-minute (60 days) and 1-minute (30 days) bars for each stock and SPY. The final sample is 745 firms with 8-Ks, 41 sessions (2026-10-21 → 2026-12-17), **1,566 overnight 8-K events** (677 earnings), 27,202 control firm-sessions and 79 intraday filings.

**Method:** abnormal return = r − β·r_SPY (β from intraday 5-min returns), then minus the same-session mean of control firms. Controls are same-firm sessions with no 8-K on D−1 or D. Standard errors are clustered by date. Returns are winsorised at 0.5%.

Reproduce: `python src/real/fetch_data.py --n-firms 1000 && cd src/real && python event_study.py && python text_features.py && python figures.py`. Full output: `results/event_study_8k.txt`, `results/text_features_8k.txt`.

---

## Headline results

| # | Finding | Evidence |
|---|---|---|
| 1 | **95% of 8-Ks are filed outside market hours** | 79 intraday vs. 1,566 overnight filing-sessions; consistent with strategic disclosure timing (deHaan, Shevlin & Thornock) |
| 2 | **Earnings gaps are 5× normal; other 8-K items barely move prices** | Median \|gap\|: earnings 280 bps vs. control 55 bps; items 1.01/5.02/7.01/8.01 are 0.9–1.2× control. Earnings-day volume is 2.5× normal |
| 3 | **Only ~55% of earnings information is in the opening price**; 64% by +5 min, 74% by +30 min, 81% by +60 min | Excess-variance decomposition (fig. 1). The next close adds a further 25%: news keeps arriving on day 2 (analyst revisions, conference-call digestion) |
| 4 | **Asymmetric drift: good earnings news under-reacts; bad news doesn't** | Top gap quintile (median +580 bps) drifts a further **+147 bps** from 10:00 to the next close; bottom quintile shows no continuation (fig. 2). Regression slope after 10:00 for gap>0: +0.10 (t=2.7) to the close, +0.17 (t=2.4) next day; gap<0: ≈0 |
| 5 | **Tradable version:** long earnings stocks with gap>0 at 10:00, hold to the next close | **+70 bps per trade gross (t=2.45), 56% hit rate**, +60 bps net of 10 bps round-trip. The short side (gap<0) loses money. Placebo on controls with large gaps: −4 bps (t=−0.2) |
| 6 | **Bad-news gaps bounce in the first 30 min** | open→10:00 on gap, gap<0: −0.11 (t=−2.15), i.e. about 11% of a negative gap reverses by 10:00 |
| 7 | **Generic text tone is useless; extracted facts are not** | Loughran-McDonald tone does not predict the gap (t=−0.5): press releases are uniformly spun. A "guidance raised" flag predicts the gap (+37 bps per sd, t=2.2) **and the open→10:00 move beyond the gap** (+20 bps per sd, t=2.7), information that is known *before* the open |
| 8 | **No evidence of leakage in the last hour before after-close filings** | Gap on previous last-hour return: earnings +0.07 (t=0.4), sign agreement 52.7% (controls 49.1%) |
| 9 | **Intraday filings: volume reacts within 0–2 minutes of EDGAR acceptance** | 1-min profile (n=25): volume 1.4× baseline at t=0–2 min vs. 1.06–1.08× before. This validates the timestamps and the < 2 min dissemination lag |

![absorption](../results/fig_absorption.png)
![quintiles](../results/fig_gap_quintiles.png)

---

## Things I got wrong first (good interview material)

1. **The Epps effect contaminated my abnormal returns.** The median intraday β was 0.61, because high-frequency betas are biased toward zero by asynchronous trading. In a rising market that left about +15 bps/day of market drift in the "abnormal" returns, even in control sessions. At first, long-gap>0 looked like +125 bps and short-gap<0 *lost* 58 bps, i.e. everything went up. Fix: subtract the same-date control mean, a date fixed effect. After the fix: +70 bps (t=2.45) on the long side, and the short side is ~insignificant.
2. **My regex for "guidance lowered" had ~40% precision.** "Guidance … presented *below*" matched "below", and "lowering *operating expense* guidance" is good news. After a hand audit I kept only the "raised" flag (~80% precision). Negative guidance is phrased euphemistically ("now expects", "updates"). This is where an LLM extractor would genuinely add value over a lexicon.
3. **The non-earnings speed curve looks dramatic (204% at the next close), but it is mostly noise.** Excess volatility at the close is only ~145 bps, so ratios of small differences blow up. I report it but don't interpret it.

## Caveats (say these before they ask)

- **One earnings season** (Q3 2026 reports). The good-news drift could be regime-specific (e.g. a momentum-friendly market). It contrasts with Lopez-Lira & Tang, who find stronger drift after *negative* news, and with Martineau (2022), who finds no PEAD in large caps. It needs out-of-sample confirmation on another season.
- **Multiple testing:** I ran ~40 regressions. Results with |t| < 3 are hypotheses. Pre-registered next test: the same long-gap>0 rule on the Q4 2026 season (late January – February 2027).
- **Universe chosen by current size** (mild look-ahead/survivorship bias).
- **Yahoo bars, not quotes:** the "open" is the first regular-session price. The after-hours price path (where >90% of earnings jumps start, per Christensen et al.) is not observed.
- **Costs:** 10 bps round-trip is reasonable for large caps at 10:00 but optimistic on earnings days, when spreads widen. Square-root impact limits capacity.

## What this adds to the literature review

- The **55% at open → 74% by 30 min** curve agrees with the after-hours literature (most of the adjustment happens fast, but not instantly in the regular session) and with Louhichi-style "no profits after 15 minutes" for the *average* event. The exception is the **tail of large positive surprises**.
- The text result agrees with Rees & Twedt (guidance matters more than tone) and with the LLM papers' point that *what* is said beats *how* it is said.
