# Long-Sample Findings (2005–2026): Testing the One-Season Results Out of Sample

The intraday study (`docs/real_data_findings.md`) covered one earnings season (Oct–Dec 2026). This study tests its claims, and hypotheses from the literature, on **22 years of daily data**:

- every 8-K in EDGAR's full history for the 1,000 largest filers (202,986 filings);
- daily split- and dividend-adjusted open and close since 2004;
- **54,132 earnings 8-Ks** (item 2.02) across 743 firms;
- 40,653 announcer–industry-peer events;
- a new 5-minute intraday "propagation clock" for the 2026 season.

Reproduce:

```bash
python src/long/fetch_long.py --n-firms 1000
python src/long/event_study_daily.py
python src/long/robustness.py
python src/long/spillover.py
python src/long/text_long.py
python src/long/fetch_xbrl.py && python src/long/sue.py && python src/long/fig_drift_decay.py
python src/long/item_study.py
python src/long/liquidity.py && python src/long/drift_break.py
python src/macro/fetch_macro.py && python src/macro/macro_study.py && python src/macro/fig_beta.py
python src/long/fetch_shortvol.py && python src/long/shortvol_study.py
cd src/real && python intraday_spillover.py
```

Raw output: `results/long_event_study.txt`, `long_robustness.txt`, `long_spillover.txt`, `long_text.txt`, `intraday_spillover.txt`.

## Design

| Choice | Why |
|---|---|
| Gap = ln(O_t/C_{t−1}), intraday = ln(C_t/O_t), from adjusted daily prices | Splits the reaction into "before the open" and "during day 0" |
| Abnormal = raw − same-day mean of universe firms with no earnings within ±1 day | A date fixed effect; avoids the biased intraday betas (Epps effect) found in the first study |
| News measure = announcement return R0 (gap + day-0 intraday) | Return-based drift (Chan, Jegadeesh & Lakonishok 1996; Brandt et al. 2008); no paid analyst data needed |
| Event day from EDGAR acceptance time; drop "timing-suspect" events (volume peaked the day *before*) | Older firms often filed the 8-K hours after the press release. The share of suspect events fell from 17% (2005–09) to 11% (2025–26) |
| Standard errors clustered by date + year-by-year slopes (Fama-MacBeth-style) | Announcements cluster in earnings season |
| Placebos on no-news days | Separates news effects from microstructure artefacts |

Main sample: **42,569 overnight, timing-consistent earnings events**.

## Results

### 1. Disclosure timing has changed
Intraday earnings 8-Ks fell from **21.5% (2005–09) to 2.1% (2025–26)**. Nearly every large firm now reports before the open or after the close, split about evenly.

### 2. Price discovery is getting faster: more of the move happens before the open
- The median share of the day-0 move already in the opening gap rose from **46–51% (2005–09) to 55–60% (2024–26)**: +3.2 percentage points per decade (fig. `fig_long_speed.png`).
- In excess-variance terms, the open's share of the day-0 reaction rose from 57% to 71%.
- This is consistent with growing after-hours and pre-market trading and with Martineau (2022).

![speed](../results/fig_long_speed.png)

### 3. After the open, prices keep moving in the news direction (day-0 under-reaction)
- **Pitfall found:** a naive regression of open→close on the gap is biased toward *reversal* by noise in the opening print, since an error in the open enters the gap as +e and the intraday return as −e. The proof: big **no-news** gaps "reverse" by 15–26% (t ≈ −3 to −4).
  - So the apparent "attention-driven open reversal" (Berkman et al. 2012) in this data is an artefact, and I discarded it.
- **Correction:** subtract the same-year slope on no-news days. Net continuation after the open:
  - **good news +0.11 (t=4.2)**, **bad news +0.20 (t=7.7)**;
  - positive in most of the 22 years; **2026 ranks 10th/22 (good) and 16th/22 (bad), i.e. typical** (fig. `fig_long_day0_continuation.png`).
  - This net figure is an upper bound, because no-news gaps also revert for liquidity reasons.
- **A cleaner check that never uses the opening print** (2026, 5-min bars): 9:35→close regressed on prev close→9:35 gives **+0.12 (t=2.4) for good earnings news**, ≈0 for bad news, and ≈0 for no-news moves.

![day0](../results/fig_long_day0_continuation.png)

### 4. After day 0, only good news drifts (H1 asymmetry), and it is fading
| Horizon (from D close) | good news slope on R0 | bad news slope on R0 |
|---|---|---|
| next day | +0.014 (t=2.5) | +0.006 (t=1.2) |
| days 1–5 | +0.015 (t=1.5) | −0.001 (t=−0.1) |
| days 1–20 | **+0.045 (t=2.5)** | +0.007 (t=0.4) |
| days 1–60 | **+0.095 (t=3.1)** | +0.007 (t=0.3) |

- Year-by-year, the good-news 20-day slope is positive in **77% of years** (Fama-MacBeth t = 2.4). The bad-news slope is positive in 50% of years (t = 0.7).
- **By period:** good-news drift peaks in 2015–19 (20-day slope +0.10, t = 3.3). It is not significant after 2020 except at the **next-day** horizon (2024–26: +0.027, t = 2.2). That fits "PEAD is fading in large caps".
- **This contradicts most of the literature, where bad news drifts more** (short-sale constraints, disagreement; Hou 2007 for industry lead-lag). Possible reasons:
  - **(a) Survivorship:** the universe is *today's* 1,000 largest firms, so firms that kept rising after good news are over-represented in older data. This is the main threat. The asymmetry is weakest in recent years, where the bias is smallest.
  - **(b) Large caps:** they are easy to short, so bad news is priced quickly.
- **Tradable:** buying top-quintile reactions at the D close earns +9 bps the next day (t = 2.9) and +39 bps over 20 days (t = 3.9), before costs. The next-day trade is below realistic round-trip costs; the 20-day number is exposed to survivorship.

### 5. Market regime changes the asymmetry (H7)
- After a **down market** (prior 20 days): good news continues (+0.031, t = 1.8) and **bad news reverses** (−0.047, t = −2.6).
- After an **up market**: bad news continues (+0.029, t = 2.4).
- High vs. low VIX: no significant difference.
- So which side drifts depends on the market state. That may explain why single-season studies (including mine) disagree with each other.

### 6. Attention effects: Friday and busy days (H2, H3)
- **Immediate response is weaker on Fridays** (median |R0| 256 vs 330 bps) and on **busy days** (308 vs 327 bps). This matches DellaVigna & Pollet (2009) and Hirshleifer, Lim & Teoh (2009).
- **Delayed response:** the interactions with R0 are positive, as predicted, but not significant (Friday +0.017, t = 0.4; busy +0.017, t = 0.8). Only 6% of large-cap earnings 8-Ks are filed on Fridays.
- So the inattention effect shows up in the immediate reaction but not clearly in the delayed one, for large caps.

### 7. The earnings announcement premium looks like a survivorship artefact here (H6)
- The announcement-window abnormal return is +26 bps overall (pre-5-day +9, gap +10, intraday +7; all t > 3).
- But it **shrinks from +32 bps (2005–09, t = 4.1) to +5 bps (2024–26, t = 0.6)**. That pattern fits survivorship bias, or the documented "disappearing" premium, so I don't treat it as a robust effect in this sample.

### 8. Industry information transfer: large on day 0, gone after
| Peer response to the announcer's R0 | slope (t) |
|---|---|
| peer opening gap on D | +0.016 (22.6) |
| peer open→close on D | **+0.028 (27.7)** |
| peer next day | +0.001 (1.0) |
| peer D+2..D+5 | −0.001 (−0.5); bad news −0.007 (−2.2) |

- Peers move about **4.4 bps per 100 bps** of the announcer's day-0 move, all on day 0.
- In daily data, about **two-thirds of the peer response comes during the session**, not at the open. The announcer's overnight gap predicts the peers' intraday move even controlling for the peers' own gap (+0.011, t = 10.8): **slow diffusion within the day**.
- **Peers increasingly react at the open:** their gap response rose from 0.009 (2005–09) to 0.022 (2024–26).
- **Intraday clock, 2026 (5-min bars, 648 announcers):** peers price **81% of the transfer at the opening print, 93% by 9:35, about 100% by 11:00**. After 9:35 the announcer's gap no longer predicts peer returns (t = −0.9). The day-0 catch-up visible in 22 years of daily data has **compressed to roughly five minutes** in 2026.
- **Bad-news transfer slightly over-reacts:** peers of bottom-quintile announcers recover 8.5 bps over D+2..D+5 (t = 3.6).
- **No late-announcer over-reaction** (Thomas & Zhang 2008): the transfer-day move does not predict the late announcer's own reaction (t = 0.5, n = 181,811). That fits Chung, Hrazdil & Trottier (2015), who found the anomaly decayed.

### 9. Text across 22 years: hard facts beat tone, and everything is priced by the day-0 close
Stratified random sample of **8,797 press releases** (Exhibit 99; up to 400 per year, 2005–2026), with the same features as the 2026 study:
- **"Guidance raised" flag** (hand-audited precision ~80%):
  - predicts the announcement reaction R0 at **+37 bps per sd (t = 5.8)**;
  - positive and significant in **every period** (2005–09 +33, 2010–14 +40, 2015–19 +24, 2020–23 +43, 2024–26 +52 bps);
  - the share of releases that raise guidance grew from 12% to 21%.
- **Loughran-McDonald tone:** +16 bps per sd (t = 2.4) overall, but **not significant in any single period**. Negative-word share and numeric density add little.
- **After day 0, no text feature predicts returns** once R0 is controlled for (guidance: next day t = 1.1, days 1–5 t = 0.1, days 1–20 t = −1.1). The market finishes incorporating the text by the close of the announcement day.
  - This matches the 2026 intraday result, where the guidance flag predicted the first 30 minutes after the open but not the next day.
  - The text-based opportunity, if any, is *intraday on day 0*, which needs low latency. It is not a multi-day drift.
- Within good-news events, guidance raisers drift slightly more over days 1–5 (+17.9 vs +14.1 bps), a difference too small to be significant.

### 10. Fundamental surprise (SUE from SEC XBRL) vs the price reaction, 2011–2026
- **Data:** quarterly diluted EPS for every filer from SEC XBRL "frames" (500k facts). SUE = (EPS_q − EPS_{q−4}) / std of prior changes (Bernard & Thomas). Matched to 24,957 earnings events (689 firms, 2011–2026; the first period bucket "2010–14" therefore covers 2011–14) (`src/long/sue.py`, `results/long_sue.txt`).
- **Prices respond to the fundamental surprise:** top-minus-bottom SUE decile = **+212 bps on the announcement day (t = 11.8)**, rising from +190 (2010–14) to +258 bps (2024–26).
  - But the rank correlation of SUE with the reaction is only **0.10**. A seasonal-random-walk EPS surprise explains little of the price move; expectations, guidance and the rest of the release dominate (consistent with the guidance result in §9).
- **Classic PEAD is weak in large caps:** D10−D1 drift over 60 days = +42 bps (t = 1.2), and **−4 bps in 2024–26**. This matches Martineau (2022), "Rest in Peace PEAD", with a fundamental measure rather than a price-based one.
- **Horse race, drift on [SUE rank, R0 rank]:**
  - **SUE beats the price reaction** up to 20 days: d1 SUE +17 bps (t = 3.4) vs R0 +6 (t = 1.0); d1_20 SUE +54 (t = 3.1) vs R0 +34 (t = 1.7). This is the opposite of Brandt et al. (2008) at short horizons; at 60 days R0 takes over.
  - **But only until 2019:** SUE 20-day effect +81 bps (2010–14, t = 3.0), **+138 bps (2015–19, t = 5.6)**, then −9 (2020–23) and −20 (2024–26), both insignificant.
- **When fundamentals and price agree on good news, it drifts. Or rather, it used to** (fig. `fig_long_drift_decay.png`):
  - good SUE + good price: 20-day drift **+71 bps (2010–14, t = 2.8), +133 bps (2015–19, t = 6.7)**, then +28 (2020–23, n.s.) and −22 (2024–26).
  - bad SUE + bad price: next-day continuation before 2020 (−17 to −20 bps, t ≈ −2 to −2.5), gone after.
- **When they disagree, price wins:**
  - good SUE + bad price: no 60-day recovery (−9 bps), only a small days 1–5 bounce (+19 bps, t = 1.9);
  - bad SUE + good price: no reversal (+25 bps over 60 days, n.s.).
  - The market's reading of the full release beats backward-looking EPS arithmetic.

![decay](../results/fig_long_drift_decay.png)

### 11. News beyond earnings: 8-K item taxonomy (2005–2026)
81,653 single-item, non-earnings 8-Ks, with no earnings within ±2 sessions (`src/long/item_study.py`, `results/long_items.txt`).
- **On the filing day most items barely move large-cap prices:** median |reaction| is 0.9–1.6× a normal day.
  - The largest are unregistered equity sales (1.56×, dilution), restructuring (1.35×), debt-acceleration triggers (1.31×), delisting notices (1.29×) and restatements / item 4.02 (1.25×).
  - Over the 5-day window ending on the filing day the multiples are 1.45–2.25×: part of the news reaches prices before the 8-K, which may be filed up to 4 business days after the event.
- **Direction:** most item means are insignificant at the filing date. The exception is **officer/director changes (5.02): −6.7 bps (t = −4.9)** over 19,341 filings. Impairments (2.06) are −27 bps (t = −1.7) and delisting notices −18 bps (n.s.).
- **No reliable drift after non-earnings news:** pooled 20-day slope on the reaction ≈ 0 for good and bad news. "Other events" (8.01) drift −13 bps (t = −2.7), but with ~20 items tested that is within multiple-testing noise.
- **Strategic timing is visible in the data:** mean reaction is **+4.7 bps for intraday filings (t = 3.4), −2.4 bps after the close (t = −2.3), −3.1 bps on Friday nights**. Better news goes out during trading hours and worse news after them, matching deHaan, Shevlin & Thornock and Patell & Wolfson.
  - Bad-news items are more often filed after the close: delisting notices 78% (20% on Friday nights), restatements 76%, versus 43% for Reg FD disclosures.
  - Lee, Mucklow & Ready (1993), spreads and depths around earnings ([RFS](https://econpapers.repec.org/RePEc:oup:rfinst:v:6:y:1993:i:2:p:345-74)); Krinsky & Lee (1996) ([JF](https://ideas.repec.org/a/bla/jfinan/v51y1996i4p1523-35.html)); Yohn (1998) ([RQFA](https://ideas.repec.org/a/kap/rqfnac/v11y1998i2p165-82.html))
- Corwin & Schultz (2012), high-low spread estimator ([JF](https://econpapers.repec.org/RePEc:bla:jfinan:v:67:y:2012:i:2:p:719-760)); critique and the close-high-low alternative cited in MPRA working papers ([MPRA 81512](https://mpra.ub.uni-muenchen.de/81512/9/MPRA_paper_81512.pdf))
- Savor & Wilson (2013), macro announcement premium, JFQA; Savor & Wilson (2014), *Asset Pricing: A Tale of Two Days*, JFE (cited from memory)
- Lucca & Moench (2015), *The Pre-FOMC Announcement Drift* ([NY Fed SR512](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr512.pdf)); [Liberty Street Economics 2018 update](https://libertystreeteconomics.newyorkfed.org/2018/11/the-pre-fomc-announcement-drift-more-recent-evidence.html)
- Engelberg, Reed & Ringgenberg (2012), *How Are Shorts Informed?* ([JFE](https://ideas.repec.org/a/eee/jfinec/v105y2012i2p260-278.html)); Boehmer, Jones & Zhang, daily shorting flows ([NY Fed conference](https://www.newyorkfed.org/medialibrary/media/research/conference/2010/cb/Boehmer_Jones_Zhang1.pdf)); Zhu (2024) via [Alpha Architect](https://alphaarchitect.com/2024/06/short-positions/); Diether, Lee & Werner ([NBER conf.](https://users.nber.org/~confer/2005/mmf05/werner.pdf)); Christophe, Ferri & Angel (2004), cited via later papers ([Christophe & Hsieh summary](https://www.wallstreethorizon.com/news/christophe-hsieh))
- Lerman & Livnat (2010) also find good news in 8-Ks generates larger event-date reactions than bad news, which they attribute to management releasing good news earlier.

### 12. Survivorship placebo: is the good-news drift an artefact?
If survivorship drove the good-news drift, large *no-news* up-moves at the same firms should drift too.
- **No-news up-moves:** 20-day slope −0.06 (t = −0.6), vs **+0.045 (t = 2.5) after good earnings news**. The 20-day result is not a survivorship artefact. At 60 days, no-news up-moves lean positive in 2005–14 (+0.45, t = 1.5), so the 60-day good-news figure (+0.095) is partly inflated.
- **No-news down-moves *reverse*:** 60-day slope −0.48 (t = −2.2), mostly in 2005–14 (−0.84, t = −2.4). That is the survivorship signature: firms that fell and recovered are the ones in today's universe.
  - **This means "bad news doesn't drift" is partly caused by survivorship.** Relative to the placebo, bad earnings news *does* show continuation.
  - So the H1 asymmetry is weaker than the raw numbers suggest and should not be treated as established without delisted-firm data.

### 13. Volume and volatility around earnings: activity builds two days early (2005–2026)
42,500 overnight earnings 8-Ks, each measured against its own baseline (lags −60..−20) (`src/long/liquidity.py`, `results/long_liquidity.txt`, fig. `fig_long_volume_vol.png`).
- **Profile:** volatility (squared high-low range) and volume are at baseline until day −2.
  - They rise on day −1 (volatility 1.22×, volume 1.34×), peak on day 0 (**volatility 5.2×, volume 2.4×**), and return to baseline within about a week.
  - Day 0 concentrates more and more of the stock's movement: its volatility multiple rose from 3.9× (2005–09) to 6.4× (2024–26).
- **Pre-announcement trading anticipates *how big* the news will be, not *which way*:**
  - abnormal volume over days −3..−1 rises ~1.2% per 1% of the coming announcement move (**t = 27**), significant in every period;
  - abnormal pre-announcement volatility also rises (t = 9.7);
  - but pre-announcement volume is unrelated to the *sign* of the coming move (t = 1.0).
  - This is consistent with Lee, Mucklow & Ready (1993): trading anticipates the uncertainty, not leaked direction. Positioning and hedging ahead of uncertain news fit this; leakage of the direction does not.
- **Spreads could not be measured reliably.** The Abdi–Ranaldo (2017) close-high-low estimator is too noisy for large caps (true spreads of a few bps are swamped by volatility; the profile jumps between adjacent days and is undefined in 2015–19). Testing the predicted spread widening (Lee et al. 1993; Yohn 1998) needs quote data (TAQ).
- **Mistake caught:** an earlier version scaled volatility by the baseline *mean* of a skewed squared range but reported *medians*, which made every day look ~0.7× "baseline" and invented a "pre-announcement quiet period". With a median baseline the pre-period sits at ~1×. There is no quiet period.

![volume-vol](../results/fig_long_volume_vol.png)

### 14. When did the earnings drift stop? (rolling estimates)
Rolling 8-quarter windows of the 20-day drift after "agree-good" news (top-30% SUE and top-30% announcement return) (`src/long/drift_break.py`, `results/long_drift_break.txt`, fig. `fig_long_drift_break.png`).
- The drift rose from about +50 to +175 bps between 2013 and 2019, then **collapsed through 2020–21 to about 0**, **partly revived in 2023–24 (+60 to +90 bps, t up to 2.3)**, and is near zero or negative in windows ending in 2026.
- **Best single break: 2020Q2** (+111 → +1 bps, t = −3.5; a searched break needs t ≳ 3 to be convincing, so this is borderline-significant).
  - Breaks at **Oct 2019 (zero-commission retail brokerage)** and **Mar 2020 (COVID)** fit almost equally well (t ≈ −3.3); they are five months apart and can't be told apart with this data.
  - A break at **Nov 2022 (ChatGPT)** fits worse (t = −1.9), so the decline is not mainly an LLM-adoption effect, unlike the LLM-signal decay in Lopez-Lira & Tang. The 2025–26 fade could be, but it is too recent to test.
- The good-news slope on R0 tells the same story (peak 2016–19, near zero 2020–23, brief 2024 rebound).
- **Interpretation (hypotheses, not established):**
  - the 2020 retail and options boom brought heavy, fast attention to earnings, so prices finish adjusting sooner;
  - systematic funds arbitraged a well-known anomaly;
  - survivorship inflated the pre-2020 numbers (§12), which would make the "collapse" partly an artefact of selection weakening over time.

![break](../results/fig_long_drift_break.png)

### 15. Macro news: FOMC, jobs (NFP) and CPI announcements
Calendars: 175 scheduled FOMC meetings (federalreserve.gov, 2005–2026), 226 Employment Situation and 225 CPI releases (bls.gov archive, 2008–2026). Market: SPY daily (and hourly for 2024–26); cross-section: the ~1,000-stock daily panel (`src/macro/fetch_macro.py`, `src/macro/macro_study.py`, `results/macro_study.txt`, fig. `fig_macro_beta.png`).
- **FOMC days carry a premium; jobs and CPI days don't:**
  - SPY earns **+23.5 bps on FOMC days vs +3.5 bps on other days (t = 2.1)**; NFP +5.7 and CPI +2.4 bps (n.s.).
  - The 08:30 releases raise opening-gap volatility (|gap| 56 / 51 vs 44 bps) but not average returns.
  - **The FOMC premium is concentrated in 2005–09** (+65 bps, t = 2.8). From 2010 it is insignificant (2015–19: −1 bps; 2020–26: +10 bps).
- **Pre-FOMC drift (Lucca & Moench 2015):**
  - the **overnight gap into FOMC days is still positive**: +21 bps (2005–14, t = 2.0), **+15.5 bps (2015–26, t = 2.7)**, +22 bps (2020–26, t = 2.6) vs ~+3 bps on other days;
  - but with hourly bars (2024–26, 24 meetings), previous close → 13:30 is only +7 bps (t = 0.7), so the morning gives part of it back;
  - after 13:30, FOMC days average −24 bps (t = −1.5). Low power.
  - This is consistent with the New York Fed's 2018 note that the drift weakened after publication, but some of it remains in the overnight session.
- **"Beta pays only when macro news arrives" (Savor & Wilson 2014) replicates:**
  - each day I regressed firms' returns on their pre-estimated beta. The average slope is **+16.7 bps per unit beta on announcement days (t = 2.8)** and **−0.2 bps on other days (t = −0.1)**; on FOMC days alone, +43.9 bps (t = 3.9);
  - by beta decile, announcement-day returns rise steadily **from 5 bps (lowest beta) to 29 bps (highest)**, while on other days every decile earns ~3 bps;
  - the FOMC-day beta premium is strongest in 2005–09 (+98, t = 2.8), absent in 2015–19 (−2), and **back in 2020–26 (+56, t = 2.6)**, even though SPY's own FOMC-day return in 2020–26 is insignificant. High-beta (mostly tech/growth) stocks rallied on FOMC days beyond what the market move implies, which fits rate sensitivity rather than pure beta.
- **No macro-day distraction for large caps:** earnings whose reaction day is an 08:30 NFP/CPI morning move *more*, not less (log|R0| +8%, t = 2.7), with no difference in drift (R0×macro +0.019, t = 0.7). Unlike same-day *earnings* clutter (§6), macro news does not dampen the reaction to firm news.
- **Interpretation:** macro announcements resolve systematic uncertainty, so on those days prices reward systematic risk (beta). Firm news resolves idiosyncratic uncertainty, so it does not.
  - The FOMC premium and the pre-FOMC drift were largest in the crisis years and have shrunk since they were published.
  - The overnight pre-FOMC gap and the 2020–26 beta premium on FOMC days are the parts that still show up.

![beta](../results/fig_macro_beta.png)

### 16. Who trades on news? Short selling around earnings (FINRA Reg SHO, 2018–2026)
FINRA's daily short-sale volume for every stock (public CDN files from Aug 2018; 1.77M firm-days), matched to 19,463 earnings events. Short ratio = short / total volume reported to FINRA (off-exchange trades; mean 48%, including market makers' liquidity-providing short sales). "Abnormal" = minus the firm's own mean over sessions −60..−20 (`src/long/fetch_shortvol.py`, `src/long/shortvol_study.py`, `results/long_shortvol.txt`).
- **Short sellers partly anticipate the direction of earnings news:**
  - abnormal shorting in days −5..−1 predicts a lower announcement reaction: **−11.6 bps per sd (t = −2.25)**; **−12.2 bps (t = −2.35)** controlling for the prior 5-day return, which itself has no effect;
  - least-shorted fifth of stocks +27 bps on average, most-shorted fifth −4 bps;
  - the effect on the *probability* of bad news is weaker (t = 1.5), and pre-event shorting does not predict the *size* of the move (t = −0.9).
  - This is the mirror image of §13: **total volume anticipates how big the news will be; short volume anticipates which way.** It is consistent with Christophe, Ferri & Angel (2004), though weak, and with Engelberg, Reed & Ringgenberg's (2012) "weak evidence of anticipation".
- **Shorting reacts to the news but does not predict the drift:**
  - abnormal short ratio jumps **+4.0 pp on bad-news days** (+1.5 pp on good-news days) and is back near zero the next day;
  - shorting on day 0 or day 1 does not predict the drift over days 2–5 or 2–20 (all |t| < 1.3).
  - Engelberg et al.'s "short sellers profit from processing news" does not show up in this large-cap, post-2018 sample.
- **Outside earnings, the daily short ratio predicts returns:**
  - abnormal short ratio today predicts the next day's abnormal return at **−2.1 bps per sd (t = −4.6)** and the next 5 days at **−4.0 bps (t = −4.1)**;
  - it survives controlling for same-day return reversal (−1.9, t = −4.1; −3.4, t = −3.4);
  - the least-shorted decile earns +9 bps over the next week and the most-shorted −4 bps. That is consistent with the daily-shorting literature (Diether, Lee & Werner; Boehmer, Jones & Zhang; Zhu 2024), but a ~13 bps weekly spread is small next to trading costs.
- **Caveats:**
  - FINRA short volume covers off-exchange trades only, and much of it is market-making, so it is a noisy proxy for informed shorting (exchange-level data or short interest would be cleaner);
  - the sample is 2018–2026 only;
  - many tests have been run across this study, so t ≈ 2.3 is suggestive.

## Threats to validity (in order of importance)
1. **Survivorship:** the universe is selected on today's size. It biases long-horizon drift and the announcement premium upward in older years, and (§12) makes bad-news moves look like they reverse. Mitigations: per-period estimates, short horizons, and the no-news placebo. A clean fix needs delisted-firm prices (CRSP).
2. **Open-price noise in daily data** biases day-0 continuation toward reversal. Handled with the no-news placebo and the 9:35 design.
3. **Event timing:** the 8-K can lag the press release, so timing-suspect events (11–17%) were dropped. Residual misclassification dilutes day-0 effects toward zero.
4. **No analyst consensus data:** the return-based news measure confounds news with noise. This is standard, but it means "drift" partly measures noise-trading reversal and continuation.
5. **Multiple testing:** about 60 regressions. Results with |t| < 3 are suggestive. The robust ones are the speed trend, day-0 transfer, good-news drift in 2005–19, the guidance flag on R0 (t = 5.8, every period), and the no-news placebo.

## Sources (beyond the earlier reviews)
- Hirshleifer, Lim & Teoh (2009), *Driven to Distraction* ([JF](https://econpapers.repec.org/RePEc:bla:jfinan:v:64:y:2009:i:5:p:2289-2325))
- DellaVigna & Pollet (2009), Friday announcements ([NBER w11683](https://nber.org/papers/w11683))
- Berkman, Koch, Tuttle & Zhang (2012), *Paying Attention* ([JFQA](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/paying-attention-overnight-returns-and-the-hidden-cost-of-buying-at-the-open/F9AAD159B512C651F09D5D52011D88E0))
- Frazzini & Lamont (2007), earnings announcement premium ([NYU](https://pages.stern.nyu.edu/~afrazzin/pdf/The%20earnings%20announcement%20premium%20and%20trading%20volume%20-%20Frazzini%20and%20Lamont.pdf)); the disappearing premium ([IIMB](https://www.iimb.ac.in/ARC2020/Papers/The_Disappearing_Earnings_Announcement_Premium.pdf))
- Asymmetric drift, short-sale constraints ([Bocconi](https://accounting.unibocconi.eu/sites/default/files/files/media/attachments/abstract20110707105444.pdf); [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0278425413000677)); order-flow imbalance and asymmetric drift ([LJMU](https://researchonline.ljmu.ac.uk/id/eprint/23092/1/Asymmetric%20post%20earnings%20announcement%20drift%20and%20order%20flow%20imbalance%20The%20impact%20on%20stock%20market%20returns.pdf))
- Thomas & Zhang (2008), *Overreaction to Intra-industry Information Transfers?* ([JAR](https://ideas.repec.org/a/bla/joares/v46y2008i4p909-940.html)); decay: Chung, Hrazdil & Trottier (2015) ([JBF](https://econpapers.repec.org/RePEc:eee:jbfina:v:60:y:2015:i:c:p:153-167))
- Hou (2007), industry information diffusion ([RFS](https://ideas.repec.org/a/oup/rfinst/v20y2007i4p1113-1138.html))
- Lee, Mucklow & Ready (1993), spreads and depths around earnings ([RFS](https://econpapers.repec.org/RePEc:oup:rfinst:v:6:y:1993:i:2:p:345-74)); Krinsky & Lee (1996) ([JF](https://ideas.repec.org/a/bla/jfinan/v51y1996i4p1523-35.html)); Yohn (1998) ([RQFA](https://ideas.repec.org/a/kap/rqfnac/v11y1998i2p165-82.html))
- Corwin & Schultz (2012), high-low spread estimator ([JF](https://econpapers.repec.org/RePEc:bla:jfinan:v:67:y:2012:i:2:p:719-760)); critique and the close-high-low alternative cited in MPRA working papers ([MPRA 81512](https://mpra.ub.uni-muenchen.de/81512/9/MPRA_paper_81512.pdf))
- Savor & Wilson (2013), macro announcement premium, JFQA; Savor & Wilson (2014), *Asset Pricing: A Tale of Two Days*, JFE (cited from memory)
- Lucca & Moench (2015), *The Pre-FOMC Announcement Drift* ([NY Fed SR512](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr512.pdf)); [Liberty Street Economics 2018 update](https://libertystreeteconomics.newyorkfed.org/2018/11/the-pre-fomc-announcement-drift-more-recent-evidence.html)
- Engelberg, Reed & Ringgenberg (2012), *How Are Shorts Informed?* ([JFE](https://ideas.repec.org/a/eee/jfinec/v105y2012i2p260-278.html)); Boehmer, Jones & Zhang, daily shorting flows ([NY Fed conference](https://www.newyorkfed.org/medialibrary/media/research/conference/2010/cb/Boehmer_Jones_Zhang1.pdf)); Zhu (2024) via [Alpha Architect](https://alphaarchitect.com/2024/06/short-positions/); Diether, Lee & Werner ([NBER conf.](https://users.nber.org/~confer/2005/mmf05/werner.pdf)); Christophe, Ferri & Angel (2004), cited via later papers ([Christophe & Hsieh summary](https://www.wallstreethorizon.com/news/christophe-hsieh))
- Lerman & Livnat (2010), *The New Form 8-K Disclosures* ([NYU](https://archive.nyu.edu/bitstream/2451/27579/2/SSRN-id1126816.pdf))
- Brandt, Kishore, Santa-Clara & Venkatachalam, *Earnings Announcements are Full of Surprises* ([NYU](https://archive.nyu.edu/bitstream/2451/27578/2/SSRN-id1122463.pdf); [Quantpedia summary](https://quantpedia.com/strategies/post-earnings-announcement-effect/))
- Siano (2025), LLM reading of earnings disclosures ([Management Science](https://ideas.repec.org/a/inm/ormnsc/v71y2025i11p9831-9855.html)); press-release structure ([arXiv 2509.24254](https://arxiv.org/abs/2509.24254)); guidance signals with LLMs ([arXiv 2612.17923](https://arxiv.org/html/2612.17923))
- Day-0 trading and declining drift ([Columbia](https://business.columbia.edu/sites/default/files-efs/imce-uploads/LYLE%20LRSY_April_18_2018.pdf))
