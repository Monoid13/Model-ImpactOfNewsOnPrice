# Research Review: News and Intraday / High-Frequency Price Formation

This review follows up `brainstorm.md` with a targeted literature search (December 2026). Each section covers what is known, where the open questions are, and what it means for this project.

> **Caveat on sourcing:** most claims below come from abstracts, NBER/arXiv pages and conference summaries, not full-text reads. Numbers flagged with † appeared inconsistently across versions of a paper. Check the primary source before citing.

---

## 1. Speed: how fast does news get into prices?

| Evidence | Source |
|---|---|
| Index ETFs and futures react to macro-announcement surprises **within ~0.1 s**, and low-latency traders account for a large share of volume around releases; their profits depend critically on speed but are modest relative to media accounts | Chordia, Green & Kottimukkalur, *Rent Seeking by Low-Latency Traders* ([AEA 2017](https://aeaweb.org/conference/2017/preliminary/paper/kk5hkAzt)); [UNSW slides](https://www.unsw.edu.au/content/dam/pdfs/business/banking-finance/events/news-events/2021-10-busines-banking-finance-news-events-Low-Latency-Trading-on-Macroeconomic-Announcements.pdf) |
| HFT lowers order-book depth after announcements but improves price efficiency | [ABFER 2016](https://www.abfer.org/media/abfer-events-2016/annual-conference/investment-finance/38-do-high-frequency-traders-need-to-be-regulated-evidence-from-algorithmic-trading-on-macroeconomic-news.pdf) |
| FX liquidity dries up at the announcement instant and recovers over several minutes | Yamada & Ito, [NBER w27036](https://www.nber.org/papers/w27036.pdf) |
| Displayed liquidity vanishes within 250 ms–5 s as market makers cancel; a "Liquidity Withdrawal Index" built from Nasdaq ITCH is forecastable with ML | Wang (2025), [arXiv 2509.22985](https://arxiv.org/html/2509.22985v1) (working paper) |

**Implication:** for scheduled macro news the sign of the first move is decided in under a second, and only co-located traders can capture it. A research project without that infrastructure should target (a) the **shape after the first second**, (b) **unscheduled** news, where processing (not latency) is the bottleneck, or (c) **liquidity/volatility** forecasting around news, which is useful for execution even when you don't trade the direction.

---

## 2. Leakage and pre-announcement drift

| Evidence | Source |
|---|---|
| 11 of 21 US macro announcements show pre-announcement drift starting ~30 min before release; drift is ≈40–50%† of the total price adjustment | Kurov, Sancetta, Strasser & Wolfe, *JFQA* ([Cambridge](https://resolve.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/price-drift-before-us-macroeconomic-news-private-information-about-public-announcements/E1AE41FB94D4F2CA5134410D5C82A0E2); [2015 draft](https://pages.stern.nyu.edu/~jh4/SternMicroMtg/Old/SternMicroMtg2015/Papers/Preannouncement_042015Strasser.pdf)) |
| Informed trading in futures/ETFs during **media lockups** | [Lockup of Information](https://images.derstandard.at/2014/05/15/LockupOfInformation.pdf) |
| Pre-FOMC drift: large S&P returns in the 24 h before FOMC, unexplained; it weakened on non-press-conference days after it became widely known | Lucca & Moench ([NY Fed SR512](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr512.pdf)); [Liberty Street 2018](https://libertystreeteconomics.newyorkfed.org/2018/11/the-pre-fomc-announcement-drift-more-recent-evidence.html) |
| Non-leak explanation: an uncertainty-resolution risk premium. A leak would predict that the pre-move forecasts the announcement-move sign, and the data do not show this | Laarits ([NBER conf. paper](https://conference.nber.org/conf_papers/f118768/f118768.pdf)) |
| Unscheduled firm announcements show order-book shifts *before* release (Nasdaq Nordic), beyond-best-quote depth changes differently from the spread | Siikanen, Kanniainen & Valli (2017), [Finance Research Letters](https://econpapers.repec.org/RePEc:eee:finlet:v:21:y:2017:i:c:p:264-271) |
| Pre-announcement effects shrink when **corrected newswire timestamps** are used | [Renault thesis](https://halshs.archives-ouvertes.fr/tel-01988570v1/file/RENAULT.pdf) |

**Implication:** Laarits' test is a ready-made diagnostic, and it carries over to firm news: **does the pre-event move predict the sign of the post-event move?** Yes points to leakage, no to a risk premium. Timestamp quality is a first-order issue: bad timestamps manufacture "leakage".

---

## 3. LLMs and text: what works, and how fast is it being arbitraged?

| Evidence | Source |
|---|---|
| GPT-4 identifies the direction of the *initial* reaction with ~90% portfolio-day hit rates (93.3% overnight / 88.8% intraday). It also predicts the subsequent **drift**, especially for small caps and negative news. **Strategy returns decline as LLM adoption rises.** Published *JFE* 2026 | Lopez-Lira & Tang ([arXiv 2304.07619](https://arxiv.org/pdf/2304.07619); [JFE](https://ideas.repec.org/a/eee/jfinec/v184y2026ics0304405x26001066.html)) |
| Strip out the part of a news embedding that firm characteristics predict; the residual "pure news" **more than doubles** return predictability and predicts up to 18 months ahead (OOS Sharpe ≈ 3.1 for long-short). Underreaction to negative-tone and numerical topics, overreaction to high-attention, ambiguous ones | Didisheim, Kelly, Pourmohammadi & Tian, *The Inefficient Pricing of News*, [NBER w35093](https://www.nber.org/papers/w35093) (2026); [VoxEU](https://cepr.org/index%2Ephp/voxeu/columns/inefficient-pricing-news) |
| ChatGPT sentiment predicts 30-min CARs after S&P 500 dividend announcements, strongest in the first 2 hours | [J. Behavioral Finance 2025](https://doi.org/10.1080/15427560.2025.2538879) |
| Positive and negative news (firm and macro) both raise intraday volatility | [Economics Letters 2025](https://www.ml-quant.com/papers/repec/eee-ecolet-v-247-y-2025-i-c-s0165176524006086/) |

### Look-ahead bias (critical for any backtest)

| Evidence | Source |
|---|---|
| Point-in-time **ChronoBERT / ChronoGPT** (trained only on text available at each date): look-ahead bias in news-return tasks is *modest* | He, Lv, Manela & Wu ([arXiv 2502.21206](https://arxiv.org/pdf/2502.21206v2)) |
| **Entity anonymisation** ("Company X") removes look-ahead; the bigger problem was "distraction" (general knowledge about the firm) | Glasserman & Lin ([arXiv 2309.17322](https://arxiv.org/abs/2309.17322)) |
| Memorisation test: if forecast accuracy rises with the likelihood that the prompt was in the training data, the result is biased; memorisation **substantially inflates** apparent predictability | Gao, Jiang & Yan ([arXiv 2512.23847](https://arxiv.org/html/2512.23847v1)) |
| Review: the bias is modest for daily news returns but larger for big/prominent firms, salient periods, long horizons, bigger models | [arXiv 2612.05165](https://arxiv.org/pdf/2612.05165) |

**Implications:**
1. The *initial reaction* is already captured by machines, so the remaining edge is in **drift, small caps, negative news, numeric content and ambiguity**.
2. The Didisheim et al. "residualise the predictable part" trick is a general way to compute **surprise** (idea A in the brainstorm), and it can be done at intraday frequency: residualise each headline's embedding on the firm's recent news embeddings plus market state.
3. Default protocol: anonymise entities, use a point-in-time model (ChronoBERT) as the main model, and use frontier LLMs only for post-cutoff data or as a robustness check.

---

## 4. Novelty, staleness and diffusion channels

| Evidence | Source |
|---|---|
| Minute-level NYSE/NASDAQ, 2003–2014: prices and volume respond significantly only when news is both **novel** (no similar prior article) and **topical** (many agencies cover it) | Mizuno, Ohnishi & Watanabe ([arXiv 1507.06477](https://arxiv.org/abs/1507.06477)) |
| Twitter spreads **stale** news much faster than traditional media, causing fast price pressure and reversal visible only at high frequency | Da et al., [Retweet.pdf](https://www3.nd.edu/~zda/Retweet.pdf) |
| Tweets about analyst revisions speed intraday price discovery, more so with high engagement | [Rev. Accounting Studies 2025](https://link.springer.com/10.1007/s11142-025-09929-w) |
| Overnight tweets feed price discovery in cross-listed firms at the open | [Fan 2022, J. Financial Research](https://centaur.reading.ac.uk/108181/9/J%20of%20Financial%20Research%20-%202022%20-%20Fan%20-%20Social%20media%20and%20price%20discovery%20%20The%20case%20of%20cross%E2%80%90listed%20firms.pdf) |

**Implication:** novelty × topicality is a validated 2-D conditioning variable at minute frequency, and embeddings make it cheap to compute. The *stale-news reversal* is a concrete, testable intraday trade: fade price moves following low-novelty, high-virality news.

---

## 5. Who is paying attention: EDGAR log files

| Evidence | Source |
|---|---|
| Much 8-K price discovery happens *before* the filing; retail attention (Google) peaks the day after; institutions supply liquidity to that retail pressure | Ben-Rephael, Da, Easton & Israelsen, [*Who Pays Attention to SEC Form 8-K?*](https://www3.nd.edu/~zda/8k.pdf) |
| Humans read negative-sentiment 8-Ks more; machines are sentiment-indifferent | [Market Efficiency in the Age of ML](https://opus.lib.uts.edu.au/bitstream/10453/151685/2/Market_Efficiency_in_the_Age_of_Machine_Learning%2020210915.pdf) |
| Cloud-originated (automated) EDGAR access is associated with more informed trading | [St Andrews WP 26-026](https://crbf.wp.st-andrews.ac.uk/files/2026/06/WP-26_026.pdf) |
| More pre-announcement EDGAR attention → weaker post-earnings drift | [Li, Wang, Yan & Zhao 2019](https://digitalcommons.njit.edu/fac_pubs/8050) |

**Implication:** EDGAR logs (free, 2003–2017) give a **direct, timestamped measure of machine vs. human attention** per filing. That is a rare observable for the "who trades on it" term in our decomposition.

---

## 6. Cross-firm propagation

| Evidence | Source |
|---|---|
| Customer → supplier return predictability (monthly), from investor inattention to economic links | Cohen & Frazzini, [AQR summary](https://www.aqr.com/insights/research/journal-article/economic-links-and-predictable-returns) |
| Firms co-mentioned in news cross-predict each other's returns | Scherbina & Schlusche ([IDEAS](https://ideas.repec.org/p/aei/rpaper/873600.html)) |
| News-linked lead-lag: co-movement and then a **1-day reversal** in the follower | [HU Berlin IRTG DP 2021-023](https://www.wiwi.hu-berlin.de/de/forschung/irtg/results/discussion-papers/discussion-papers-2017-1/irtg1792dp2021-023.pdf) |
| Peer overnight vs. intraday returns predict focal returns differently | [JFQA supplement](https://static.cambridge.org/content/id/urn:cambridge.org:id:article:S0022109020000885/resource/name/S0022109020000885sup001.pdf) |
| LLM-built dynamic knowledge graphs for cross-entity signal propagation | [arXiv 2607.10932](https://arxiv.org/pdf/2607.10932) |

**Open gap:** almost all of this is daily or monthly. **Intraday propagation speed along supply-chain edges** (seconds? hours?) is largely unmeasured, which makes it a good contribution for this project.

---

## 7. Where do informed traders go? Options vs. stock

Mixed evidence. Some studies find options lead on news days and ahead of extreme events (leverage). Others find stock quotes lead and options are just noisier. UK evidence: informed agents use **options before negative news** and stock before positive news, and optioned stocks overreact to negative news. Sources: [Edinburgh thesis](https://core.ac.uk/download/458035113.pdf), [JFQA – informed trading in stock & option price discovery](https://cambridge.org/core/services/aop-cambridge-core/content/view/1D270F7222D4E930FFDCACB080A312AA/S0022109020000629a.pdf/informed-trading-in-the-stock-market-and-option-price-discovery.pdf), [Chakravarty, Gulen & Mayhew (NBER)](https://users.nber.org/~confer/2003/aps03/pan.pdf), [White Rose (Mazouz)](https://eprints.whiterose.ac.uk/id/eprint/82548/).

**Implication:** the asymmetry (options lead before *bad* news) is testable with OPRA + TAQ and fits the "negative news drifts more" finding in §3.

---

## 8. Modelling tools

**Hawkes (self-exciting) processes.** These are the natural model for news-triggered order-flow cascades:
- FX activity around macro news: an exogenous news kernel plus endogenous self-excitation; jumps are only partly explained by news ([arXiv 1405.6047](https://ar5iv.arxiv.org/html/1405.6047)).
- S&P 500 returns + Thomson Reuters sentiment in a multivariate Hawkes model: strong self-excitation at 15-min scales; positive sentiment shocks are associated with *negative* jumps ([Cardiff](https://orca.cardiff.ac.uk/107353/1/QF-SI-HP-016-Full.pdf)).
- Marked Hawkes factor models of aggressive orders ([arXiv 1811.08076](https://arxiv.org/pdf/1811.08076)); self-exciting co-jumps in SV ([arXiv 1911.12969](https://arxiv.org/pdf/1911.12969)).

**Use:** fit `λ(t) = μ + Σ_news g(t − τ_k; features_k) + Σ_trades φ(t − t_i)`. The fitted **branching ratio** splits the post-news activity into the part caused by news directly vs. the part from the market reacting to itself. It also gives a clean measure of the "reaction shape".

**LLM agent-based markets.**
- 30 LLM "traders" reading ECB press conferences: their disagreement correlates ~0.5 with realised market outcomes ([arXiv 2508.13635](https://arxiv.org/abs/2508.13635v1)). This directly supports the "model disagreement as a feature" idea.
- Open-source LLM-trader market with an order book ([arXiv 2504.10789](https://arxiv.org/pdf/2504.10789)); ASFM news-driven simulated exchange ([arXiv 2406.19966](https://arxiv.org/html/2406.19966v1)); TwinMarket and others surveyed in [arXiv 2507.01990](https://arxiv.org/pdf/2507.01990).

---

## 9. Data sources (verified to exist)

| Data | Notes |
|---|---|
| **FNSPID** | 15.7M news + 29.7M price records, 4,775 S&P 500 firms, 1999–2023; GitHub [Zdong104/FNSPID_Financial_News_Dataset](https://github.com/Zdong104/FNSPID_Financial_News_Dataset), HF `Zihan1004/FNSPID`. Prices are **daily**, so pair with intraday bars. Mirror lists **CC BY-NC 4.0** ([paper](https://arxiv.org/abs/2402.06698v1)) |
| **SEC EDGAR** | Filings with acceptance timestamps (seconds), plus **EDGAR log files** for attention |
| **LOBSTER** | Nasdaq order-book reconstructions; free sample days |
| **Nasdaq ITCH** samples | Message-level data (used in the liquidity-withdrawal paper) |
| **Fed / BLS calendars** | Scheduled release times for clean event studies |
| **GDELT** | Free global news with 15-min granularity |

---

## 10. New and sharpened research ideas from this review

Ranked by (novelty × feasibility for a small team without co-location):

1. **Intraday supply-chain propagation clock.** Measure the half-life of news transmission from firm A to linked firms B at second/minute resolution. Split by link type (customer, supplier, competitor, co-mention, same-ETF). The literature is daily or monthly, so this gap is real. *Data: EDGAR 8-K + TAQ/minute bars + 10-K customer disclosures.*
2. **Pure-news surprise at intraday frequency.** Adapt Didisheim et al.: residualise each headline embedding on the firm's prior 30 days of news embeddings + pre-event market state, then test whether the residual's norm/direction predicts the 1–30 min move better than raw sentiment. *Point-in-time embeddings required.*
3. **Leak-vs-premium diagnostic for firm news.** Apply Laarits' test to unscheduled 8-Ks: does the pre-filing (−30 min) move predict the post-filing sign? Repeat with Renault-style corrected timestamps to see how much "leakage" is a timestamp artefact.
4. **Stale-news reversal trade.** Condition on low novelty × high topicality/virality (Mizuno et al., Da et al.), then test fading the first 1–5 min move. A direct, cheap, falsifiable test.
5. **Machine-vs-human attention split.** Use EDGAR logs to classify each filing by early machine share of downloads. Hypothesis: machine-heavy filings → instant jump; human-heavy → slow drift. This links attention directly to reaction shape.
6. **Hawkes decomposition of reaction shape.** Fit the news-kernel Hawkes model above. Test whether the kernel's decay and branching ratio depend on novelty, disagreement and attention. This gives the structural version of the k-means shape taxonomy in `src/analysis.py`.
7. **LLM-panel disagreement for firm news.** Port the 30-synthetic-trader ECB design to earnings releases. Use dispersion of the panel's forecasts as the disagreement feature and test it against post-news volatility and the liquidity-withdrawal index.
8. **Options-before-bad-news asymmetry, intraday.** Test whether option order-flow imbalance leads the stock in the minutes before negative unscheduled news but not before positive news.
9. **Decay of news alpha over time (crowding).** Replicate Lopez-Lira & Tang's adoption result at intraday horizons. Plot the half-life of the price response by year (2005–2025). Does it shorten sharply after 2023?

## 11. Updated roadmap

| Step | Deliverable | Ideas tested |
|---|---|---|
| 1 | EDGAR 8-K × minute bars pipeline with timestamp audit | 3 |
| 2 | Novelty/topicality + point-in-time embeddings (ChronoBERT, anonymised) | 2, 4 |
| 3 | EDGAR-log attention features | 5 |
| 4 | Supply-chain graph and propagation event study | 1 |
| 5 | Hawkes fitting on LOBSTER samples around news | 6 |
| 6 | LLM panel disagreement; options asymmetry; crowding trend | 7, 8, 9 |
