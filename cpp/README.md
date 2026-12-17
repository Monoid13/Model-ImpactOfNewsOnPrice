# pricefeed + edgar_monitor: C++20 market-data tools

A small, multi-threaded market-data engine that streams stock prices from a **live** source, a **replay** of saved intraday bars, or a **simulator**, through a lock-free queue to pluggable sinks (CSV, console, your own callback).

```
 Source thread                    SPSC ring buffer                 Consumer thread
 ┌───────────────┐  try_push   ┌───────────────────────┐  try_pop  ┌──────────────────────┐
 │ Yahoo poller  │ ──────────▶ │ power-of-2, lock-free │ ────────▶ │ sinks: CSV (to_chars,│
 │ Replay (CSV)  │             │ cache-line separated  │           │ 64 KiB blocks), stats│
 │ Simulator     │             │ head/tail             │           │ console, callbacks   │
 └───────────────┘             └───────────────────────┘           └──────────────────────┘
   receive_ts_ns stamped           overflow: drop (live) / block (replay, sim)
```

> **Data honesty:** the live source polls Yahoo Finance's public chart endpoint. It is free and unofficial and gives **near-real-time snapshots** (last trade, vendor timestamp, session volume), not an exchange tick-by-tick feed. A true tick or order-book feed needs a paid vendor (e.g. Databento, Polygon, or exchange direct feeds such as Nasdaq ITCH). The `Source` interface is where such an adapter would plug in.

## `edgar_monitor`: live 8-K reaction monitor

Connects the study (`docs/real_data_findings.md`) to live data:

```
 EDGAR thread                                   tracker thread (main)
 ┌──────────────────────────────┐  mutex queue  ┌─────────────────────────────────────────────┐
 │ poll SEC "current filings"   │ ────────────▶ │ poll 1-min bars (incl. extended hours) for  │
 │ Atom feed (8-K), dedupe by   │   (low rate)  │ every active ticker + SPY, in parallel      │
 │ accession, CIK→ticker, item  │               │ → abnormal move at +1/5/15/30/60 min        │
 │ codes, detection latency;    │               │ → overnight gap, open→10:00, 10:00→now      │
 │ earnings/Reg FD: fetch Ex.99 │               │ → × typical move for that item (study)      │
 │ → "guidance raised" flag     │               │ → study-rule alert; dashboard + CSV logs    │
 └──────────────────────────────┘               └─────────────────────────────────────────────┘
```

```bash
cpp/build/edgar_monitor --tickers-file data/raw/company_tickers.json --lookback-min 120 \
    --sec-ua "Your Name your.email@domain.com"
```

Example (live, 17 Dec 2026, after the close):

```
Accepted ET    Ticker Items          Type          Gd   Price AbnNow   +1m   +5m  +15m  +30m  +60m   Gap   o30 10:00>  xTyp  Signal
12-17 17:13:48 BB     2.02,9.01      earnings      UP   11.57    +51   -15   +39  +149     .     .     .     .     .   0.2  after-hours up on earnings: watch the open
12-17 16:50:08 ONTO   7.01           Reg FD discl   -  190.31   -203    -0  -205  -201  -201     .     .     .     .   3.2  [UNUSUAL]
12-17 16:37:11 BOX    8.01           other events   -   45.07   -285    -0    +2    +2  -284  -281     .     .     .   5.5  [UNUSUAL]
12-17 16:15:11 NKE    2.02,9.01      earnings      no   32.90   -340  +124  -261   -80  -258  -225     .     .     .   1.2
```

| Column | Meaning |
|---|---|
| Gd | guidance-raised flag from the press release (Exhibit 99): `UP`, `no`, `-` = not checked |
| AbnNow, +Nm | log return vs. the last bar closed before acceptance, minus SPY's (bps) |
| Gap / o30 / 10:00> | for filings outside 09:30–16:00 ET: prev close→open, open→10:00, 10:00→now (all minus SPY) |
| xTyp | \|gap\| (or \|move\|) ÷ the study's median gap for that item type; ≥ 2 is flagged `[UNUSUAL]` |
| Signal | the study's rule: earnings 8-K outside market hours + positive gap → long from 10:00 (backtest +70 bps to next close, t = 2.45, **one season, research only**) |

Logs (`--out-dir`, default `monitor_out/`):
- `filings.csv`: every 8-K seen, with **detection latency** (first seen − EDGAR acceptance). `backfilled=1` rows were already in the feed at startup and are excluded from latency stats.
- `reactions.csv`: reaction snapshot per tracked filing per poll.
- `ticks.csv`: 1-min bar closes streamed through the engine's CSV sink.

Design notes: exhibit-only amendments (item 9.01 alone) are logged but not tracked. SEC requests stay under 5/s (fair-access limit 10/s; set `--sec-ua` to your own contact as SEC asks). Yahoo requests are capped at 4/s, so a 17-symbol poll takes ~4 s. Bars are stamped at bar start and used only once closed (no look-ahead). Live abnormal returns use β = 1 vs SPY; the study's date-matched benchmark isn't available in real time.

## Build & test

Requires a C++20 compiler, CMake ≥ 3.16 and libcurl (`apt-get install libcurl4-openssl-dev`).

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
(cd cpp/build && ctest --output-on-failure)
```

## Run

```bash
# Live: poll 5 symbols every second (rate-limited, parallel HTTP via libcurl multi)
cpp/build/pricefeed --source yahoo --symbols AAPL,MSFT,NVDA,SPY,TSLA --interval-ms 1000 --out live.csv

# Replay the 1-minute bars saved by src/real/fetch_data.py at 600x speed
cpp/build/pricefeed --source replay --dir data/raw/bars_1m --symbols AAPL,MSFT,NVDA --speed 600

# Simulator (GBM + jump "news"), throughput benchmark
cpp/build/pricefeed --source sim --symbols A,B,C --tick-us 0 --max-ticks 2000000 --print-every 0 --out /dev/null
```

Output CSV: `seq,symbol,exchange_ts_ns,receive_ts_ns,price,volume`. It loads directly with `pandas.read_csv`, so the Python event-study code can consume live or replayed ticks.

| Option | Meaning |
|---|---|
| `--source yahoo\|replay\|sim` | price source |
| `--symbols A,B` | symbols (replay reads `<dir>/<SYM>.csv`) |
| `--out FILE` | CSV destination (default stdout) |
| `--duration-s N` | stop after N seconds (Ctrl-C also stops cleanly) |
| `--interval-ms`, `--rps` | live poll interval, max HTTP requests/s (token bucket) |
| `--speed X` | replay speed (market seconds per wall second; 0 = max) |
| `--tick-us`, `--max-ticks`, `--seed` | simulator settings |
| `--queue N` | ring capacity (power of two) |
| `--overflow drop\|block` | full-queue policy (default drop for live, block otherwise) |
| `--busy-spin 0\|1` | consumer never sleeps: lowest latency, uses a full core |

## Measured performance

On this development box (a shared 4-vCPU cloud VM, no core isolation or pinning):

| Scenario | Result |
|---|---|
| Simulator, unthrottled, CSV to /dev/null | **~1.7–1.9 M ticks/s**, 0 drops (block policy) |
| Replay of 22,866 1-min bars (3 symbols), max speed | ~450 k ticks/s, 0 drops |
| Queue hop latency at 50 k ticks/s, default backoff | mean ≈ 41 µs (dominated by consumer sleep wake-ups) |
| Same, `--busy-spin 1` | mean ≈ 7.7 µs |
| Live Yahoo, 5 symbols | 1 request/symbol/poll in parallel; prints only on price/time change |

The first version used `std::ostream` formatting in the CSV sink. That capped the consumer at ~400 k ticks/s and **dropped 80% of ticks** at full simulator speed. Replacing it with `std::to_chars` into a 64 KiB buffer (block writes, 200 ms time-based flush) raised throughput ~4×. Under saturation the reported "queue latency" equals queue depth ÷ throughput (Little's law), not the cost of a hop.

## Design notes (interview talking points)

- **SPSC queue** (`include/spsc_queue.hpp`): power-of-two capacity (mask instead of modulo); `head`/`tail` on separate cache lines to avoid false sharing; each side caches the other's index so it only touches the shared atomic when the queue looks full or empty; acquire/release ordering only. Trivially copyable `Tick` with a fixed 16-byte symbol, so there are no heap allocations in the hot path.
- **Overflow policy**: live feeds *drop* (never stall the network thread; a stale price is worth less than a fresh one), while replay and sim *block* (the data are finite and must not be lost). Drops are counted and reported.
- **Two timestamps per tick**: the vendor/exchange stamp and the local receive stamp (ns). Their difference is the feed latency. Sequence numbers make gaps detectable.
- **Live source**: libcurl *multi* fetches every symbol concurrently with keep-alive connections; a token bucket enforces a request budget; HTTP 429 triggers exponential back-off; repeated polls of an unchanged price are suppressed.
- **Replay source**: k-way merge (by sort) of per-symbol bar files; a bar's close is stamped at bar *end* (no look-ahead); overnight gaps are compressed so replays don't stall.
- **What production would add**: kernel-bypass networking (DPDK/Onload/ef_vi), binary exchange protocols (ITCH/OUCH, SBE), core pinning and `isolcpus`, huge pages, hardware timestamps (PTP), order-book reconstruction, and persistent journaling (e.g. a memory-mapped log) for replay.
