# pricefeed: a C++17 stock price feed engine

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

## Build & test

Requires a C++17 compiler, CMake ≥ 3.16 and libcurl (`apt-get install libcurl4-openssl-dev`).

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
