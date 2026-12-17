#pragma once
// Price sources. Each source runs on its own producer thread and pushes Ticks
// through an emit callback; the engine owns threading and the queue.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tick.hpp"

namespace feed {

using Emit = std::function<void(const Tick&)>;

class Source {
public:
    virtual ~Source() = default;
    virtual std::string name() const = 0;
    // Run until `stop` becomes true or the source is exhausted.
    virtual void run(const Emit& emit, const std::atomic<bool>& stop) = 0;
};

// ---- Live: polls Yahoo Finance's chart endpoint for every symbol in parallel
// (libcurl multi). Free and unofficial: near-real-time snapshots, not a tick
// feed; latency is HTTP round-trip + vendor delay. Rate-limited by a token bucket.
struct YahooConfig {
    std::vector<std::string> symbols;
    int poll_interval_ms = 1000;
    double max_requests_per_sec = 5.0;
    int http_timeout_ms = 5000;
    std::string user_agent = "Mozilla/5.0";
    std::string base_url = "https://query2.finance.yahoo.com/v8/finance/chart/";
};
std::unique_ptr<Source> make_yahoo_source(YahooConfig cfg);

// ---- Replay: streams 1-minute bars saved by src/real/fetch_data.py
// (CSV: ts,open,high,low,close,volume) in timestamp order across files.
// speed = 60 plays one market minute per wall-clock second; 0 = as fast as possible.
struct ReplayConfig {
    std::vector<std::string> files;  // one CSV per symbol; symbol = file stem
    double speed = 60.0;
};
std::unique_ptr<Source> make_replay_source(ReplayConfig cfg);

// ---- Simulated: geometric Brownian motion plus compound-Poisson "news" jumps.
// Deterministic for a given seed; useful for tests and latency benchmarks.
struct SimConfig {
    std::vector<std::string> symbols;
    double start_price = 100.0;
    double vol_annual = 0.25;
    double jump_prob_per_tick = 0.0005;
    double jump_size_sd = 0.02;
    int tick_interval_us = 1000;
    std::uint64_t max_ticks = 0;  // 0 = unlimited
    std::uint64_t seed = 42;
};
std::unique_ptr<Source> make_sim_source(SimConfig cfg);

// ---- Parsing helpers (exposed for unit tests).
struct ChartQuote {
    double price = 0.0;
    std::int64_t market_time_s = 0;
    double volume = 0.0;
};
// Extracts regularMarketPrice / regularMarketTime / regularMarketVolume from
// the "meta" object of a Yahoo v8 chart response.
std::optional<ChartQuote> parse_yahoo_chart(std::string_view json);

// Parses "2026-12-16 14:31:00+00:00" (pandas UTC output) to epoch ns.
std::optional<std::int64_t> parse_iso_utc_ns(std::string_view s);

}  // namespace feed
