#pragma once
// Engine: one producer thread (the Source) -> SPSC ring buffer -> one consumer
// thread that fans each Tick out to sinks (CSV writer, stats, user callbacks).
//
//   Source thread ──try_push──▶ [ SpscQueue<Tick> ] ──try_pop──▶ consumer thread ──▶ sinks
//
// Overflow policy when the consumer falls behind and the queue is full:
//   kDrop  (default for live feeds): count the tick as dropped, never stall the
//          network thread. Stale ticks are worth less than fresh ones.
//   kBlock (default for replay/sim): spin until there is space, so no data is lost.

#include <atomic>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "sources.hpp"
#include "spsc_queue.hpp"
#include "tick.hpp"

namespace feed {

using Sink = std::function<void(const Tick&)>;

enum class Overflow { kDrop, kBlock };

struct EngineStats {
    std::uint64_t produced = 0, consumed = 0, dropped = 0;
    // queue latency: push -> pop (ns), measured on the consumer side
    double queue_lat_mean_ns = 0, queue_lat_max_ns = 0;
    // feed latency: exchange/vendor stamp -> receive (ms); dominated by vendor delay for HTTP sources
    double feed_lat_mean_ms = 0;
};

class Engine {
public:
    explicit Engine(std::unique_ptr<Source> src, std::size_t queue_capacity = 1 << 16,
                    Overflow policy = Overflow::kDrop);
    ~Engine();

    void add_sink(Sink s) { sinks_.push_back(std::move(s)); }
    // true: consumer never sleeps (lowest hop latency, burns one core).
    // false (default): spin ~1000 polls, then back off with short sleeps.
    void set_busy_spin(bool on) { busy_spin_ = on; }
    void start();
    void stop();   // request stop, then join
    void wait();   // join without requesting stop (e.g. replay runs to completion)
    bool running() const { return !done_.load(); }
    EngineStats stats() const;

private:
    struct Slot {
        Tick tick;
        std::int64_t push_ns;
    };
    void consume_loop();

    std::unique_ptr<Source> src_;
    SpscQueue<Slot> q_;
    std::vector<Sink> sinks_;
    Overflow policy_;
    bool busy_spin_ = false;
    std::atomic<bool> stop_{false}, producer_done_{false}, done_{false};
    std::thread producer_, consumer_;
    std::atomic<std::uint64_t> produced_{0}, dropped_{0}, consumed_{0};
    std::atomic<double> qlat_sum_{0}, qlat_max_{0}, flat_sum_ms_{0};
};

// ---- Sinks
// seq,symbol,exchange_ts_ns,receive_ts_ns,price,volume. Formats with std::to_chars
// into a 64 KiB buffer and writes in blocks (iostream formatting per tick was
// the consumer bottleneck). Flushes when the buffer fills, every 200 ms, and
// when the engine (which owns the sink) is destroyed.
Sink make_csv_sink(std::FILE* out);
// Prints a per-symbol line (last price, return since first tick) every `every_n` ticks.
Sink make_console_sink(std::ostream& out, std::uint64_t every_n);

}  // namespace feed
