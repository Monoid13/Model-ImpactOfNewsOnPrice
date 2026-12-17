#include "engine.hpp"

#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <map>

namespace feed {

namespace {
void atomic_add(std::atomic<double>& a, double v) {
    double cur = a.load(std::memory_order_relaxed);
    while (!a.compare_exchange_weak(cur, cur + v, std::memory_order_relaxed)) {
    }
}
void atomic_max(std::atomic<double>& a, double v) {
    double cur = a.load(std::memory_order_relaxed);
    while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}
}  // namespace

Engine::Engine(std::unique_ptr<Source> src, std::size_t queue_capacity, Overflow policy)
    : src_(std::move(src)), q_(queue_capacity), policy_(policy) {}

Engine::~Engine() { stop(); }

void Engine::start() {
    consumer_ = std::thread([this] { consume_loop(); });
    producer_ = std::thread([this] {
        std::uint64_t seq = 0;
        src_->run(
            [this, &seq](const Tick& t) {
                Slot s{t, now_ns()};
                s.tick.seq = ++seq;
                produced_.fetch_add(1, std::memory_order_relaxed);
                if (q_.try_push(s)) return;
                if (policy_ == Overflow::kDrop) {
                    dropped_.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                while (!q_.try_push(s) && !stop_.load(std::memory_order_relaxed)) std::this_thread::yield();
            },
            stop_);
        producer_done_.store(true, std::memory_order_release);
    });
}

void Engine::consume_loop() {
    unsigned idle = 0;
    for (;;) {
        if (auto s = q_.try_pop()) {
            idle = 0;
            const double qlat = static_cast<double>(now_ns() - s->push_ns);
            atomic_add(qlat_sum_, qlat);
            atomic_max(qlat_max_, qlat);
            atomic_add(flat_sum_ms_, (s->tick.receive_ts_ns - s->tick.exchange_ts_ns) / 1e6);
            for (auto& sink : sinks_) sink(s->tick);
            consumed_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (producer_done_.load(std::memory_order_acquire) && q_.size_approx() == 0) break;
        // Spin briefly (lowest latency), then back off to avoid burning a core on slow feeds.
        if (busy_spin_ || ++idle < 1000) continue;
        std::this_thread::sleep_for(std::chrono::microseconds(idle < 10000 ? 10 : 500));
    }
    done_.store(true);
}

void Engine::stop() {
    stop_.store(true);
    wait();
}

void Engine::wait() {
    if (producer_.joinable()) producer_.join();
    if (consumer_.joinable()) consumer_.join();
}

EngineStats Engine::stats() const {
    EngineStats s;
    s.produced = produced_.load();
    s.consumed = consumed_.load();
    s.dropped = dropped_.load();
    if (s.consumed) {
        s.queue_lat_mean_ns = qlat_sum_.load() / s.consumed;
        s.feed_lat_mean_ms = flat_sum_ms_.load() / s.consumed;
    }
    s.queue_lat_max_ns = qlat_max_.load();
    return s;
}

// ------------------------------------------------------------------- sinks
namespace {
class CsvWriter {
public:
    explicit CsvWriter(std::FILE* f) : f_(f) {
        static const char hdr[] = "seq,symbol,exchange_ts_ns,receive_ts_ns,price,volume\n";
        std::fwrite(hdr, 1, sizeof(hdr) - 1, f_);
    }
    ~CsvWriter() { flush(); }
    void write(const Tick& t) {
        if (n_ + 160 > buf_.size()) flush();
        const auto now = std::chrono::steady_clock::now();
        char* p = buf_.data() + n_;
        char* e = buf_.data() + buf_.size();
        p = std::to_chars(p, e, t.seq).ptr;
        *p++ = ',';
        auto sym = t.symbol.view();
        std::memcpy(p, sym.data(), sym.size());
        p += sym.size();
        *p++ = ',';
        p = std::to_chars(p, e, t.exchange_ts_ns).ptr;
        *p++ = ',';
        p = std::to_chars(p, e, t.receive_ts_ns).ptr;
        *p++ = ',';
        p = std::to_chars(p, e, t.price).ptr;  // shortest round-trip representation
        *p++ = ',';
        p = std::to_chars(p, e, t.volume).ptr;
        *p++ = '\n';
        n_ = static_cast<std::size_t>(p - buf_.data());
        // Slow (live) feeds: don't let rows sit in the buffer for long.
        if (now - last_flush_ > std::chrono::milliseconds(200)) flush();
    }
    void flush() {
        if (n_) std::fwrite(buf_.data(), 1, n_, f_);
        n_ = 0;
        std::fflush(f_);
        last_flush_ = std::chrono::steady_clock::now();
    }

private:
    std::FILE* f_;
    std::array<char, 1 << 16> buf_{};
    std::size_t n_ = 0;
    std::chrono::steady_clock::time_point last_flush_ = std::chrono::steady_clock::now();
};
}  // namespace

Sink make_csv_sink(std::FILE* out) {
    auto w = std::make_shared<CsvWriter>(out);
    return [w](const Tick& t) { w->write(t); };
}

Sink make_console_sink(std::ostream& out, std::uint64_t every_n) {
    struct State {
        std::map<std::string, std::pair<double, double>> px;  // symbol -> (first, last)
        std::uint64_t n = 0;
    };
    auto st = std::make_shared<State>();
    return [&out, st, every_n](const Tick& t) {
        auto& p = st->px[std::string(t.symbol.view())];
        if (p.first == 0) p.first = t.price;
        p.second = t.price;
        if (++st->n % every_n) return;
        out << "[" << st->n << " ticks]";
        for (auto& [sym, v] : st->px)
            out << "  " << sym << " " << std::fixed << std::setprecision(2) << v.second << " ("
                << std::showpos << std::setprecision(2) << 1e4 * (v.second / v.first - 1) << "bp" << std::noshowpos
                << ")";
        out << std::defaultfloat << "\n" << std::flush;
    };
}

}  // namespace feed
