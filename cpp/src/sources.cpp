#include "sources.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>

#include "rate_limiter.hpp"

namespace feed {
namespace {

void sleep_until_or_stop(std::chrono::steady_clock::time_point t, const std::atomic<bool>& stop) {
    while (!stop.load(std::memory_order_relaxed)) {
        auto now = std::chrono::steady_clock::now();
        if (now >= t) return;
        std::this_thread::sleep_for(std::min<std::chrono::steady_clock::duration>(t - now, std::chrono::milliseconds(50)));
    }
}

// ======================================================================== Yahoo
size_t write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    static_cast<std::string*>(userdata)->append(ptr, size * nmemb);
    return size * nmemb;
}

class YahooSource final : public Source {
public:
    explicit YahooSource(YahooConfig cfg) : cfg_(std::move(cfg)), limiter_(cfg_.max_requests_per_sec, 1.0 + cfg_.max_requests_per_sec) {}

    std::string name() const override { return "yahoo-poll"; }

    void run(const Emit& emit, const std::atomic<bool>& stop) override {
        curl_global_init(CURL_GLOBAL_DEFAULT);
        CURLM* multi = curl_multi_init();
        struct Req {
            std::string symbol, url, body;
            CURL* easy = nullptr;
            double last_price = -1;
            std::int64_t last_time = -1;
        };
        std::vector<Req> reqs(cfg_.symbols.size());
        for (std::size_t i = 0; i < reqs.size(); ++i) {
            auto& r = reqs[i];
            r.symbol = cfg_.symbols[i];
            r.url = cfg_.base_url + r.symbol + "?interval=1m&range=1d";
            r.easy = curl_easy_init();
            curl_easy_setopt(r.easy, CURLOPT_URL, r.url.c_str());
            curl_easy_setopt(r.easy, CURLOPT_WRITEFUNCTION, write_cb);
            curl_easy_setopt(r.easy, CURLOPT_WRITEDATA, &r.body);
            curl_easy_setopt(r.easy, CURLOPT_USERAGENT, cfg_.user_agent.c_str());
            curl_easy_setopt(r.easy, CURLOPT_TIMEOUT_MS, static_cast<long>(cfg_.http_timeout_ms));
            curl_easy_setopt(r.easy, CURLOPT_TCP_KEEPALIVE, 1L);  // reuse connections: lower latency
            curl_easy_setopt(r.easy, CURLOPT_ACCEPT_ENCODING, "");
            curl_easy_setopt(r.easy, CURLOPT_PRIVATE, &r);
        }

        int backoff_ms = 0;
        auto next_poll = std::chrono::steady_clock::now();
        while (!stop.load(std::memory_order_relaxed)) {
            sleep_until_or_stop(next_poll, stop);
            if (stop.load()) break;
            next_poll = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.poll_interval_ms + backoff_ms);

            for (auto& r : reqs) {
                limiter_.acquire(stop);
                r.body.clear();
                curl_multi_add_handle(multi, r.easy);
            }
            int running = 0;
            do {
                curl_multi_perform(multi, &running);
                if (running) curl_multi_poll(multi, nullptr, 0, 100, nullptr);
            } while (running && !stop.load());

            bool throttled = false;
            int msgs = 0;
            while (CURLMsg* msg = curl_multi_info_read(multi, &msgs)) {
                if (msg->msg != CURLMSG_DONE) continue;
                Req* r = nullptr;
                curl_easy_getinfo(msg->easy_handle, CURLINFO_PRIVATE, &r);
                long code = 0;
                curl_easy_getinfo(msg->easy_handle, CURLINFO_RESPONSE_CODE, &code);
                const std::int64_t recv = now_ns();
                if (msg->data.result != CURLE_OK) {
                    std::cerr << "[yahoo] " << r->symbol << ": " << curl_easy_strerror(msg->data.result) << "\n";
                } else if (code == 429) {
                    throttled = true;
                } else if (code != 200) {
                    std::cerr << "[yahoo] " << r->symbol << ": HTTP " << code << "\n";
                } else if (auto q = parse_yahoo_chart(r->body)) {
                    // Emit only on change: a poll that returns the same print is not a tick.
                    if (q->price != r->last_price || q->market_time_s != r->last_time) {
                        r->last_price = q->price;
                        r->last_time = q->market_time_s;
                        Tick t;
                        t.symbol = Symbol(r->symbol);
                        t.exchange_ts_ns = q->market_time_s * 1'000'000'000LL;
                        t.receive_ts_ns = recv;
                        t.price = q->price;
                        t.volume = q->volume;
                        emit(t);
                    }
                }
                curl_multi_remove_handle(multi, msg->easy_handle);
            }
            if (throttled) {
                backoff_ms = std::min(backoff_ms ? backoff_ms * 2 : 1000, 60'000);
                std::cerr << "[yahoo] HTTP 429 (rate limited); backing off " << backoff_ms << " ms\n";
            } else {
                backoff_ms = 0;
            }
        }
        for (auto& r : reqs) {
            curl_multi_remove_handle(multi, r.easy);
            curl_easy_cleanup(r.easy);
        }
        curl_multi_cleanup(multi);
        curl_global_cleanup();
    }

private:
    YahooConfig cfg_;
    TokenBucket limiter_;
};

// ======================================================================= Replay
class ReplaySource final : public Source {
public:
    explicit ReplaySource(ReplayConfig cfg) : cfg_(std::move(cfg)) {}
    std::string name() const override { return "replay"; }

    void run(const Emit& emit, const std::atomic<bool>& stop) override {
        std::vector<Tick> all;
        for (const auto& f : cfg_.files) load(f, all);
        std::stable_sort(all.begin(), all.end(),
                         [](const Tick& a, const Tick& b) { return a.exchange_ts_ns < b.exchange_ts_ns; });
        if (all.empty()) {
            std::cerr << "[replay] no rows loaded\n";
            return;
        }
        std::cerr << "[replay] " << all.size() << " bars from " << cfg_.files.size() << " file(s)\n";
        const auto wall0 = std::chrono::steady_clock::now();
        const std::int64_t mkt0 = all.front().exchange_ts_ns;
        std::int64_t prev_ts = mkt0;
        for (auto& t : all) {
            if (stop.load(std::memory_order_relaxed)) return;
            if (cfg_.speed > 0) {
                // Compress overnight/weekend gaps to one replayed minute so replays don't stall.
                std::int64_t gap = t.exchange_ts_ns - prev_ts;
                if (gap > 3'600'000'000'000LL) skipped_ns_ += gap - 60'000'000'000LL;
                prev_ts = t.exchange_ts_ns;
                auto offset = std::chrono::nanoseconds(
                    static_cast<std::int64_t>((t.exchange_ts_ns - mkt0 - skipped_ns_) / cfg_.speed));
                sleep_until_or_stop(wall0 + offset, stop);
            }
            t.receive_ts_ns = now_ns();
            emit(t);
        }
    }

private:
    static void load(const std::string& path, std::vector<Tick>& out) {
        std::ifstream in(path);
        if (!in) {
            std::cerr << "[replay] cannot open " << path << "\n";
            return;
        }
        const std::string sym = std::filesystem::path(path).stem().string();
        std::string line;
        std::getline(in, line);  // header: ts,open,high,low,close,volume
        while (std::getline(in, line)) {
            std::stringstream ss(line);
            std::string ts, o, h, l, c, v;
            if (!std::getline(ss, ts, ',') || !std::getline(ss, o, ',') || !std::getline(ss, h, ',') ||
                !std::getline(ss, l, ',') || !std::getline(ss, c, ',') || !std::getline(ss, v, ','))
                continue;
            auto t = parse_iso_utc_ns(ts);
            if (!t || c.empty()) continue;
            Tick k;
            k.symbol = Symbol(sym);
            k.exchange_ts_ns = *t + 60'000'000'000LL;  // a 1-min bar's close is known at bar end
            k.price = std::stod(c);
            k.volume = v.empty() ? 0.0 : std::stod(v);
            out.push_back(k);
        }
    }
    ReplayConfig cfg_;
    std::int64_t skipped_ns_ = 0;
};

// ==================================================================== Simulated
class SimSource final : public Source {
public:
    explicit SimSource(SimConfig cfg) : cfg_(std::move(cfg)) {}
    std::string name() const override { return "sim"; }

    void run(const Emit& emit, const std::atomic<bool>& stop) override {
        std::mt19937_64 rng(cfg_.seed);
        std::normal_distribution<double> z(0.0, 1.0);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        const double dt_years = cfg_.tick_interval_us * 1e-6 / (252.0 * 6.5 * 3600.0);
        const double sd = cfg_.vol_annual * std::sqrt(dt_years);
        std::vector<double> px(cfg_.symbols.size(), cfg_.start_price);
        std::vector<Symbol> syms;
        for (auto& s : cfg_.symbols) syms.emplace_back(s);

        auto next = std::chrono::steady_clock::now();
        for (std::uint64_t n = 0; !stop.load(std::memory_order_relaxed); ++n) {
            if (cfg_.max_ticks && n >= cfg_.max_ticks) return;
            const std::size_t i = n % px.size();
            double r = -0.5 * sd * sd + sd * z(rng);
            if (u(rng) < cfg_.jump_prob_per_tick) r += cfg_.jump_size_sd * z(rng);  // "news" jump
            px[i] *= std::exp(r);
            Tick t;
            t.symbol = syms[i];
            t.exchange_ts_ns = now_ns();
            t.receive_ts_ns = t.exchange_ts_ns;
            t.price = px[i];
            t.volume = 100;
            emit(t);
            if (cfg_.tick_interval_us > 0) {
                next += std::chrono::microseconds(cfg_.tick_interval_us);
                std::this_thread::sleep_until(next);
            }
        }
    }

private:
    SimConfig cfg_;
};

}  // namespace

std::unique_ptr<Source> make_yahoo_source(YahooConfig cfg) { return std::make_unique<YahooSource>(std::move(cfg)); }
std::unique_ptr<Source> make_replay_source(ReplayConfig cfg) { return std::make_unique<ReplaySource>(std::move(cfg)); }
std::unique_ptr<Source> make_sim_source(SimConfig cfg) { return std::make_unique<SimSource>(std::move(cfg)); }

}  // namespace feed
