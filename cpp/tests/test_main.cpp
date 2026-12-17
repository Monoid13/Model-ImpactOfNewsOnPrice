// Minimal self-contained tests (no framework dependency): run via `ctest`.

#include <cassert>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

#include "engine.hpp"
#include "rate_limiter.hpp"
#include "sources.hpp"
#include "spsc_queue.hpp"

using namespace feed;

static int failures = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

void test_queue_basic() {
    SpscQueue<int> q(4);
    CHECK(q.try_push(1) && q.try_push(2) && q.try_push(3) && q.try_push(4));
    CHECK(!q.try_push(5));  // full
    CHECK(q.try_pop().value() == 1);
    CHECK(q.try_push(5));
    for (int want : {2, 3, 4, 5}) CHECK(q.try_pop().value() == want);
    CHECK(!q.try_pop().has_value());
}

void test_queue_threads() {
    // 2M items through a small queue: order preserved, nothing lost or duplicated.
    SpscQueue<std::uint64_t> q(1024);
    const std::uint64_t N = 2'000'000;
    std::thread prod([&] {
        for (std::uint64_t i = 0; i < N;)
            if (q.try_push(i)) ++i;
    });
    std::uint64_t expect = 0;
    bool ordered = true;
    while (expect < N)
        if (auto v = q.try_pop()) ordered &= (*v == expect++);
    prod.join();
    CHECK(ordered);
}

void test_parse_yahoo() {
    const char* js = R"({"chart":{"result":[{"meta":{"currency":"USD","symbol":"AAPL",)"
                     R"("regularMarketPrice":271.49,"regularMarketTime":1797541201,)"
                     R"("regularMarketVolume":45123456,"chartPreviousClose":270.1}}]}})";
    auto q = parse_yahoo_chart(js);
    CHECK(q.has_value());
    CHECK(std::fabs(q->price - 271.49) < 1e-9);
    CHECK(q->market_time_s == 1797541201);
    CHECK(q->volume == 45123456);
    CHECK(!parse_yahoo_chart(R"({"chart":{"result":null,"error":{"code":"Not Found"}}})"));
    CHECK(!parse_yahoo_chart(R"({"meta":{"regularMarketPrice":null,"regularMarketTime":1}})"));
}

void test_parse_time() {
    CHECK(parse_iso_utc_ns("1970-01-01 00:00:00+00:00").value() == 0);
    // 2026-11-02T21:30:23Z (Apple's Q4 8-K acceptance) = 1793655023
    CHECK(parse_iso_utc_ns("2026-11-02 21:30:23+00:00").value() == 1793655023LL * 1'000'000'000LL);
    CHECK(parse_iso_utc_ns("2026-11-02 16:30:23-05:00").value() == 1793655023LL * 1'000'000'000LL);
    CHECK(!parse_iso_utc_ns("not a time"));
}

void test_token_bucket() {
    TokenBucket tb(1000.0, 5.0);
    int got = 0;
    for (int i = 0; i < 10; ++i) got += tb.try_acquire();
    CHECK(got == 5);  // burst cap
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(tb.try_acquire());  // refilled
}

void test_engine_sim() {
    SimConfig c;
    c.symbols = {"A", "B"};
    c.tick_interval_us = 0;
    c.max_ticks = 100'000;
    Engine eng(make_sim_source(c), 1 << 12);
    std::uint64_t n = 0, last_seq = 0;
    bool monotone = true;
    eng.add_sink([&](const Tick& t) {
        ++n;
        monotone &= t.seq > last_seq;
        last_seq = t.seq;
        monotone &= t.price > 0;
    });
    eng.start();
    eng.wait();
    auto s = eng.stats();
    CHECK(s.produced == 100'000);
    CHECK(s.consumed + s.dropped == s.produced);
    CHECK(n == s.consumed);
    CHECK(monotone);
}

int main() {
    test_queue_basic();
    test_queue_threads();
    test_parse_yahoo();
    test_parse_time();
    test_token_bucket();
    test_engine_sim();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "all tests passed\n";
    return 0;
}
