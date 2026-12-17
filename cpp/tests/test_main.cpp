// Minimal self-contained tests (no framework dependency): run via `ctest`.

#include <cassert>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

#include "edgar.hpp"
#include "engine.hpp"
#include "reaction.hpp"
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


void test_edgar_atom() {
    const char* xml = R"(<?xml version="1.0"?><feed><entry>
<title>8-K - McEwen Inc. (0000314203) (Filer)</title>
<link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/314203/000110465926138569/0001104659-26-138569-index.htm"/>
<summary type="html">
 &lt;b&gt;Filed:&lt;/b&gt; 2026-12-17 &lt;b&gt;AccNo:&lt;/b&gt; 0001104659-26-138569 &lt;b&gt;Size:&lt;/b&gt; 545 KB
&lt;br&gt;Item 2.02: Results of Operations and Financial Condition
&lt;br&gt;Item 9.01: Financial Statements and Exhibits
</summary>
<updated>2026-12-17T17:27:41-05:00</updated>
<category scheme="https://www.sec.gov/" label="form type" term="8-K"/>
<id>urn:tag:sec.gov,2008:accession-number=0001104659-26-138569</id>
</entry><entry><title>4 - Someone (0000000001) (Reporting)</title><id>urn:tag:sec.gov,2008:accession-number=x</id></entry></feed>)";
    auto f = parse_edgar_atom(xml);
    CHECK(f.size() == 1);
    CHECK(f[0].form == "8-K");
    CHECK(f[0].company == "McEwen Inc.");
    CHECK(f[0].cik == 314203);
    CHECK(f[0].accession == "0001104659-26-138569");
    CHECK(f[0].items_joined() == "2.02,9.01");
    CHECK(f[0].earnings() && f[0].category() == "earnings (2.02)");
    // 17:27:41 EST = 22:27:41 UTC
    CHECK(f[0].accepted_ns == parse_iso_utc_ns("2026-12-17 22:27:41+00:00").value());
}

void test_company_tickers() {
    auto m = parse_company_tickers(R"({"0":{"cik_str":320193,"ticker":"AAPL","title":"Apple Inc."},)"
                                   R"("1":{"cik_str":1652044,"ticker":"GOOGL","title":"Alphabet Inc."},)"
                                   R"("2":{"cik_str":1652044,"ticker":"GOOG","title":"Alphabet Inc."}})");
    CHECK(m.size() == 2);
    CHECK(m.at(320193).ticker == "AAPL" && m.at(320193).rank == 0);
    CHECK(m.at(1652044).ticker == "GOOGL");
}

void test_press_release_text() {
    CHECK(pick_exhibit_99({"0001-index.htm", "aapl-20261102.htm", "aapl-20261102xex991.htm", "R1.htm"}).value() ==
          "aapl-20261102xex991.htm");
    CHECK(!pick_exhibit_99({"form8k.htm"}));
    auto t = html_to_text("<html><style>p{x}</style><p>Revenue&nbsp;rose.</p><b>Raises</b> full-year outlook.</html>");
    CHECK(t.find("Revenue rose.") != std::string::npos && t.find("p{x}") == std::string::npos);
    CHECK(detect_guidance_raise(t) == 1);
    CHECK(detect_guidance_raise("The guidance figures presented below are forward-looking.") == 0);
    CHECK(detect_guidance_raise("We are increasing our full year 2026 revenue guidance to $1.6 billion") == 1);
}

void test_yahoo_series() {
    auto s = parse_yahoo_series(R"({"chart":{"result":[{"meta":{"gmtoffset":-18000},"timestamp":[100,160,220],)"
                                R"("indicators":{"quote":[{"open":[1.0,null,3.0],"close":[1.5,null,3.5],"volume":[1,2,3]}]}}]}})");
    CHECK(s && s->bars.size() == 2 && s->gmtoffset_s == -18000);
    CHECK(s->bars[1].ts == 220 && s->bars[1].open == 3.0 && s->bars[1].close == 3.5);
    CHECK(close_known_at(*s, 219).value() == 1.5);  // bar at 160 is null, bar at 220 not closed until 280
    CHECK(close_known_at(*s, 280).value() == 3.5);
}

std::int64_t utc(const char* s) { return parse_iso_utc_ns(s).value() / 1'000'000'000LL; }

void test_regular_hours() {
    const int est = -5 * 3600;
    CHECK(is_regular_bar(utc("2026-12-17 14:30:00+00:00"), est));   // Thu 09:30 ET
    CHECK(!is_regular_bar(utc("2026-12-17 14:29:00+00:00"), est));  // 09:29 ET
    CHECK(!is_regular_bar(utc("2026-12-17 21:00:00+00:00"), est));  // 16:00 ET
    CHECK(!is_regular_bar(utc("2026-12-19 15:00:00+00:00"), est));  // Saturday
}

void test_reaction_after_close_earnings() {
    // Thu 2026-12-17: regular session at 100, earnings 8-K accepted 16:30 ET (21:30 UTC),
    // after-hours trades at 105, Fri opens at 106, 107 by 10:00, 108 by 11:00. SPY flat.
    Series st, spy;
    auto add = [](Series& s, std::int64_t from, std::int64_t to, double o, double c) {
        for (std::int64_t t = from; t < to; t += 60) s.bars.push_back({t, o, c});
    };
    add(st, utc("2026-12-17 14:30:00+00:00"), utc("2026-12-17 21:00:00+00:00"), 100, 100);
    add(st, utc("2026-12-17 21:31:00+00:00"), utc("2026-12-18 01:00:00+00:00"), 105, 105);
    st.bars.push_back({utc("2026-12-18 14:30:00+00:00"), 106, 106});
    add(st, utc("2026-12-18 14:31:00+00:00"), utc("2026-12-18 15:00:00+00:00"), 107, 107);
    add(st, utc("2026-12-18 15:00:00+00:00"), utc("2026-12-18 16:00:00+00:00"), 108, 108);
    add(spy, utc("2026-12-17 14:30:00+00:00"), utc("2026-12-17 21:00:00+00:00"), 500, 500);
    add(spy, utc("2026-12-17 21:00:00+00:00"), utc("2026-12-18 01:00:00+00:00"), 500, 500);
    add(spy, utc("2026-12-18 14:30:00+00:00"), utc("2026-12-18 16:00:00+00:00"), 500, 500);

    Filing f;
    f.items = {"2.02", "9.01"};
    f.accepted_ns = utc("2026-12-17 21:30:00+00:00") * 1'000'000'000LL;
    auto near = [](double a, double b) { return std::fabs(a - b) < 0.5; };

    // Evening: after-hours move only
    auto r1 = compute_reaction(f, st, spy, utc("2026-12-17 22:00:00+00:00"));
    CHECK(r1.ready && r1.outside_rth && r1.p0 == 100);
    CHECK(near(r1.abn_bps, 1e4 * std::log(1.05)));
    CHECK(r1.chk_abn_bps[0].has_value());  // +1m: baseline 100 (no after-hours bar closed yet) -> 0 bps
    CHECK(near(*r1.chk_abn_bps[0], 0.0));
    CHECK(r1.chk_abn_bps[3] && near(*r1.chk_abn_bps[3], 1e4 * std::log(1.05)));  // +30m
    CHECK(!r1.gap_abn_bps && r1.signal.find("after-hours up") != std::string::npos);

    // Next day 09:45: gap known, rule armed
    auto r2 = compute_reaction(f, st, spy, utc("2026-12-18 14:45:00+00:00"));
    CHECK(r2.gap_abn_bps && near(*r2.gap_abn_bps, 1e4 * std::log(1.06)));
    CHECK(!r2.o30_abn_bps && r2.signal.find("arms at 10:00") != std::string::npos);
    CHECK(std::fabs(r2.x_typical - 1e4 * std::log(1.06) / 280.4) < 0.01);  // vs typical earnings gap

    // 11:00 ET: 10:00 follow-through measured, rule active
    auto r3 = compute_reaction(f, st, spy, utc("2026-12-18 16:00:00+00:00"));
    CHECK(r3.o30_abn_bps && near(*r3.o30_abn_bps, 1e4 * std::log(107.0 / 106.0)));
    CHECK(r3.since10_abn_bps && near(*r3.since10_abn_bps, 1e4 * std::log(108.0 / 107.0)));
    CHECK(r3.signal.find("STUDY RULE ACTIVE") != std::string::npos);

    // Same path but a gap down: no study signal
    Filing g = f;
    Series down = st;
    for (auto& b : down.bars)
        if (b.ts >= utc("2026-12-17 21:30:00+00:00")) b.open = b.close = 200.0 - b.close;  // 95, 94, 93, 92
    auto r4 = compute_reaction(g, down, spy, utc("2026-12-18 16:00:00+00:00"));
    CHECK(r4.gap_abn_bps && *r4.gap_abn_bps < 0 && r4.signal.empty());
}

int main() {
    test_queue_basic();
    test_queue_threads();
    test_parse_yahoo();
    test_parse_time();
    test_token_bucket();
    test_engine_sim();
    test_edgar_atom();
    test_company_tickers();
    test_press_release_text();
    test_yahoo_series();
    test_regular_hours();
    test_reaction_after_close_earnings();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "all tests passed\n";
    return 0;
}
