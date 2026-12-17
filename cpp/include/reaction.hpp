#pragma once
// Price-reaction measurement for a single filing, as pure functions of
// 1-minute bar series (testable offline, no network).
//
// Conventions match the historical study (src/real/event_study.py):
//   * bar timestamp = bar start; a bar's close is known at ts + 60 s
//     (no look-ahead: the baseline is the last bar fully closed before acceptance);
//   * abnormal return = stock log return - SPY log return (beta = 1 live;
//     the study's date-matched benchmark is not available in real time);
//   * filings outside regular hours are measured by the overnight gap
//     (previous regular close -> next regular open) and then from 10:00 ET.

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "edgar.hpp"

namespace feed {

struct Bar {
    std::int64_t ts = 0;  // bar start, UTC epoch seconds
    double open = 0, close = 0;
};

struct Series {
    std::vector<Bar> bars;        // sorted by ts, extended hours included
    int gmtoffset_s = -5 * 3600;  // exchange UTC offset (from Yahoo meta)
};

// Parses a Yahoo v8 chart response (interval=1m, includePrePost=true).
std::optional<Series> parse_yahoo_series(std::string_view json);

inline constexpr std::array<int, 5> kCheckpointsMin = {1, 5, 15, 30, 60};

struct Reaction {
    bool ready = false;              // baseline available
    double p0 = 0, last = 0;         // stock price before filing, latest
    std::int64_t last_ts = 0;
    double move_bps = 0, abn_bps = 0;                        // since filing
    std::array<std::optional<double>, 5> chk_abn_bps;         // at kCheckpointsMin
    bool outside_rth = false;
    std::optional<double> gap_abn_bps;      // prev regular close -> next open, minus SPY
    std::optional<double> o30_abn_bps;      // open -> 10:00, minus SPY
    std::optional<double> since10_abn_bps;  // 10:00 -> latest (or that day's close), minus SPY
    bool session_closed_after_open = false; // the post-filing session has closed (tracking can stop)
    double x_typical = 0;                   // |headline move| / typical move for the category
    std::string signal;                     // study-rule alert, if any
};

Reaction compute_reaction(const Filing& f, const Series& stock, const Series& spy, std::int64_t now_s);

// Helpers (exposed for tests)
bool is_regular_bar(std::int64_t ts, int gmtoffset_s);  // 09:30 <= ET < 16:00 on a weekday
std::optional<double> close_known_at(const Series& s, std::int64_t t_s);  // last close with ts+60 <= t

}  // namespace feed
