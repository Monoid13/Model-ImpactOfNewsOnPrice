#include "reaction.hpp"

#include <cmath>
#include <cstdlib>
#include <cstdio>

namespace feed {
namespace {

constexpr std::int64_t kOpenSod = 9 * 3600 + 30 * 60;  // 09:30
constexpr std::int64_t kCloseSod = 16 * 3600;          // 16:00

std::int64_t floor_div(std::int64_t a, std::int64_t b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); }

std::optional<std::vector<std::optional<double>>> parse_array(std::string_view json, std::string_view key,
                                                              std::size_t from = 0) {
    std::string needle = "\"" + std::string(key) + "\":[";
    auto p = json.find(needle, from);
    if (p == std::string_view::npos) return std::nullopt;
    p += needle.size();
    auto end = json.find(']', p);
    if (end == std::string_view::npos) return std::nullopt;
    std::vector<std::optional<double>> out;
    std::string_view body = json.substr(p, end - p);
    std::size_t i = 0;
    while (i <= body.size()) {
        auto comma = body.find(',', i);
        std::string tok(body.substr(i, comma == std::string_view::npos ? std::string_view::npos : comma - i));
        if (tok.empty() || tok == "null") out.emplace_back(std::nullopt);
        else out.emplace_back(std::strtod(tok.c_str(), nullptr));
        if (comma == std::string_view::npos) break;
        i = comma + 1;
    }
    return out;
}

double lr_bps(double a, double b) { return 1e4 * std::log(a / b); }

}  // namespace

std::optional<Series> parse_yahoo_series(std::string_view json) {
    auto ts = parse_array(json, "timestamp");
    auto q = json.find("\"quote\":[{");
    if (!ts || q == std::string_view::npos) return std::nullopt;
    auto op = parse_array(json, "open", q);
    auto cl = parse_array(json, "close", q);
    if (!cl || cl->size() != ts->size()) return std::nullopt;
    Series s;
    auto g = json.find("\"gmtoffset\":");
    if (g != std::string_view::npos) s.gmtoffset_s = std::atoi(std::string(json.substr(g + 12, 8)).c_str());
    for (std::size_t i = 0; i < ts->size(); ++i) {
        if (!(*cl)[i] || !(*ts)[i] || *(*cl)[i] <= 0) continue;
        Bar b;
        b.ts = static_cast<std::int64_t>(*(*ts)[i]);
        b.close = *(*cl)[i];
        b.open = (op && i < op->size() && (*op)[i]) ? *(*op)[i] : b.close;
        s.bars.push_back(b);
    }
    return s;
}

bool is_regular_bar(std::int64_t ts, int gmtoffset_s) {
    const std::int64_t local = ts + gmtoffset_s;
    const std::int64_t day = floor_div(local, 86400);
    const std::int64_t sod = local - day * 86400;
    const std::int64_t dow = ((day + 4) % 7 + 7) % 7;  // 1970-01-01 was a Thursday; 0 = Sunday
    return dow >= 1 && dow <= 5 && sod >= kOpenSod && sod < kCloseSod;
}

std::optional<double> close_known_at(const Series& s, std::int64_t t_s) {
    for (auto it = s.bars.rbegin(); it != s.bars.rend(); ++it)
        if (it->ts + 60 <= t_s) return it->close;
    return std::nullopt;
}

Reaction compute_reaction(const Filing& f, const Series& stock, const Series& spy, std::int64_t now_s) {
    Reaction r;
    const std::int64_t A = f.accepted_ns / 1'000'000'000LL;
    auto p0 = close_known_at(stock, A), m0 = close_known_at(spy, A);
    auto pl = close_known_at(stock, now_s), ml = close_known_at(spy, now_s);
    if (!p0 || !m0 || !pl || !ml) return r;
    r.ready = true;
    r.p0 = *p0;
    r.last = *pl;
    for (auto it = stock.bars.rbegin(); it != stock.bars.rend(); ++it)
        if (it->ts + 60 <= now_s) {
            r.last_ts = it->ts + 60;
            break;
        }
    r.move_bps = lr_bps(*pl, *p0);
    r.abn_bps = r.move_bps - lr_bps(*ml, *m0);
    for (std::size_t k = 0; k < kCheckpointsMin.size(); ++k) {
        const std::int64_t t = A + kCheckpointsMin[k] * 60;
        if (now_s < t) break;
        auto a = close_known_at(stock, t), b = close_known_at(spy, t);
        if (a && b) r.chk_abn_bps[k] = lr_bps(*a, *p0) - lr_bps(*b, *m0);
    }

    const double typical = typical_move_bps(f.category());
    r.outside_rth = !is_regular_bar(A, stock.gmtoffset_s);
    if (!r.outside_rth) {
        r.x_typical = std::fabs(r.abn_bps) / typical;
        const std::int64_t local = A + stock.gmtoffset_s;
        const std::int64_t close_t = A + (kCloseSod - (local - floor_div(local, 86400) * 86400));
        r.session_closed_after_open = now_s >= close_t;
        return r;
    }

    // Outside regular hours: previous regular close -> next regular open.
    auto prev_close = [&](const Series& s) -> std::optional<double> {
        for (auto it = s.bars.rbegin(); it != s.bars.rend(); ++it)
            if (it->ts + 60 <= A && is_regular_bar(it->ts, s.gmtoffset_s)) return it->close;
        return std::nullopt;
    };
    auto next_open = [&](const Series& s) -> const Bar* {
        for (const auto& b : s.bars)
            if (b.ts >= A && b.ts <= now_s && is_regular_bar(b.ts, s.gmtoffset_s)) return &b;
        return nullptr;
    };
    auto pc = prev_close(stock), mc = prev_close(spy);
    const Bar* ob = next_open(stock);
    const Bar* mb = next_open(spy);
    if (pc && mc && ob && mb) {
        r.gap_abn_bps = lr_bps(ob->open, *pc) - lr_bps(mb->open, *mc);
        r.x_typical = std::fabs(*r.gap_abn_bps) / typical;
        const std::int64_t t10 = ob->ts + 30 * 60, t16 = ob->ts + 390 * 60;
        r.session_closed_after_open = now_s >= t16;
        if (now_s >= t10) {
            auto s10 = close_known_at(stock, t10), m10 = close_known_at(spy, t10);
            if (s10 && m10) {
                r.o30_abn_bps = lr_bps(*s10, ob->open) - lr_bps(*m10, mb->open);
                r.since10_abn_bps = lr_bps(*pl, *s10) - lr_bps(*ml, *m10);
            }
        }
        // Study rule (results/event_study_8k.txt, section 3b): earnings 8-K filed
        // outside market hours with a positive gap -> long from 10:00 ET.
        // Backtest: +70 bps to next close, t = 2.45, one season. Research signal only.
        if (f.earnings() && *r.gap_abn_bps > 0) {
            char buf[160];
            if (r.since10_abn_bps)
                std::snprintf(buf, sizeof buf, "STUDY RULE ACTIVE: long since 10:00 ET, %+.0f bps abn",
                              *r.since10_abn_bps);
            else
                std::snprintf(buf, sizeof buf, "earnings gap-up: study rule arms at 10:00 ET");
            r.signal = buf;
        }
    } else {
        r.x_typical = std::fabs(r.abn_bps) / typical;  // after-hours move so far
        if (f.earnings() && r.abn_bps > 0 && !ob) r.signal = "after-hours up on earnings: watch the open";
    }
    return r;
}

}  // namespace feed
