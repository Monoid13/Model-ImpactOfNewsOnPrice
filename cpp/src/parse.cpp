#include <charconv>
#include <cstdlib>
#include <string>

#include "sources.hpp"

namespace feed {
namespace {

// Finds `"key":<number>` at or after `from` and parses the number.
std::optional<double> number_after(std::string_view json, std::string_view key, std::size_t from) {
    std::string needle = "\"" + std::string(key) + "\":";
    std::size_t p = json.find(needle, from);
    if (p == std::string_view::npos) return std::nullopt;
    p += needle.size();
    while (p < json.size() && (json[p] == ' ')) ++p;
    if (p >= json.size() || json.substr(p, 4) == "null") return std::nullopt;
    // strtod needs a NUL-terminated buffer; numbers are short.
    std::string buf(json.substr(p, 32));
    char* end = nullptr;
    double v = std::strtod(buf.c_str(), &end);
    if (end == buf.c_str()) return std::nullopt;
    return v;
}

// Days since 1970-01-01 for a proleptic Gregorian date (H. Hinnant's algorithm).
constexpr std::int64_t days_from_civil(std::int64_t y, unsigned m, unsigned d) {
    y -= m <= 2;
    const std::int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<std::int64_t>(doe) - 719468;
}

bool read_int(std::string_view s, std::size_t pos, std::size_t len, int& out) {
    if (pos + len > s.size()) return false;
    auto r = std::from_chars(s.data() + pos, s.data() + pos + len, out);
    return r.ec == std::errc() && r.ptr == s.data() + pos + len;
}

}  // namespace

std::optional<ChartQuote> parse_yahoo_chart(std::string_view json) {
    std::size_t meta = json.find("\"meta\"");
    if (meta == std::string_view::npos) return std::nullopt;
    auto price = number_after(json, "regularMarketPrice", meta);
    auto t = number_after(json, "regularMarketTime", meta);
    if (!price || !t || *price <= 0) return std::nullopt;
    ChartQuote q;
    q.price = *price;
    q.market_time_s = static_cast<std::int64_t>(*t);
    if (auto v = number_after(json, "regularMarketVolume", meta)) q.volume = *v;
    return q;
}

std::optional<std::int64_t> parse_iso_utc_ns(std::string_view s) {
    // "YYYY-MM-DD HH:MM:SS" optionally followed by "+HH:MM" / "-HH:MM" / "Z"
    int Y, M, D, h, m, sec;
    if (!read_int(s, 0, 4, Y) || !read_int(s, 5, 2, M) || !read_int(s, 8, 2, D) ||
        !read_int(s, 11, 2, h) || !read_int(s, 14, 2, m) || !read_int(s, 17, 2, sec))
        return std::nullopt;
    if (M < 1 || M > 12 || D < 1 || D > 31 || h > 23 || m > 59 || sec > 60) return std::nullopt;
    std::int64_t secs = days_from_civil(Y, static_cast<unsigned>(M), static_cast<unsigned>(D)) * 86400 +
                        h * 3600 + m * 60 + sec;
    if (s.size() >= 25 && (s[19] == '+' || s[19] == '-')) {
        int oh, om;
        if (!read_int(s, 20, 2, oh) || !read_int(s, 23, 2, om)) return std::nullopt;
        std::int64_t off = oh * 3600 + om * 60;
        secs += (s[19] == '+') ? -off : off;
    }
    return secs * 1'000'000'000LL;
}

}  // namespace feed
