#pragma once
// Core market-data record passed through the engine.

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

namespace feed {

// Fixed-size symbol so Tick is trivially copyable (no heap in the hot path).
struct Symbol {
    std::array<char, 16> data{};

    Symbol() = default;
    explicit Symbol(std::string_view s) {
        std::size_t n = s.size() < data.size() - 1 ? s.size() : data.size() - 1;
        std::memcpy(data.data(), s.data(), n);
    }
    std::string_view view() const { return {data.data(), std::strlen(data.data())}; }
    bool operator==(const Symbol& o) const { return data == o.data; }
};

struct Tick {
    Symbol symbol;
    std::int64_t exchange_ts_ns = 0;  // time the venue/vendor stamped the price
    std::int64_t receive_ts_ns = 0;   // time this process received it
    double price = 0.0;
    double volume = 0.0;              // source-defined: session cumulative (live), bar volume (replay)
    std::uint64_t seq = 0;            // engine-wide sequence number
};

static_assert(std::is_trivially_copyable_v<Tick>, "Tick must be trivially copyable");

inline std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

}  // namespace feed
