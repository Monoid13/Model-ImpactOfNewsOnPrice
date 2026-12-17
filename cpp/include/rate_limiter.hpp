#pragma once
// Token-bucket rate limiter: `rate` tokens/second, bursts up to `burst`.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>

namespace feed {

class TokenBucket {
public:
    TokenBucket(double rate_per_sec, double burst)
        : rate_(rate_per_sec), burst_(burst), tokens_(burst), last_(std::chrono::steady_clock::now()) {}

    // Non-blocking: take a token if one is available.
    bool try_acquire() {
        refill();
        if (tokens_ >= 1.0) {
            tokens_ -= 1.0;
            return true;
        }
        return false;
    }

    // Blocking (cooperative): wait for a token unless `stop` is set.
    void acquire(const std::atomic<bool>& stop) {
        while (!try_acquire() && !stop.load(std::memory_order_relaxed)) {
            const double wait_s = (1.0 - tokens_) / rate_;
            std::this_thread::sleep_for(std::chrono::duration<double>(std::max(wait_s, 1e-4)));
        }
    }

private:
    void refill() {
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        tokens_ = std::min(burst_, tokens_ + dt * rate_);
    }

    double rate_, burst_, tokens_;
    std::chrono::steady_clock::time_point last_;
};

}  // namespace feed
