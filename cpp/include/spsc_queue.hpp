#pragma once
// Lock-free single-producer / single-consumer ring buffer.
//
// The classic low-latency hand-off between a market-data thread and a
// strategy/IO thread:
//   * capacity is a power of two, so index wrap is a mask, not a modulo;
//   * head and tail live on separate cache lines (no false sharing);
//   * each side caches the other side's index and only re-reads the atomic
//     when the cached value says the queue looks full/empty;
//   * acquire/release ordering is sufficient (one writer per index).

#include <atomic>
#include <cstddef>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace feed {

inline constexpr std::size_t kCacheLine = 64;

template <typename T>
class SpscQueue {
    static_assert(std::is_trivially_copyable_v<T>, "SpscQueue<T> requires trivially copyable T");

public:
    explicit SpscQueue(std::size_t capacity_pow2) : buf_(capacity_pow2), mask_(capacity_pow2 - 1) {
        if (capacity_pow2 < 2 || (capacity_pow2 & mask_) != 0)
            throw std::invalid_argument("SpscQueue capacity must be a power of two >= 2");
    }

    // Producer side. Returns false if full (caller decides: drop, spin, or count).
    bool try_push(const T& v) {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h - tail_cache_ > mask_) {
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (h - tail_cache_ > mask_) return false;
        }
        buf_[h & mask_] = v;
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    // Consumer side.
    std::optional<T> try_pop() {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (t == head_cache_) {
            head_cache_ = head_.load(std::memory_order_acquire);
            if (t == head_cache_) return std::nullopt;
        }
        T v = buf_[t & mask_];
        tail_.store(t + 1, std::memory_order_release);
        return v;
    }

    std::size_t size_approx() const {
        return head_.load(std::memory_order_acquire) - tail_.load(std::memory_order_acquire);
    }
    std::size_t capacity() const { return mask_ + 1; }

private:
    std::vector<T> buf_;
    const std::size_t mask_;

    alignas(kCacheLine) std::atomic<std::size_t> head_{0};  // written by producer
    alignas(kCacheLine) std::size_t tail_cache_{0};          // producer's view of tail
    alignas(kCacheLine) std::atomic<std::size_t> tail_{0};  // written by consumer
    alignas(kCacheLine) std::size_t head_cache_{0};          // consumer's view of head
};

}  // namespace feed
