#pragma once
// Parallel HTTP GETs over libcurl-multi with keep-alive handle reuse and a
// token-bucket request budget. One HttpClient per thread (curl handles are not
// shared across threads).

#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "rate_limiter.hpp"


namespace feed {

struct HttpResult {
    std::string url;
    long status = 0;      // 0 = transport error (see error)
    std::string body;
    std::string error;
    std::int64_t recv_ns = 0;
};

class HttpClient {
public:
    HttpClient(std::string user_agent, double max_rps, int timeout_ms = 10000);
    ~HttpClient();
    HttpClient(const HttpClient&) = delete;
    HttpClient& operator=(const HttpClient&) = delete;

    // Fetch all URLs concurrently. Results are in the same order as `urls`.
    std::vector<HttpResult> get_all(const std::vector<std::string>& urls, const std::atomic<bool>& stop);
    HttpResult get(const std::string& url, const std::atomic<bool>& stop) { return get_all({url}, stop)[0]; }

private:
    void* handle_for(const std::string& url);

    std::string ua_;
    int timeout_ms_;
    TokenBucket limiter_;
    void* multi_;
    std::unordered_map<std::string, void*> handles_;  // URL -> CURL* (keep-alive reuse)
};

}  // namespace feed
