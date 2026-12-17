#include "http.hpp"

#include <curl/curl.h>

#include "tick.hpp"

namespace feed {
namespace {
size_t write_body(char* ptr, size_t size, size_t nmemb, void* userdata) {
    static_cast<std::string*>(userdata)->append(ptr, size * nmemb);
    return size * nmemb;
}
constexpr std::size_t kMaxCachedHandles = 512;
}  // namespace

HttpClient::HttpClient(std::string user_agent, double max_rps, int timeout_ms)
    : ua_(std::move(user_agent)), timeout_ms_(timeout_ms), limiter_(max_rps, 1.0 + max_rps), multi_(curl_multi_init()) {}

HttpClient::~HttpClient() {
    for (auto& [url, h] : handles_) curl_easy_cleanup(static_cast<CURL*>(h));
    curl_multi_cleanup(static_cast<CURLM*>(multi_));
}

void* HttpClient::handle_for(const std::string& url) {
    auto it = handles_.find(url);
    if (it != handles_.end()) return it->second;
    if (handles_.size() >= kMaxCachedHandles) {  // bound memory for one-off URLs
        for (auto& [u, h] : handles_) curl_easy_cleanup(static_cast<CURL*>(h));
        handles_.clear();
    }
    CURL* h = curl_easy_init();
    curl_easy_setopt(h, CURLOPT_URL, url.c_str());
    curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, write_body);
    curl_easy_setopt(h, CURLOPT_USERAGENT, ua_.c_str());
    curl_easy_setopt(h, CURLOPT_TIMEOUT_MS, static_cast<long>(timeout_ms_));
    curl_easy_setopt(h, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(h, CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, 1L);
    handles_.emplace(url, h);
    return h;
}

std::vector<HttpResult> HttpClient::get_all(const std::vector<std::string>& urls, const std::atomic<bool>& stop) {
    std::vector<HttpResult> out(urls.size());
    CURLM* multi = static_cast<CURLM*>(multi_);
    std::vector<CURL*> easy(urls.size());
    for (std::size_t i = 0; i < urls.size(); ++i) {
        out[i].url = urls[i];
        limiter_.acquire(stop);
        easy[i] = static_cast<CURL*>(handle_for(urls[i]));
        curl_easy_setopt(easy[i], CURLOPT_WRITEDATA, &out[i].body);
        curl_easy_setopt(easy[i], CURLOPT_PRIVATE, reinterpret_cast<char*>(i));
        curl_multi_add_handle(multi, easy[i]);
    }
    int running = 0;
    do {
        curl_multi_perform(multi, &running);
        if (running) curl_multi_poll(multi, nullptr, 0, 100, nullptr);
    } while (running && !stop.load(std::memory_order_relaxed));

    int msgs = 0;
    while (CURLMsg* m = curl_multi_info_read(multi, &msgs)) {
        if (m->msg != CURLMSG_DONE) continue;
        char* p = nullptr;
        curl_easy_getinfo(m->easy_handle, CURLINFO_PRIVATE, &p);
        auto i = reinterpret_cast<std::size_t>(p);
        out[i].recv_ns = now_ns();
        if (m->data.result != CURLE_OK) out[i].error = curl_easy_strerror(m->data.result);
        else curl_easy_getinfo(m->easy_handle, CURLINFO_RESPONSE_CODE, &out[i].status);
    }
    for (auto* h : easy) curl_multi_remove_handle(multi, h);
    return out;
}

}  // namespace feed
