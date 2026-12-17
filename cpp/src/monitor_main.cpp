// edgar_monitor: live 8-K monitor.
//
// Thread 1 (EDGAR): polls SEC's "current filings" Atom feed for 8-Ks, de-duplicates
//   by accession number, maps CIK -> ticker, measures detection latency, and for
//   earnings / Reg FD filings downloads the press release (Exhibit 99) and runs
//   the "guidance raised" detector from the study.
// Thread 2 (tracker, main): polls 1-minute bars (extended hours included) for every
//   ticker with an active filing plus SPY, computes the market-adjusted reaction
//   (checkpoints, overnight gap, 10:00 ET follow-through), flags moves that are large
//   relative to the study's typical move, and raises the study-rule alert.
//
// Outputs (in --out-dir): filings.csv, reactions.csv, ticks.csv, plus a live dashboard.
// Research tool only: free/unofficial price data, no trading advice.

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "edgar.hpp"
#include "engine.hpp"
#include "http.hpp"
#include "reaction.hpp"

using namespace feed;
namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

struct Options {
    int universe = 1500;
    std::string tickers_file = "../data/raw/company_tickers.json";
    int edgar_interval_s = 15;
    int price_interval_s = 15;
    int lookback_min = 60;
    double track_hours = 30;
    double duration_s = 0;
    std::string out_dir = "monitor_out";
    std::string sec_ua = "Model-NewsOnHFT research admin@example.com";
    bool clear = true;
    int max_rows = 25;
};

std::string csv_quote(const std::string& s) {
    std::string o = "\"";
    for (char c : s) o += (c == '"') ? std::string("\"\"") : std::string(1, c);
    return o + "\"";
}

std::string fmt_et(std::int64_t ns, int gmtoff) {
    std::int64_t local = ns / 1'000'000'000LL + gmtoff;
    std::int64_t day = local / 86400, sod = local % 86400;
    // civil date from days (H. Hinnant)
    std::int64_t z = day + 719468, era = z / 146097;
    unsigned doe = static_cast<unsigned>(z - era * 146097);
    unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153;
    unsigned d = doy - (153 * mp + 2) / 5 + 1, m = mp < 10 ? mp + 3 : mp - 9;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%02u-%02u %02lld:%02lld:%02lld", m, d, (long long)(sod / 3600),
                  (long long)(sod / 60 % 60), (long long)(sod % 60));
    return buf;
}

std::string opt_bps(const std::optional<double>& v) {
    if (!v) return "    .";
    char b[16];
    std::snprintf(b, sizeof b, "%+5.0f", *v);
    return b;
}

std::string short_cat(const std::string& c) {
    auto p = c.find(" (");
    return p == std::string::npos ? c : c.substr(0, p);
}

// ----------------------------------------------------------------- shared state
struct Shared {
    std::mutex mu;
    std::deque<Filing> pending;  // EDGAR -> tracker (low rate: a mutex is the right tool)
    std::atomic<std::uint64_t> polls{0}, seen{0}, in_universe{0}, errors{0};
    std::vector<double> latencies_s;  // live detections only (not startup backfill)
};

// ----------------------------------------------------------------- EDGAR thread
void edgar_loop(const Options& o, const std::unordered_map<std::int64_t, CikEntry>& ciks, Shared& sh) {
    HttpClient sec(o.sec_ua, 5.0, 15000);  // SEC fair-access limit is 10 req/s
    const std::string feed_url =
        "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&company=&dateb=&owner=include"
        "&start=0&count=100&output=atom";
    std::ofstream out(o.out_dir + "/filings.csv", std::ios::app);
    if (out.tellp() == 0)
        out << "detected_ns,accepted_ns,latency_s,backfilled,accession,cik,ticker,form,items,category,guidance,"
               "company,url\n";
    std::unordered_set<std::string> seen;
    bool first = true;
    while (!g_stop.load()) {
        const auto t0 = std::chrono::steady_clock::now();
        HttpResult r = sec.get(feed_url, g_stop);
        sh.polls++;
        if (g_stop.load()) break;
        if (r.status != 200) {
            sh.errors++;
            std::cerr << "[edgar] feed HTTP " << r.status << " " << r.error << "\n";
        } else {
            auto filings = parse_edgar_atom(r.body);
            std::reverse(filings.begin(), filings.end());  // oldest first
            const std::int64_t now = now_ns();
            for (auto& f : filings) {
                if (!seen.insert(f.accession).second) continue;
                if (first && f.accepted_ns < now - o.lookback_min * 60'000'000'000LL) continue;
                f.detected_ns = now;
                sh.seen++;
                if (auto it = ciks.find(f.cik); it != ciks.end() && it->second.rank < o.universe) {
                    f.ticker = it->second.ticker;
                    f.universe_rank = it->second.rank;
                }
                if (!f.ticker.empty() && (f.earnings() || f.category() == "Reg FD disclosure (7.01)")) {
                    // Exhibit 99 press release -> guidance flag
                    std::string folder = f.url.substr(0, f.url.rfind('/'));
                    HttpResult idx = sec.get(folder + "/index.json", g_stop);
                    if (idx.status == 200) {
                        if (auto ex = pick_exhibit_99(parse_index_json_names(idx.body))) {
                            HttpResult doc = sec.get(folder + "/" + *ex, g_stop);
                            if (doc.status == 200) f.guidance = detect_guidance_raise(html_to_text(doc.body));
                        }
                    }
                }
                const double lat = (f.detected_ns - f.accepted_ns) / 1e9;
                out << f.detected_ns << ',' << f.accepted_ns << ',' << lat << ',' << (first ? 1 : 0) << ','
                    << f.accession << ',' << f.cik << ',' << f.ticker << ',' << f.form << ','
                    << csv_quote(f.items_joined()) << ',' << csv_quote(f.category()) << ',' << f.guidance << ','
                    << csv_quote(f.company) << ',' << f.url << '\n';
                out.flush();
                // Exhibit-only filings (item 9.01 alone, typically 8-K/A) carry no new event.
                const bool exhibit_only = f.items.empty() || (f.items.size() == 1 && f.items[0] == "9.01");
                if (!f.ticker.empty() && !exhibit_only) {
                    sh.in_universe++;
                    std::lock_guard<std::mutex> lk(sh.mu);
                    if (!first) sh.latencies_s.push_back(lat);
                    sh.pending.push_back(std::move(f));
                }
            }
            first = false;
        }
        auto next = t0 + std::chrono::seconds(o.edgar_interval_s);
        while (!g_stop.load() && std::chrono::steady_clock::now() < next)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

// ----------------------------------------------------------------- tracker
struct Tracked {
    Filing f;
    Reaction r;
    bool done = false;
};

std::string yahoo_url(const std::string& sym) {
    return "https://query2.finance.yahoo.com/v8/finance/chart/" + sym + "?interval=1m&range=5d&includePrePost=true";
}

void render(const Options& o, const std::vector<Tracked*>& rows, Shared& sh, int gmtoff, std::size_t n_symbols,
            double poll_ms) {
    std::ostringstream s;
    if (o.clear && isatty(STDOUT_FILENO)) s << "\033[2J\033[H";
    double med = 0;
    {
        std::lock_guard<std::mutex> lk(sh.mu);
        auto v = sh.latencies_s;
        if (!v.empty()) {
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            med = v[v.size() / 2];
        }
    }
    s << "edgar_monitor  " << fmt_et(now_ns(), gmtoff) << " ET | EDGAR polls " << sh.polls << ", 8-Ks seen "
      << sh.seen << ", tracked (universe, non-exhibit) " << sh.in_universe << ", median detection latency "
      << (med > 0 ? std::to_string(static_cast<int>(med)) + "s" : std::string("n/a")) << " | prices: "
      << n_symbols << " symbols, last poll " << static_cast<int>(poll_ms) << " ms\n";
    s << "abnormal returns vs SPY in bps; Gap = prev close->open (filings outside 9:30-16:00 ET); "
         "xTyp = |move| / study's typical move for the item\n\n";
    char hdr[256];
    std::snprintf(hdr, sizeof hdr, "%-14s %-6s %-14s %-12s %3s %7s %6s %5s %5s %5s %5s %5s %5s %5s %5s %5s  %s\n",
                  "Accepted ET", "Ticker", "Items", "Type", "Gd", "Price", "AbnNow", "+1m", "+5m", "+15m", "+30m",
                  "+60m", "Gap", "o30", "10:00>", "xTyp", "Signal");
    s << hdr;
    int n = 0;
    for (auto* t : rows) {
        if (n++ >= o.max_rows) break;
        const auto& f = t->f;
        const auto& r = t->r;
        char line[512];
        std::string items = f.items_joined();
        if (items.size() > 14) items = items.substr(0, 13) + "+";
        std::string gd = f.guidance < 0 ? "-" : (f.guidance ? "UP" : "no");
        if (!r.ready) {
            std::snprintf(line, sizeof line, "%-14s %-6s %-14s %-12s %3s   (waiting for price data)\n",
                          fmt_et(f.accepted_ns, gmtoff).c_str(), f.ticker.c_str(), items.c_str(),
                          short_cat(f.category()).substr(0, 12).c_str(), gd.c_str());
        } else {
            std::snprintf(line, sizeof line,
                          "%-14s %-6s %-14s %-12s %3s %7.2f %+6.0f %5s %5s %5s %5s %5s %5s %5s %5s %5.1f  %s%s\n",
                          fmt_et(f.accepted_ns, gmtoff).c_str(), f.ticker.c_str(), items.c_str(),
                          short_cat(f.category()).substr(0, 12).c_str(), gd.c_str(), r.last, r.abn_bps,
                          opt_bps(r.chk_abn_bps[0]).c_str(), opt_bps(r.chk_abn_bps[1]).c_str(),
                          opt_bps(r.chk_abn_bps[2]).c_str(), opt_bps(r.chk_abn_bps[3]).c_str(),
                          opt_bps(r.chk_abn_bps[4]).c_str(), opt_bps(r.gap_abn_bps).c_str(),
                          opt_bps(r.o30_abn_bps).c_str(), opt_bps(r.since10_abn_bps).c_str(), r.x_typical,
                          r.x_typical >= 2 ? "[UNUSUAL] " : "", r.signal.c_str());
        }
        s << line;
    }
    if (rows.empty()) s << "(no tracked 8-Ks yet; filings in the universe appear here as they are accepted)\n";
    std::cout << s.str() << std::flush;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + k);
            return argv[++i];
        };
        try {
            if (k == "--universe") o.universe = std::stoi(next());
            else if (k == "--tickers-file") o.tickers_file = next();
            else if (k == "--edgar-interval-s") o.edgar_interval_s = std::max(5, std::stoi(next()));
            else if (k == "--price-interval-s") o.price_interval_s = std::max(5, std::stoi(next()));
            else if (k == "--lookback-min") o.lookback_min = std::stoi(next());
            else if (k == "--track-hours") o.track_hours = std::stod(next());
            else if (k == "--duration-s") o.duration_s = std::stod(next());
            else if (k == "--out-dir") o.out_dir = next();
            else if (k == "--sec-ua") o.sec_ua = next();
            else if (k == "--no-clear") o.clear = false;
            else if (k == "--rows") o.max_rows = std::stoi(next());
            else {
                std::cerr << "usage: edgar_monitor [--universe N] [--lookback-min M] [--edgar-interval-s S]\n"
                             "  [--price-interval-s S] [--track-hours H] [--duration-s S] [--out-dir DIR]\n"
                             "  [--tickers-file company_tickers.json] [--sec-ua \"name contact@domain\"]\n"
                             "  [--no-clear] [--rows N]\n";
                return k == "-h" || k == "--help" ? 0 : 2;
            }
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 2;
        }
    }
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    fs::create_directories(o.out_dir);

    // CIK -> ticker map (SEC's file is ordered roughly by market cap).
    std::string tickers_json;
    if (fs::exists(o.tickers_file)) {
        std::ifstream in(o.tickers_file);
        tickers_json.assign(std::istreambuf_iterator<char>(in), {});
    } else {
        HttpClient sec(o.sec_ua, 2.0);
        auto r = sec.get("https://www.sec.gov/files/company_tickers.json", g_stop);
        if (r.status != 200) {
            std::cerr << "error: cannot load company_tickers.json (HTTP " << r.status << ")\n";
            return 1;
        }
        tickers_json = r.body;
    }
    const auto ciks = parse_company_tickers(tickers_json);
    std::cerr << "[monitor] universe: top " << o.universe << " of " << ciks.size() << " SEC tickers; output -> "
              << o.out_dir << "/\n";

    Shared sh;
    std::thread edgar([&] { edgar_loop(o, ciks, sh); });

    HttpClient yahoo("Mozilla/5.0", 4.0, 10000);
    std::FILE* ticks_f = std::fopen((o.out_dir + "/ticks.csv").c_str(), "w");
    Sink ticks = make_csv_sink(ticks_f);
    std::ofstream react(o.out_dir + "/reactions.csv");
    react << "poll_ns,accession,ticker,category,ready,p0,last,move_bps,abn_bps,abn_1m,abn_5m,abn_15m,abn_30m,"
             "abn_60m,gap_abn_bps,o30_abn_bps,since10_abn_bps,x_typical,signal\n";

    std::map<std::string, Tracked> tracked;
    std::unordered_map<std::string, std::int64_t> last_tick_ts;
    std::uint64_t tick_seq = 0;
    int gmtoff = -5 * 3600;
    const auto start = std::chrono::steady_clock::now();

    while (!g_stop.load()) {
        const auto cycle = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(sh.mu);
            while (!sh.pending.empty()) {
                Filing f = std::move(sh.pending.front());
                sh.pending.pop_front();
                // Copy the key first: argument evaluation order is unspecified, so
                // emplace(f.accession, Tracked{std::move(f)}) could key on a moved-from string.
                std::string key = f.accession;
                tracked.emplace(std::move(key), Tracked{std::move(f), {}, false});
            }
        }
        std::set<std::string> syms{"SPY"};
        for (auto& [acc, t] : tracked)
            if (!t.done) syms.insert(t.f.ticker);
        std::vector<std::string> sym_list(syms.begin(), syms.end()), urls;
        for (auto& s : sym_list) urls.push_back(yahoo_url(s));

        const auto p0 = std::chrono::steady_clock::now();
        auto res = yahoo.get_all(urls, g_stop);
        const double poll_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
        std::unordered_map<std::string, Series> series;
        for (std::size_t i = 0; i < res.size(); ++i) {
            if (res[i].status != 200) continue;
            if (auto s = parse_yahoo_series(res[i].body)) {
                // Stream newly completed bars as ticks (engine's CSV sink).
                auto& lt = last_tick_ts[sym_list[i]];
                for (const auto& b : s->bars)
                    if (b.ts > lt && b.ts + 60 <= res[i].recv_ns / 1'000'000'000LL) {
                        Tick t;
                        t.symbol = Symbol(sym_list[i]);
                        t.exchange_ts_ns = (b.ts + 60) * 1'000'000'000LL;
                        t.receive_ts_ns = res[i].recv_ns;
                        t.price = b.close;
                        t.seq = ++tick_seq;
                        ticks(t);
                        lt = b.ts;
                    }
                series.emplace(sym_list[i], std::move(*s));
            }
        }
        if (series.count("SPY")) gmtoff = series["SPY"].gmtoffset_s;

        const std::int64_t now_s = now_ns() / 1'000'000'000LL;
        std::vector<Tracked*> rows;
        for (auto& [acc, t] : tracked) {
            if (!t.done && series.count(t.f.ticker) && series.count("SPY")) {
                t.r = compute_reaction(t.f, series[t.f.ticker], series["SPY"], now_s);
                auto& r = t.r;
                react << now_ns() << ',' << acc << ',' << t.f.ticker << ',' << csv_quote(t.f.category()) << ','
                      << r.ready << ',' << r.p0 << ',' << r.last << ',' << r.move_bps << ',' << r.abn_bps;
                for (auto& c : r.chk_abn_bps) react << ',' << (c ? std::to_string(*c) : "");
                for (auto* v : {&r.gap_abn_bps, &r.o30_abn_bps, &r.since10_abn_bps})
                    react << ',' << (*v ? std::to_string(**v) : "");
                react << ',' << r.x_typical << ',' << csv_quote(r.signal) << '\n';
                if (now_s > t.f.accepted_ns / 1'000'000'000LL + static_cast<std::int64_t>(o.track_hours * 3600))
                    t.done = true;
            }
            rows.push_back(&t);
        }
        react.flush();
        std::sort(rows.begin(), rows.end(),
                  [](Tracked* a, Tracked* b) { return a->f.accepted_ns > b->f.accepted_ns; });
        render(o, rows, sh, gmtoff, sym_list.size(), poll_ms);

        if (o.duration_s > 0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > o.duration_s)
            break;
        auto next = cycle + std::chrono::seconds(o.price_interval_s);
        while (!g_stop.load() && std::chrono::steady_clock::now() < next)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    g_stop.store(true);
    edgar.join();
    ticks = nullptr;  // flush CSV writer
    std::fclose(ticks_f);
    std::cerr << "[monitor] stopped. Logs in " << o.out_dir << "/ (filings.csv, reactions.csv, ticks.csv)\n";
    return 0;
}
