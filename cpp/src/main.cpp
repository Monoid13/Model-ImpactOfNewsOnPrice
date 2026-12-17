// pricefeed: live / replayed / simulated stock price feed.
//
//   pricefeed --source yahoo  --symbols AAPL,MSFT,NVDA --interval-ms 1000 --out ticks.csv
//   pricefeed --source replay --dir ../data/raw/bars_1m --symbols AAPL,MSFT --speed 600
//   pricefeed --source sim    --symbols A,B,C --tick-us 100 --max-ticks 1000000 --out /dev/null
//
// Ticks go to CSV (stdout or --out); progress and stats go to stderr.

#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

#include "engine.hpp"

using namespace feed;

namespace {

std::atomic<bool> g_interrupted{false};
void on_signal(int) { g_interrupted.store(true); }

std::vector<std::string> split(const std::string& s, char sep = ',') {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, sep);)
        if (!x.empty()) out.push_back(x);
    return out;
}

void usage() {
    std::cerr << R"(usage: pricefeed --source yahoo|replay|sim [options]

common:
  --symbols A,B,C        symbols (yahoo, sim; replay: picks <dir>/<SYM>.csv)
  --out FILE             CSV output (default: stdout)
  --duration-s N         stop after N seconds (default: run until done / Ctrl-C)
  --print-every N        console summary every N ticks to stderr (default 50, 0=off)
  --queue N              ring-buffer capacity, power of two (default 65536)
  --overflow drop|block  full-queue policy (default: drop for yahoo, block otherwise)
  --busy-spin 0|1        1 = consumer never sleeps: lowest latency, uses a full core
yahoo (live polling, free/unofficial, near-real-time snapshots):
  --interval-ms N        poll interval per symbol set (default 1000)
  --rps X                max HTTP requests per second (default 5)
replay (1-minute bars saved by src/real/fetch_data.py):
  --dir DIR | --files a.csv,b.csv
  --speed X              market seconds per wall second (default 60; 0 = max)
sim (GBM + jump "news"):
  --tick-us N            microseconds between ticks (default 1000; 0 = max)
  --max-ticks N          stop after N ticks
  --seed N
)";
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "-h" || k == "--help") {
            usage();
            return 0;
        }
        if (k.rfind("--", 0) != 0 || i + 1 >= argc) {
            usage();
            return 2;
        }
        a[k.substr(2)] = argv[++i];
    }
    auto get = [&](const std::string& k, const std::string& d = "") { return a.count(k) ? a[k] : d; };

    const std::string source = get("source");
    const auto symbols = split(get("symbols"));
    std::unique_ptr<Source> src;
    try {
        if (source == "yahoo") {
            if (symbols.empty()) throw std::invalid_argument("--symbols required");
            YahooConfig c;
            c.symbols = symbols;
            c.poll_interval_ms = std::stoi(get("interval-ms", "1000"));
            c.max_requests_per_sec = std::stod(get("rps", "5"));
            src = make_yahoo_source(c);
        } else if (source == "replay") {
            ReplayConfig c;
            c.speed = std::stod(get("speed", "60"));
            if (a.count("files")) c.files = split(get("files"));
            else {
                if (!a.count("dir") || symbols.empty()) throw std::invalid_argument("--dir and --symbols, or --files");
                for (auto& s : symbols) c.files.push_back(get("dir") + "/" + s + ".csv");
            }
            src = make_replay_source(c);
        } else if (source == "sim") {
            SimConfig c;
            c.symbols = symbols.empty() ? std::vector<std::string>{"SIM"} : symbols;
            c.tick_interval_us = std::stoi(get("tick-us", "1000"));
            c.max_ticks = std::stoull(get("max-ticks", "0"));
            c.seed = std::stoull(get("seed", "42"));
            src = make_sim_source(c);
        } else {
            usage();
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        usage();
        return 2;
    }

    std::FILE* out = stdout;
    if (a.count("out")) {
        out = std::fopen(get("out").c_str(), "w");
        if (!out) {
            std::cerr << "error: cannot open " << get("out") << "\n";
            return 1;
        }
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    const std::string src_name = src->name();
    // Live feeds drop on overflow (never stall the network thread); replay/sim block (lose nothing).
    const std::string pol = get("overflow", source == "yahoo" ? "drop" : "block");
    Engine eng(std::move(src), std::stoull(get("queue", "65536")),
               pol == "drop" ? Overflow::kDrop : Overflow::kBlock);
    eng.set_busy_spin(get("busy-spin", "0") == "1");
    eng.add_sink(make_csv_sink(out));
    if (auto n = std::stoull(get("print-every", "50"))) eng.add_sink(make_console_sink(std::cerr, n));

    std::cerr << "[pricefeed] source=" << src_name << "  (Ctrl-C to stop)\n";
    const auto t0 = std::chrono::steady_clock::now();
    const double duration = std::stod(get("duration-s", "0"));
    eng.start();
    while (eng.running() && !g_interrupted.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (duration > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > duration)
            break;
    }
    eng.stop();

    const auto s = eng.stats();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << std::fixed << std::setprecision(1) << "[pricefeed] produced=" << s.produced
              << " consumed=" << s.consumed << " dropped=" << s.dropped << " in " << secs << "s ("
              << s.consumed / std::max(secs, 1e-9) << " ticks/s)\n"
              << "[pricefeed] queue latency mean=" << s.queue_lat_mean_ns << "ns max=" << s.queue_lat_max_ns
              << "ns";
    if (source == "yahoo") std::cerr << " | feed latency (receive - vendor stamp) mean=" << s.feed_lat_mean_ms << "ms";
    std::cerr << "\n";
    return 0;
}
