#pragma once
// SEC EDGAR helpers for the live 8-K monitor.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace feed {

struct Filing {
    std::string accession;     // e.g. 0001104659-26-138569 (unique key)
    std::string form;          // 8-K or 8-K/A
    std::string company;
    std::int64_t cik = 0;
    std::string url;           // filing index page
    std::vector<std::string> items;  // e.g. {"2.02", "9.01"}
    std::int64_t accepted_ns = 0;    // EDGAR acceptance time (UTC epoch ns)
    std::int64_t detected_ns = 0;    // when this process first saw it
    std::string ticker;              // empty if not in the universe
    int universe_rank = -1;          // position in SEC's (size-ordered) ticker list
    int guidance = -1;               // -1 not checked, 0 no raise found, 1 "guidance raised"

    std::string items_joined() const;
    std::string category() const;    // same priority as src/real/event_study.py
    bool earnings() const;
};

// Parses the EDGAR "current filings" Atom feed
// (cgi-bin/browse-edgar?action=getcurrent&type=8-K&output=atom).
std::vector<Filing> parse_edgar_atom(std::string_view xml);

// CIK -> (ticker, rank) from SEC's company_tickers.json (first ticker per CIK).
struct CikEntry {
    std::string ticker;
    int rank;
};
std::unordered_map<std::int64_t, CikEntry> parse_company_tickers(std::string_view json);

// Press-release helpers.
std::vector<std::string> parse_index_json_names(std::string_view json);
std::optional<std::string> pick_exhibit_99(const std::vector<std::string>& names);
std::string html_to_text(std::string_view html);
// 1 if the narrative part (first 15k chars) says guidance/outlook was raised.
// Same pattern as src/real/text_features.py (hand-audited precision ~80%).
int detect_guidance_raise(std::string_view text);

// Typical median |overnight gap| in bps by category, from the historical study
// (results/event_study_8k.txt, Oct-Dec 2026, 745 firms). Used to scale live moves.
double typical_move_bps(const std::string& category);

}  // namespace feed
