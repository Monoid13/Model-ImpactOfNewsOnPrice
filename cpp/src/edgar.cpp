#include "edgar.hpp"

#include <algorithm>
#include <cctype>
#include <regex>

#include "sources.hpp"  // parse_iso_utc_ns

namespace feed {
namespace {

std::string_view between(std::string_view s, std::string_view a, std::string_view b, std::size_t from = 0) {
    auto i = s.find(a, from);
    if (i == std::string_view::npos) return {};
    i += a.size();
    auto j = s.find(b, i);
    if (j == std::string_view::npos) return {};
    return s.substr(i, j - i);
}

std::string lower(std::string_view s) {
    std::string o(s);
    for (auto& c : o) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return o;
}

const std::vector<std::pair<std::string, std::string>> kPriority = {
    {"2.02", "earnings (2.02)"},          {"5.02", "exec/board change (5.02)"},
    {"1.01", "material agreement (1.01)"}, {"2.01", "M&A completed (2.01)"},
    {"7.01", "Reg FD disclosure (7.01)"},  {"8.01", "other events (8.01)"},
    {"5.07", "shareholder vote (5.07)"},
};

}  // namespace

std::string Filing::items_joined() const {
    std::string s;
    for (auto& i : items) s += (s.empty() ? "" : ",") + i;
    return s;
}

std::string Filing::category() const {
    for (auto& [code, name] : kPriority)
        if (std::find(items.begin(), items.end(), code) != items.end()) return name;
    return "other";
}

bool Filing::earnings() const { return std::find(items.begin(), items.end(), "2.02") != items.end(); }

std::vector<Filing> parse_edgar_atom(std::string_view xml) {
    std::vector<Filing> out;
    std::size_t pos = 0;
    while ((pos = xml.find("<entry>", pos)) != std::string_view::npos) {
        auto end = xml.find("</entry>", pos);
        if (end == std::string_view::npos) break;
        std::string_view e = xml.substr(pos, end - pos);
        pos = end;

        Filing f;
        // <title>8-K - McEwen Inc. (0000314203) (Filer)</title>
        std::string_view title = between(e, "<title>", "</title>");
        auto dash = title.find(" - ");
        if (dash == std::string_view::npos) continue;
        f.form = std::string(title.substr(0, dash));
        auto paren = title.rfind(") (");
        auto open = paren == std::string_view::npos ? std::string_view::npos : title.rfind('(', paren);
        if (open == std::string_view::npos) continue;
        f.company = std::string(title.substr(dash + 3, open - dash - 4));
        f.cik = std::strtoll(std::string(title.substr(open + 1, paren - open - 1)).c_str(), nullptr, 10);
        f.url = std::string(between(e, "href=\"", "\""));
        f.accession = std::string(between(e, "accession-number=", "<"));
        if (auto t = parse_iso_utc_ns(between(e, "<updated>", "</updated>"))) f.accepted_ns = *t;
        // Items appear in the summary as "Item 2.02: Results of Operations ..."
        std::string_view summary = between(e, "<summary", "</summary>");
        for (std::size_t k = 0; (k = summary.find("Item ", k)) != std::string_view::npos; k += 5) {
            std::string_view code = summary.substr(k + 5, 4);
            if (code.size() == 4 && std::isdigit(static_cast<unsigned char>(code[0])) && code[1] == '.' &&
                std::isdigit(static_cast<unsigned char>(code[2])) && std::isdigit(static_cast<unsigned char>(code[3])))
                f.items.emplace_back(code);
        }
        if (f.form.rfind("8-K", 0) == 0 && !f.accession.empty() && f.cik > 0) out.push_back(std::move(f));
    }
    return out;
}

std::unordered_map<std::int64_t, CikEntry> parse_company_tickers(std::string_view json) {
    // {"0":{"cik_str":320193,"ticker":"AAPL","title":"Apple Inc."},"1":{...}}
    std::unordered_map<std::int64_t, CikEntry> m;
    int rank = 0;
    for (std::size_t p = 0; (p = json.find("\"cik_str\":", p)) != std::string_view::npos;) {
        p += 10;
        std::int64_t cik = std::strtoll(std::string(json.substr(p, 12)).c_str(), nullptr, 10);
        std::string ticker(between(json, "\"ticker\":\"", "\"", p));
        if (cik > 0 && !ticker.empty() && !m.count(cik)) m.emplace(cik, CikEntry{ticker, rank});
        ++rank;
    }
    return m;
}

std::vector<std::string> parse_index_json_names(std::string_view json) {
    std::vector<std::string> names;
    for (std::size_t p = 0; (p = json.find("\"name\":\"", p)) != std::string_view::npos;) {
        p += 8;
        auto q = json.find('"', p);
        if (q == std::string_view::npos) break;
        names.emplace_back(json.substr(p, q - p));
        p = q;
    }
    return names;
}

std::optional<std::string> pick_exhibit_99(const std::vector<std::string>& names) {
    std::vector<std::string> ex;
    for (auto& n : names) {
        std::string l = lower(n);
        bool doc = l.size() > 4 && (l.ends_with(".htm") || l.ends_with(".html") || l.ends_with(".txt"));
        if (doc && (l.find("ex99") != std::string::npos || l.find("ex-99") != std::string::npos ||
                    l.find("ex_99") != std::string::npos || l.find("exhibit99") != std::string::npos))
            ex.push_back(n);
    }
    if (ex.empty()) return std::nullopt;
    std::sort(ex.begin(), ex.end());
    return ex.front();
}

std::string html_to_text(std::string_view html) {
    std::string out;
    out.reserve(html.size() / 3);
    bool in_tag = false, last_space = false;
    for (std::size_t i = 0; i < html.size(); ++i) {
        char c = html[i];
        if (in_tag) {
            if (c == '>') in_tag = false;
            continue;
        }
        if (c == '<') {
            // skip <script>/<style> blocks entirely
            for (std::string_view tag : {"<script", "<style"}) {
                if (lower(html.substr(i, tag.size())) == tag) {
                    auto close = lower(html.substr(i)).find("</" + std::string(tag.substr(1)));
                    i = close == std::string::npos ? html.size() : i + close;
                    break;
                }
            }
            in_tag = true;
            if (!last_space) out += ' ', last_space = true;
            continue;
        }
        if (c == '&') {  // minimal entity handling
            auto semi = html.find(';', i);
            if (semi != std::string_view::npos && semi - i <= 8) {
                std::string ent(html.substr(i, semi - i + 1));
                c = (ent == "&amp;") ? '&' : (ent == "&#8217;" || ent == "&rsquo;") ? '\'' : ' ';
                i = semi;
            }
        }
        bool sp = std::isspace(static_cast<unsigned char>(c));
        if (sp && last_space) continue;
        out += sp ? ' ' : c;
        last_space = sp;
    }
    return out;
}

int detect_guidance_raise(std::string_view text) {
    static const std::regex raise(
        R"(\b(rais(e|es|ed|ing)|increas(e|es|ed|ing)|boost(s|ed)?|lift(s|ed)?|upgrad(e|es|ed)|improv(e|es|ed))\b)"
        R"([^.]{0,80}\b(guidance|outlook|forecast|full[- ]year|expectations?)\b)"
        R"(|\b(guidance|outlook|forecast)\b[^.]{0,60}\b(raised|increased)\b)",
        std::regex::icase | std::regex::optimize);
    std::string body(text.substr(0, 15000));
    return std::regex_search(body, raise) ? 1 : 0;
}

double typical_move_bps(const std::string& category) {
    static const std::unordered_map<std::string, double> m = {
        {"earnings (2.02)", 280.4},          {"shareholder vote (5.07)", 82.0},
        {"material agreement (1.01)", 65.4}, {"Reg FD disclosure (7.01)", 64.1},
        {"exec/board change (5.02)", 61.9},  {"other events (8.01)", 51.7},
        {"other", 72.7},
    };
    auto it = m.find(category);
    return it == m.end() ? 55.0 : it->second;  // 55 bps = no-news control median
}

}  // namespace feed
