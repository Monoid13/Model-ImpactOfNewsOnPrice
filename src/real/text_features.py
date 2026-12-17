"""Text features for earnings 8-Ks (Exhibit 99 press releases).

Run after event_study.py:   python src/real/text_features.py

For each overnight earnings event (item 2.02) we download the press release
exhibit from EDGAR and compute:
    lm_tone        (pos - neg) / (pos + neg), Loughran-McDonald finance lexicon
    lm_neg, lm_unc negative / uncertainty words per 1,000 words
    num_density    numeric tokens per 1,000 words (hard information)
    guidance       1 if the release says guidance/outlook was raised (hand-audited
                   precision ~80%); lowered-guidance regex kept only for reference
    length         word count (log)

Then the key test (same spirit as Lopez-Lira & Tang / Tetlock):
    Does text predict (a) the overnight gap, and (b) the post-open drift
    *after controlling for the gap*?  (b) is the economically relevant one: the
    gap is not tradable, the drift is.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from event_study import ROOT, RAW, OUT, TZ, ols_cluster, fmt_coef

SEC_UA = "Model-NewsOnHFT research admin@example.com"
CACHE = RAW / "exhibits"

RAISE = re.compile(
    r"\b(rais(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|boost(?:s|ed)?|lift(?:s|ed)?|"
    r"upgrad(?:e|es|ed)|improv(?:e|es|ed))\b[^.]{0,80}\b(guidance|outlook|forecast|full[- ]year|expectations?)\b"
    r"|\b(guidance|outlook|forecast)\b[^.]{0,60}\b(raised|increased)\b",
    re.I,
)
# Precision audit (hand-checked random samples): "above"/"below" were dropped
# because they mostly matched "the table below" / "presented above".
LOWER = re.compile(
    r"\b(lower(?:s|ed|ing)?|reduc(?:e|es|ed|ing)|cut(?:s|ting)?|withdr(?:aw|aws|ew|awn)|"
    r"suspend(?:s|ed)?|narrow(?:s|ed)? (?:the )?(?:low|bottom)|downgrad(?:e|es|ed))\b[^.]{0,80}"
    r"\b(guidance|outlook|forecast|full[- ]year|expectations?)\b"
    r"|\b(guidance|outlook|forecast)\b[^.]{0,60}\b(lowered|reduced|withdrawn)\b",
    re.I,
)


def get(url: str) -> bytes:
    for k in range(5):
        try:
            time.sleep(0.12)
            req = urllib.request.Request(url, headers={"User-Agent": SEC_UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if k == 4:
                raise
            time.sleep(2**k)
    raise RuntimeError


def exhibit_text(filing_url: str) -> str:
    folder = filing_url.rsplit("/", 1)[0]
    key = folder.split("/data/")[1].replace("/", "_")
    f = CACHE / f"{key}.txt"
    if f.exists():
        return f.read_text()
    idx = json.loads(get(folder + "/index.json"))["directory"]["item"]
    names = [i["name"] for i in idx if i["name"].lower().endswith((".htm", ".html", ".txt"))]
    ex = [n for n in names if re.search(r"ex[-_]?99|dex99|exhibit99|ex99", n.lower())]
    if not ex:
        ex = [filing_url.rsplit("/", 1)[1]]
    raw = get(f"{folder}/{sorted(ex)[0]}").decode("utf-8", "ignore")
    txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    txt = html.unescape(re.sub(r"<[^>]+>", " ", txt))
    txt = re.sub(r"\s+", " ", txt)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(txt)
    return txt


def lm_sets():
    lm = pd.read_csv(RAW / "LM.csv")
    w = lm["Word"].astype(str).str.upper()
    return set(w[lm["Positive"] > 0]), set(w[lm["Negative"] > 0]), set(w[lm["Uncertainty"] > 0])


def features(txt: str, pos, neg, unc) -> dict:
    # Use the narrative part: tables of numbers dominate the tail of releases.
    body = txt[:15000]
    words = re.findall(r"[A-Za-z]+", body)
    W = [w.upper() for w in words]
    n = max(len(W), 1)
    p = sum(w in pos for w in W)
    ng = sum(w in neg for w in W)
    u = sum(w in unc for w in W)
    nums = len(re.findall(r"\$?\d[\d,.]*%?", body))
    g_up, g_dn = len(RAISE.findall(body)), len(LOWER.findall(body))
    return {
        "lm_tone": (p - ng) / max(p + ng, 1),
        "lm_neg": 1000 * ng / n,
        "lm_unc": 1000 * u / n,
        "num_density": 1000 * nums / n,
        # Binary raise flag: the "lowered" pattern had ~40% precision in a hand
        # audit (guidance cuts are phrased euphemistically), so it is not used.
        "guidance": int(g_up > 0),
        "guidance_lower_lex": int(g_dn > 0),
        "log_len": np.log(len(re.findall(r"[A-Za-z]+", txt)) + 1),
    }


def main():
    P = pd.read_csv(OUT / "panel_8k.csv.gz", parse_dates=["date"])
    E = P[P["event"] & (P["category"] == "earnings (2.02)")].copy()
    fil = pd.read_csv(RAW / "filings.csv")
    fil["t"] = pd.to_datetime(fil["accepted_utc"], utc=True).dt.tz_convert(TZ)
    fil = fil[fil["items"].astype(str).str.contains("2.02")]

    # match each event (ticker, session D) to its 2.02 filing: latest one accepted before D 09:30
    def match(row):
        f = fil[(fil["ticker"] == row.ticker) & (fil["t"] < pd.Timestamp(row.date).tz_localize(TZ) + pd.Timedelta(hours=9.5))]
        f = f[f["t"] > pd.Timestamp(row.date).tz_localize(TZ) - pd.Timedelta(days=4)]
        return f.sort_values("t")["url"].iloc[-1] if len(f) else None

    E["url"] = [match(r) for r in E.itertuples()]
    E = E.dropna(subset=["url"])
    print(f"earnings events with filings: {len(E)}; downloading exhibits ...", flush=True)

    with ThreadPoolExecutor(4) as ex:
        texts = list(ex.map(lambda u: _safe(exhibit_text, u), E["url"]))
    pos, neg, unc = lm_sets()
    F = pd.DataFrame([features(t, pos, neg, unc) if t else {} for t in texts], index=E.index)
    E = E.join(F).dropna(subset=["lm_tone"])
    E.to_csv(OUT / "earnings_text_panel.csv", index=False)

    lines = [f"Earnings events with press-release text: {len(E)}",
             f"guidance raised (flag=1): {(E['guidance'] > 0).sum()}, not detected: {(E['guidance'] == 0).sum()}"]
    cl = E["date"].astype(str).values
    z = lambda s: (s - s.mean()) / s.std()  # noqa: E731
    E["post"] = E["o30"] + E["rest"]  # open -> close

    lines.append("\n## 7a. Does the text predict the overnight gap? (gap in bps on 1-sd text feature)")
    for col in ("lm_tone", "lm_neg", "lm_unc", "num_density", "guidance"):
        b, se = ols_cluster(z(E[[col]]).values, E["gap"].values * 1e4, cl)
        lines.append(f"  {col:12s} {fmt_coef(b, se)}")
    X = z(E[["lm_tone", "lm_unc", "num_density", "guidance"]]).values
    b, se = ols_cluster(X, E["gap"].values * 1e4, cl)
    yhat = np.column_stack([np.ones(len(X)), X]) @ b
    r2 = 1 - np.sum((E["gap"] * 1e4 - yhat) ** 2) / np.sum((E["gap"] * 1e4 - E["gap"].mean() * 1e4) ** 2)
    lines.append(f"  joint model in-sample R2 = {r2:.3f}")

    lines.append("\n## 7b. Does text predict the post-open move, controlling for the gap? (bps)")
    for ycol, lab in (("o30", "open→10:00"), ("post", "open→close"), ("next", "next day")):
        d = E.dropna(subset=[ycol])
        for col in ("lm_tone", "guidance", "lm_unc"):
            X = np.column_stack([d["gap"].values * 1e4, z(d[col]).values])
            b, se = ols_cluster(X, d[ycol].values * 1e4, d["date"].astype(str).values)
            lines.append(f"  {lab:11s} on [gap, {col:9s}]: gap {fmt_coef(b, se, 1)}  {col} {fmt_coef(b, se, 2)}")

    lines.append("\n## 7c. Disagreement between text and price (tone sign ≠ gap sign)")
    E["conflict"] = np.sign(E["lm_tone"] - E["lm_tone"].median()) != np.sign(E["gap"])
    for lab, d in E.groupby("conflict"):
        b, se = ols_cluster(d[["gap"]].values, d["post"].values, d["date"].astype(str).values)
        lines.append(f"  {'conflict' if lab else 'agree   '}: open→close on gap {fmt_coef(b, se)}  n={len(d)}  "
                     f"mean |post| {d['post'].abs().mean() * 1e4:.0f} bps")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "text_features_8k.txt").write_text(txt + "\n")


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        print("  skip:", a[0], e)
        return ""


if __name__ == "__main__":
    main()
