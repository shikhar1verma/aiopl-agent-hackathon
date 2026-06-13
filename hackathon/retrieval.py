"""Free, defensive retrieval for the financial-QA agent (Pattern A).

We fetch facts in Python and inject them into the prompt; the model never calls tools. This keeps
behaviour identical across models (nano now, qwen later) and works on any chat endpoint.

    gather_context(question) -> str   # a labeled "Context:" block of facts, or "" if nothing/failed.

Sources (all free):
  - Tavily web search (TAVILY_API_KEY): broad facts incl. SEC filings, earnings, officers, prices.
  - SEC EDGAR companyfacts XBRL (no key, needs a User-Agent): exact figures when a ticker is found.
  - DuckDuckGo via `ddgs` (optional import): fallback if Tavily is unavailable.

Design rules: NEVER raise (return "" / None on any failure) so a flaky network call can't crash the
77-question batch. Everything is cached under hackathon/.cache/ so reruns are free + deterministic.

Self-test (free-ish):  python hackathon/retrieval.py --question "Who is the current CFO of Airbnb (NASDAQ: ABNB)?"
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # dotenv optional
    pass

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
TAVILY_URL = "https://api.tavily.com/search"
EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
MAX_CONTEXT_CHARS = 6000

# us-gaap XBRL concepts worth surfacing as headline facts (label, tag aliases).
_EDGAR_TAGS: list[tuple[str, list[str]]] = [
    ("Revenue", ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"]),
    ("Net income", ["NetIncomeLoss"]),
    ("Gross profit", ["GrossProfit"]),
    ("Operating income", ["OperatingIncomeLoss"]),
    ("Cost of revenue", ["CostOfRevenue", "CostOfGoodsAndServicesSold"]),
    ("Total assets", ["Assets"]),
    ("Total liabilities", ["Liabilities"]),
    ("Stockholders equity", ["StockholdersEquity"]),
    ("Inventory", ["InventoryNet"]),
    ("Diluted EPS", ["EarningsPerShareDiluted"]),
    ("Diluted shares", ["WeightedAverageNumberOfDilutedSharesOutstanding"]),
    ("Operating cash flow", ["NetCashProvidedByUsedInOperatingActivities",
                             "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]),
    ("Capex", ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]),
]

# Generic title first-words to skip when matching a company by name (avoid false positives).
_NAME_STOP = {
    "first", "american", "general", "national", "united", "global", "group", "capital",
    "holdings", "financial", "international", "industries", "systems", "corporation",
    "company", "technologies", "enterprise", "enterprises", "consolidated", "premier",
}


# --------------------------------------------------------------------------- cache + http
def _cache(key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def _cache_get(key: str):
    p = _cache(key)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def _cache_put(key: str, value) -> None:
    try:
        _cache(key).write_text(json.dumps(value, ensure_ascii=False))
    except Exception:
        pass


def _http_json(url: str, *, payload: dict | None = None, headers: dict | None = None, timeout: int = 20):
    """GET (payload None) or POST JSON. Returns parsed JSON or None. Never raises."""
    try:
        data = json.dumps(payload).encode() if payload is not None else None
        hdrs = {"Accept": "application/json", **(headers or {})}
        if data is not None:
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data else "GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None


# --------------------------------------------------------------------------- Tavily / ddgs
def tavily_search(query: str, max_results: int = 5) -> dict | None:
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        return None
    ck = f"tavily::{max_results}::{query}"
    cached = _cache_get(ck)
    if cached is not None:
        return cached
    res = _http_json(
        TAVILY_URL,
        payload={
            "api_key": key,
            "query": query,
            "search_depth": "advanced",
            "max_results": max_results,
            "include_answer": True,
        },
        headers={"Authorization": f"Bearer {key}"},
    )
    if isinstance(res, dict) and ("results" in res or "answer" in res):
        _cache_put(ck, res)
        return res
    return None


def ddgs_search(query: str, max_results: int = 5) -> list | None:
    """Optional free fallback. Returns [{title, body, href}] or None if ddgs not installed/failed."""
    ck = f"ddgs::{max_results}::{query}"
    cached = _cache_get(ck)
    if cached is not None:
        return cached
    try:
        from ddgs import DDGS  # type: ignore
    except Exception:
        try:
            from duckduckgo_search import DDGS  # type: ignore
        except Exception:
            return None
    try:
        with DDGS() as d:
            hits = list(d.text(query, max_results=max_results))
        _cache_put(ck, hits)
        return hits
    except Exception:
        return None


# --------------------------------------------------------------------------- EDGAR
def _edgar_headers() -> dict:
    ua = os.environ.get("EDGAR_USER_AGENT", "").strip() or "hackathon-agent contact@example.com"
    return {"User-Agent": ua}


def extract_tickers(question: str) -> list[str]:
    """Pull tickers like '(NASDAQ: ABNB)', 'NYSE: X', '$AAPL'. Order-preserving, de-duped."""
    out: list[str] = []
    for m in re.finditer(
        r"(?:NYSE\s*American|NYSEARCA|NASDAQ|NASDQ|NYSE|AMEX|OTC|CBOE)\s*[:\-]\s*([A-Z]{1,6})",
        question,
    ):
        out.append(m.group(1))
    for m in re.finditer(r"\$([A-Z]{1,6})\b", question):
        out.append(m.group(1))
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def _ticker_to_cik(ticker: str) -> int | None:
    cached = _cache_get("edgar::tickers")
    table = cached
    if table is None:
        table = _http_json(EDGAR_TICKERS_URL, headers=_edgar_headers())
        if isinstance(table, dict):
            _cache_put("edgar::tickers", table)
    if not isinstance(table, dict):
        return None
    for row in table.values():
        if str(row.get("ticker", "")).upper() == ticker.upper():
            return int(row["cik_str"])
    return None


def _fmt_usd(val: float) -> str:
    a = abs(val)
    if a >= 1e9:
        return f"{val:,.0f} (${val/1e9:.2f} billion)"
    if a >= 1e6:
        return f"{val:,.0f} (${val/1e6:.1f} million)"
    return f"{val:,.2f}"


def _name_index() -> dict:
    """core-company-word -> CIK from EDGAR's ticker table (cached). Helps when no ticker is in the text."""
    cached = _cache_get("edgar::name_index")
    if cached is not None:
        return cached
    table = _cache_get("edgar::tickers")
    if table is None:
        table = _http_json(EDGAR_TICKERS_URL, headers=_edgar_headers())
        if isinstance(table, dict):
            _cache_put("edgar::tickers", table)
    idx: dict[str, int] = {}
    if isinstance(table, dict):
        for row in table.values():
            words = re.sub(r"[^a-z0-9 ]", " ", str(row.get("title", "")).lower()).split()
            if words:
                w = words[0]
                if len(w) >= 5 and w not in _NAME_STOP and w not in idx:
                    idx[w] = int(row["cik_str"])
    _cache_put("edgar::name_index", idx)
    return idx


def resolve_ciks(question: str) -> list[int]:
    """CIKs for the question: explicit tickers first, then company-name first-word matches."""
    ciks: list[int] = []
    for t in extract_tickers(question):
        c = _ticker_to_cik(t)
        if c and c not in ciks:
            ciks.append(c)
    if len(ciks) < 2:
        qwords = set(re.sub(r"[^a-z0-9 ]", " ", question.lower()).split())
        for w, c in _name_index().items():
            if w in qwords and c not in ciks:
                ciks.append(c)
    return ciks[:2]


def edgar_company_facts(cik: int, max_years: int = 4) -> str:
    """Compact headline XBRL facts (latest annual values) for a CIK. '' on any failure."""
    ck = f"edgar_facts::{cik}::{max_years}"
    cached = _cache_get(ck)
    if cached is not None:
        return cached
    facts = _http_json(EDGAR_FACTS_URL.format(cik=cik), headers=_edgar_headers())
    if not isinstance(facts, dict):
        return ""
    gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    name = facts.get("entityName", str(cik))
    lines: list[str] = []
    for label, aliases in _EDGAR_TAGS:
        chosen = next((gaap[a] for a in aliases if a in gaap), None)
        if not chosen:
            continue
        units = chosen.get("units") or {}
        unit_key = next((u for u in ("USD", "shares", "USD/shares") if u in units), None) or next(iter(units), None)
        series = units.get(unit_key) if unit_key else None
        if not series:
            continue
        annual = [e for e in series if str(e.get("form", "")).startswith("10-K") and e.get("fp") == "FY" and e.get("end")]
        if not annual:
            continue
        by_end: dict[str, dict] = {}
        for e in annual:
            by_end.setdefault(e["end"], e)   # one entry per period-end (drops duplicate comparatives)
        for end in sorted(by_end, reverse=True)[:max_years]:
            val = by_end[end].get("val")
            try:
                if unit_key == "USD":
                    shown = _fmt_usd(float(val))
                elif unit_key == "shares":
                    shown = f"{float(val):,.0f} shares"
                else:
                    shown = str(val)
            except Exception:
                shown = str(val)
            lines.append(f"  - {label} (FY ending {end}): {shown}")
    if not lines:
        return ""
    block = f"SEC EDGAR facts (official filings) for {name} (CIK {cik}):\n" + "\n".join(lines)
    _cache_put(ck, block)
    return block


# --------------------------------------------------------------------------- public API
def gather_context(question: str, *, use_tavily: bool = True, use_edgar: bool = True) -> str:
    """Return a labeled context block of retrieved facts for `question` (or "" if none)."""
    parts: list[str] = []

    if use_tavily:
        tav = tavily_search(question)
        if tav:
            if tav.get("answer"):
                parts.append("Web answer: " + str(tav["answer"]).strip())
            snippets = []
            for r in (tav.get("results") or [])[:4]:
                title = str(r.get("title", "")).strip()
                content = re.sub(r"\s+", " ", str(r.get("content", "")).strip())[:400]
                if content:
                    snippets.append(f"  - {title}: {content}")
            if snippets:
                parts.append("Web sources:\n" + "\n".join(snippets))
        else:
            ddg = ddgs_search(question)
            if ddg:
                snippets = []
                for h in ddg[:4]:
                    body = re.sub(r"\s+", " ", str(h.get("body", "")))[:400]
                    snippets.append(f"  - {h.get('title','')}: {body}")
                parts.append("Web sources (DuckDuckGo):\n" + "\n".join(snippets))

    if use_edgar:
        for cik in resolve_ciks(question):
            block = edgar_company_facts(cik)
            if block:
                parts.append(block)

    if not parts:
        return ""
    ctx = "\n\n".join(parts)
    if len(ctx) > MAX_CONTEXT_CHARS:
        ctx = ctx[:MAX_CONTEXT_CHARS] + " …[truncated]"
    return ctx


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--no-tavily", action="store_true")
    ap.add_argument("--no-edgar", action="store_true")
    args = ap.parse_args()

    print("Tickers:", extract_tickers(args.question), "| CIKs:", resolve_ciks(args.question))
    ctx = gather_context(args.question, use_tavily=not args.no_tavily, use_edgar=not args.no_edgar)
    print("\n----- CONTEXT (%d chars) -----\n%s" % (len(ctx), ctx or "(empty)"))
