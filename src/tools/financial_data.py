"""Financial metric retrieval tool — mock dataset by default, real SEC EDGAR
data when `AUTORAG_DATA_SOURCE=sec_edgar`.

Real-money safety: this tool has no write path and no broker/exchange
connectivity, in either mode.

Why two modes instead of just switching to real data: mock mode's whole
point is zero network access — `pytest`, the golden suite, and CI all rely
on it being fast and deterministic with no external dependency. SEC EDGAR's
XBRL "company facts" API (https://data.sec.gov/api/xbrl/companyfacts/) is
free and keyless, but it's still a live network call with real-world data
that changes over time — not something a regression suite should depend on
by default. `AUTORAG_DATA_SOURCE` picks between them explicitly; nothing
implicit.
"""
from __future__ import annotations

import http.cookiejar
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from src.config import settings
from src.tools.base import Tool, ToolError

logger = logging.getLogger("autorag.tools.financial_data")

# ticker -> metric -> {fiscal_year: value}
# ebitda_billion_usd values are OperatingIncomeLoss + D&A computed from real
# SEC filings for AAPL/MSFT/TSLA (the three tickers whose mock fiscal-year
# labels line up with SEC's real calendar-year-derived periods). NVDA's mock
# revenue/margin here were never grounded in real SEC period labels to begin
# with (a pre-existing quirk, out of scope to fix) — its EBITDA is a stylized
# estimate consistent with NVDA's *own* mock revenue/margin narrative, not
# tied to any specific real filing.
_MOCK_FINANCIALS: dict[str, dict[str, dict[int, float]]] = {
    "AAPL": {
        "revenue_billion_usd": {2022: 394.3, 2023: 383.3, 2024: 391.0},
        "net_margin_pct": {2022: 25.3, 2023: 25.3, 2024: 26.4},
        "eps_usd": {2022: 6.11, 2023: 6.13, 2024: 6.75},
        "debt_to_equity": {2022: 1.95, 2023: 1.79, 2024: 1.64},
        "ebitda_billion_usd": {2022: 130.5, 2023: 125.8, 2024: 134.7},
    },
    "MSFT": {
        "revenue_billion_usd": {2022: 198.3, 2023: 211.9, 2024: 245.1},
        "net_margin_pct": {2022: 36.7, 2023: 34.1, 2024: 36.0},
        "eps_usd": {2022: 9.65, 2023: 9.68, 2024: 11.80},
        "debt_to_equity": {2022: 0.42, 2023: 0.36, 2024: 0.31},
        "ebitda_billion_usd": {2022: 98.0, 2023: 102.0, 2024: 129.4},
    },
    "TSLA": {
        "revenue_billion_usd": {2022: 81.5, 2023: 96.8, 2024: 97.7},
        "net_margin_pct": {2022: 15.4, 2023: 7.9, 2024: 6.5},
        "eps_usd": {2022: 3.62, 2023: 3.12, 2024: 2.04},
        "debt_to_equity": {2022: 0.11, 2023: 0.09, 2024: 0.08},
        "ebitda_billion_usd": {2022: 16.1, 2023: 12.2, 2024: 11.2},
    },
    "NVDA": {
        "revenue_billion_usd": {2022: 26.9, 2023: 60.9, 2024: 130.5},
        "net_margin_pct": {2022: 16.2, 2023: 48.9, 2024: 55.7},
        "eps_usd": {2022: 0.44, 2023: 1.19, 2024: 2.94},
        "debt_to_equity": {2022: 0.41, 2023: 0.23, 2024: 0.13},
        "ebitda_billion_usd": {2022: 10.2, 2023: 32.5, 2024: 81.0},
    },
}

SUPPORTED_TICKERS = tuple(_MOCK_FINANCIALS.keys())  # the mock dataset's universe only
SUPPORTED_METRICS = ("revenue_billion_usd", "net_margin_pct", "eps_usd", "debt_to_equity", "ebitda_billion_usd")

# --- SEC EDGAR (real data) ---
# Fair-access policy requires a descriptive User-Agent identifying the
# requester: https://www.sec.gov/os/webmaster-faq#developers
_SEC_USER_AGENT = "AutoRAG-Eval akshaykeerthi3301@gmail.com"
_SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "outputs" / "cache"
_TICKERS_CACHE_PATH = _CACHE_DIR / "sec_company_tickers.json"
_TICKERS_CACHE_TTL_SECONDS = 7 * 24 * 3600  # the ticker->CIK map barely changes; a week is safe

# Companies report the same concept under different GAAP tags — try each in order.
_REVENUE_CONCEPTS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"]
_NET_INCOME_CONCEPTS = ["NetIncomeLoss"]
_EPS_CONCEPTS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]
_LIABILITIES_CONCEPTS = ["Liabilities"]
_EQUITY_CONCEPTS = ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]

# EBITDA has no XBRL tag of its own (it's a non-GAAP metric) — it's always
# computed as OperatingIncomeLoss + D&A. D&A tagging shape genuinely varies
# by filer (verified live against real companyfacts): AAPL/NVDA report one
# combined tag; MSFT *only* ever reports split Depreciation +
# AmortizationOfIntangibleAssets tags, never combined; TSLA's combined tags
# exist but carry no annual entries, and its AmortizationOfIntangibleAssets
# is only reported for one old fiscal year. See `_extract_da_series`.
_OPERATING_INCOME_CONCEPTS = ["OperatingIncomeLoss"]
_DA_COMBINED_CONCEPTS = [
    "DepreciationDepletionAndAmortization",
    "DepreciationAmortizationAndAccretionNet",
    "DepreciationAndAmortization",
]
_DEPRECIATION_ONLY_CONCEPTS = ["Depreciation"]
_AMORTIZATION_ONLY_CONCEPTS = ["AmortizationOfIntangibleAssets"]

# --- International tickers (Yahoo Finance, unofficial API) ---
# UNOFFICIAL and undocumented — no published rate limits or ToS guarantee,
# known in the wider developer community (e.g. the `yfinance` library) to
# break or get blocked without notice. Opt-in only
# (AUTORAG_INTERNATIONAL_DATA_SOURCE=yahoo_unofficial), tried only when a
# ticker has no SEC EDGAR CIK — i.e. not a US filer, like NSE/BSE-listed
# Bharti Airtel. Only gives a trailing-twelve-month snapshot, never a
# specific fiscal year (verified live: per-year historical statements for
# Indian tickers came back empty of everything except revenue/net income).
_YAHOO_USER_AGENT = "Mozilla/5.0 (compatible; AutoRAG-Eval/1.0)"
_YAHOO_COOKIE_SEED_URL = "https://fc.yahoo.com"
_YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
_YAHOO_CRUMB_URL = "https://query1.finance.yahoo.com/v1/test/getcrumb"
_YAHOO_QUOTE_SUMMARY_URL = "https://query1.finance.yahoo.com/v10/finance/quoteSummary/{symbol}"
_YAHOO_CRUMB_TTL_SECONDS = 15 * 60  # cookies/crumb expire faster than SEC's week-long ticker cache

# metric -> (module, field). Raw values are Yahoo's own units — converted below.
_YAHOO_METRIC_MAP: dict[str, tuple[str, str]] = {
    "revenue_billion_usd": ("financialData", "totalRevenue"),
    "net_margin_pct": ("financialData", "profitMargins"),
    "eps_usd": ("defaultKeyStatistics", "trailingEps"),
    "debt_to_equity": ("financialData", "debtToEquity"),
}

_yahoo_crumb_cache: dict = {}


def _sec_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": _SEC_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ToolError(f"SEC EDGAR request failed ({exc.code}): {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ToolError(f"SEC EDGAR request failed: {exc}") from exc


def _load_ticker_to_cik() -> dict[str, int]:
    if _TICKERS_CACHE_PATH.exists() and (time.time() - _TICKERS_CACHE_PATH.stat().st_mtime) < _TICKERS_CACHE_TTL_SECONDS:
        raw = json.loads(_TICKERS_CACHE_PATH.read_text())
    else:
        raw = _sec_get_json(_SEC_TICKERS_URL)
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _TICKERS_CACHE_PATH.write_text(json.dumps(raw))
        except OSError as exc:  # noqa: BLE001 - caching is an optimization, not a requirement
            logger.warning("sec_ticker_cache_write_failed error=%s", exc)
    return {entry["ticker"].upper(): entry["cik_str"] for entry in raw.values()}


def _period_year(entry: dict) -> int | None:
    """The real calendar year an XBRL fact's period ends in.

    Deliberately NOT `entry["fy"]` — that field labels the *filing's* fiscal
    year and stays constant even for prior-year comparative figures embedded
    in the same 10-K (a FY2024 10-K reports both FY2024 and FY2023 revenue,
    both tagged fy=2024). The period's own `end` date (and `start`, for
    duration facts like revenue) is the only reliable signal.
    """
    end = entry.get("end")
    if not end:
        return None
    try:
        end_date = date.fromisoformat(end)
    except ValueError:
        return None
    start = entry.get("start")
    if start:  # a duration fact (revenue, net income, EPS) — require ~annual span
        try:
            start_date = date.fromisoformat(start)
        except ValueError:
            return None
        if not (350 <= (end_date - start_date).days <= 380):
            return None  # a quarterly/partial-period entry, not annual
    # else: an instant fact (balance-sheet items like Liabilities) — no span to check
    return end_date.year


def _extract_annual_series(facts: dict, concepts: list[str], fiscal_years: list[int]) -> dict[int, float]:
    """Pull one GAAP concept's annual (10-K, full-year) values by the year its period ends in.

    Tries each candidate concept in order (companies switch XBRL tags over
    time — e.g. Apple's revenue moved from `Revenues` to
    `RevenueFromContractWithCustomerExcludingAssessedTax` around 2019) and
    only commits to one once it actually covers the *requested* years —
    otherwise an older, now-stale concept that happens to exist would shadow
    a better one further down the list without ever producing usable data.
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for concept in concepts:
        node = us_gaap.get(concept)
        if not node:
            continue
        units = node.get("units", {})
        entries = next(iter(units.values()), []) if units else []
        by_year: dict[int, float] = {}
        for entry in entries:
            if entry.get("form") != "10-K":
                continue
            year = _period_year(entry)
            if year is None:
                continue
            by_year[year] = entry["val"]  # later entries in the list overwrite (restatements win)
        result = {y: by_year[y] for y in fiscal_years if y in by_year} if fiscal_years else by_year
        if result:
            return result
    return {}


def _extract_da_series(facts: dict, fiscal_years: list[int]) -> tuple[dict[int, float], list[int]]:
    """D&A (depreciation & amortization) by year, for EBITDA. Returns
    (series, approximated_years) — approximated_years lists any year filled
    from depreciation alone (no amortization tag available for that year),
    an honest, labeled lower-confidence figure rather than one
    indistinguishable from a fully-reconciled year.
    """
    combined = _extract_annual_series(facts, _DA_COMBINED_CONCEPTS, fiscal_years)
    depreciation = _extract_annual_series(facts, _DEPRECIATION_ONLY_CONCEPTS, [])
    amortization = _extract_annual_series(facts, _AMORTIZATION_ONLY_CONCEPTS, [])

    result = dict(combined)
    approximated_years: list[int] = []
    candidate_years = fiscal_years if fiscal_years else sorted(set(depreciation) | set(amortization))
    for year in candidate_years:
        if year in result:
            continue
        dep, amort = depreciation.get(year), amortization.get(year)
        if dep is not None and amort is not None:
            result[year] = dep + amort
        elif dep is not None:
            result[year] = dep
            approximated_years.append(year)

    if fiscal_years:
        result = {y: result[y] for y in fiscal_years if y in result}
    return result, sorted(approximated_years)


def _yahoo_opener(cookie_jar: http.cookiejar.CookieJar):
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))


def _yahoo_get_crumb() -> tuple[str, http.cookiejar.CookieJar]:
    """The crumb endpoint 401s ("Invalid Cookie") without a session cookie
    first — it validates an existing cookie, it doesn't set one. Confirmed
    live: a bare request to /v1/test/getcrumb fails; visiting fc.yahoo.com
    first seeds one. That seed request itself returns 404 ("Not Found on
    Accelerator") — also confirmed live — but still sets the needed cookie
    via Set-Cookie on the way to that 404, so the 404 is expected and must
    be swallowed, not treated as fatal; only the crumb request's own
    failure actually matters.
    """
    cached = _yahoo_crumb_cache
    if cached and (time.time() - cached.get("fetched_at", 0)) < _YAHOO_CRUMB_TTL_SECONDS:
        return cached["crumb"], cached["cookie_jar"]
    jar = http.cookiejar.CookieJar()
    opener = _yahoo_opener(jar)
    try:
        seed_req = urllib.request.Request(_YAHOO_COOKIE_SEED_URL, headers={"User-Agent": _YAHOO_USER_AGENT})
        opener.open(seed_req, timeout=10).close()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        pass  # expected — the seed endpoint 404s but still sets the cookie we need
    try:
        crumb_req = urllib.request.Request(_YAHOO_CRUMB_URL, headers={"User-Agent": _YAHOO_USER_AGENT})
        with opener.open(crumb_req, timeout=10) as resp:
            crumb = resp.read().decode("utf-8").strip()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ToolError(f"Yahoo Finance crumb request failed: {exc}") from exc
    _yahoo_crumb_cache.clear()
    _yahoo_crumb_cache.update(crumb=crumb, cookie_jar=jar, fetched_at=time.time())
    return crumb, jar


def _yahoo_resolve_symbol(query: str) -> str | None:
    url = f"{_YAHOO_SEARCH_URL}?{urllib.parse.urlencode({'q': query})}"
    req = urllib.request.Request(url, headers={"User-Agent": _YAHOO_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ToolError(f"Yahoo Finance symbol search failed: {exc}") from exc
    for quote in data.get("quotes", []):
        if quote.get("quoteType") == "EQUITY":
            return quote.get("symbol")
    return None


class FinancialDataInput(BaseModel):
    ticker: str = Field(min_length=1, max_length=20)  # 20: room for exchange-suffixed intl tickers (BHARTIARTL.NS)
    metric: str
    fiscal_years: list[int] = Field(default_factory=list)


class FinancialDataTool(Tool):
    name = "financial_data"
    input_model = FinancialDataInput

    def _run(self, validated_input: FinancialDataInput) -> dict:
        if settings.data_source != "sec_edgar":
            return self._run_mock(validated_input)
        cik = _load_ticker_to_cik().get(validated_input.ticker.upper())
        if cik is not None:
            return self._run_sec_edgar(validated_input, cik)
        if settings.international_data_source == "yahoo_unofficial":
            return self._run_international(validated_input)
        raise ToolError(f"no SEC EDGAR record for ticker '{validated_input.ticker.upper()}'")

    def citations_for(self, validated_input: FinancialDataInput, data: dict) -> list[str]:
        if data.get("source") == "yahoo_unofficial":
            return [f"https://finance.yahoo.com/quote/{data.get('symbol', data['ticker'])}"]
        if settings.data_source == "sec_edgar" and "cik" in data:
            return [f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={data['cik']}&type=10-K"]
        return [f"mock-financial-db://{data['ticker']}/{data['metric']}"]

    # --- mock path (default, offline, deterministic) ---

    def _run_mock(self, validated_input: FinancialDataInput) -> dict:
        ticker = validated_input.ticker.upper()
        if ticker not in _MOCK_FINANCIALS:
            raise ToolError(f"no financial data for ticker '{ticker}'. supported: {SUPPORTED_TICKERS}")
        metric_data = _MOCK_FINANCIALS[ticker].get(validated_input.metric)
        if metric_data is None:
            raise ToolError(
                f"metric '{validated_input.metric}' not tracked for {ticker}. supported: {SUPPORTED_METRICS}"
            )
        years = validated_input.fiscal_years or sorted(metric_data.keys())
        series = {y: metric_data[y] for y in years if y in metric_data}
        if not series:
            raise ToolError(f"no data for {ticker}/{validated_input.metric} in years {years}")
        return {"ticker": ticker, "metric": validated_input.metric, "series": series, "source": "mock"}

    # --- real path (SEC EDGAR XBRL, free, keyless, live network) ---

    def _run_sec_edgar(self, validated_input: FinancialDataInput, cik: int) -> dict:
        if validated_input.metric not in SUPPORTED_METRICS:
            raise ToolError(f"metric '{validated_input.metric}' not supported. supported: {SUPPORTED_METRICS}")

        ticker = validated_input.ticker.upper()
        facts = _sec_get_json(_SEC_FACTS_URL.format(cik=cik))
        years = validated_input.fiscal_years
        approximated_years: list[int] = []

        if validated_input.metric == "revenue_billion_usd":
            raw = _extract_annual_series(facts, _REVENUE_CONCEPTS, years)
            series = {y: round(v / 1e9, 2) for y, v in raw.items()}
        elif validated_input.metric == "eps_usd":
            series = _extract_annual_series(facts, _EPS_CONCEPTS, years)
        elif validated_input.metric == "net_margin_pct":
            net_income = _extract_annual_series(facts, _NET_INCOME_CONCEPTS, years)
            revenue = _extract_annual_series(facts, _REVENUE_CONCEPTS, years)
            series = {
                y: round(net_income[y] / revenue[y] * 100, 2)
                for y in net_income
                if y in revenue and revenue[y]
            }
        elif validated_input.metric == "ebitda_billion_usd":
            operating_income = _extract_annual_series(facts, _OPERATING_INCOME_CONCEPTS, years)
            da, approximated_years = _extract_da_series(facts, years)
            series = {
                y: round((operating_income[y] + da[y]) / 1e9, 2)
                for y in operating_income
                if y in da
            }
        else:  # debt_to_equity
            liabilities = _extract_annual_series(facts, _LIABILITIES_CONCEPTS, years)
            equity = _extract_annual_series(facts, _EQUITY_CONCEPTS, years)
            series = {
                y: round(liabilities[y] / equity[y], 2)
                for y in liabilities
                if y in equity and equity[y]
            }

        if not series:
            raise ToolError(
                f"SEC EDGAR has no {validated_input.metric} data for {ticker} in years {years or 'any'}"
            )
        data = {
            "ticker": ticker,
            "metric": validated_input.metric,
            "series": series,
            "cik": cik,
            "source": "sec_edgar",
        }
        if approximated_years:
            data["approximated_years"] = [y for y in approximated_years if y in series]
        return data

    # --- international path (Yahoo Finance, unofficial, opt-in, TTM only) ---

    def _run_international(self, validated_input: FinancialDataInput) -> dict:
        if validated_input.metric not in SUPPORTED_METRICS:
            raise ToolError(f"metric '{validated_input.metric}' not supported. supported: {SUPPORTED_METRICS}")
        if validated_input.metric == "ebitda_billion_usd":
            raise ToolError(
                "ebitda_billion_usd is only available for SEC EDGAR (US-filer) tickers — Yahoo's "
                "self-reported EBITDA does not reconcile with the SEC-derived figure (verified: "
                "~16% divergent for the same company) and is deliberately not exposed here"
            )

        ticker = validated_input.ticker
        symbol = ticker if "." in ticker else _yahoo_resolve_symbol(ticker)
        if not symbol:
            raise ToolError(f"could not resolve ticker '{ticker}' via Yahoo Finance")

        field_group, field_name = _YAHOO_METRIC_MAP[validated_input.metric]
        crumb, jar = _yahoo_get_crumb()
        query = urllib.parse.urlencode({"modules": "financialData,defaultKeyStatistics", "crumb": crumb})
        url = f"{_YAHOO_QUOTE_SUMMARY_URL.format(symbol=symbol)}?{query}"
        req = urllib.request.Request(url, headers={"User-Agent": _YAHOO_USER_AGENT})
        try:
            with _yahoo_opener(jar).open(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                _yahoo_crumb_cache.clear()  # crumb/cookies expired — next call re-fetches
            raise ToolError(f"Yahoo Finance request failed ({exc.code}) for '{symbol}'") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ToolError(f"Yahoo Finance request failed: {exc}") from exc

        try:
            result = payload["quoteSummary"]["result"][0]
            raw_value = result[field_group][field_name]["raw"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ToolError(f"Yahoo Finance has no {validated_input.metric} data for '{symbol}'") from exc

        # Yahoo reports in the filer's own reporting currency and never
        # converts — an NSE-listed company's "totalRevenue" is in INR, not
        # USD, despite this system's metric being named revenue_billion_usd.
        # Surface the real currency rather than silently mislabeling it.
        currency = result.get("financialData", {}).get("financialCurrency", "USD")
        monetary = validated_input.metric in ("revenue_billion_usd", "eps_usd")

        if validated_input.metric == "revenue_billion_usd":
            value = round(raw_value / 1e9, 2)
        elif validated_input.metric == "net_margin_pct":
            value = round(raw_value * 100, 2)
        elif validated_input.metric == "debt_to_equity":
            value = round(raw_value / 100, 2)
        else:  # eps_usd
            value = round(raw_value, 2)

        note = "trailing-twelve-month figure as of today, not a specific fiscal year"
        if monetary and currency != "USD":
            note += f"; reported in {currency}, NOT USD — Yahoo does not convert currencies"

        data = {
            "ticker": ticker.upper(),
            "metric": validated_input.metric,
            "series": {date.today().year: value},
            "source": "yahoo_unofficial",
            "period": "ttm",
            "note": note,
            "symbol": symbol,
        }
        if monetary:
            data["currency"] = currency
        if validated_input.metric == "debt_to_equity":
            data["definition"] = (
                "interest-bearing debt ÷ equity (Yahoo's definition — differs from the SEC "
                "path's total-liabilities ÷ equity definition; not directly comparable)"
            )
        return data
