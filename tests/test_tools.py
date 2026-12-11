import json
from unittest.mock import patch

import pytest

from src.tools.base import ToolError
from src.tools.calculator import CalculatorTool
from src.tools.financial_data import FinancialDataInput, FinancialDataTool, _extract_da_series
from src.tools.web_search import WebSearchTool


def test_web_search_matches_known_ticker():
    result = WebSearchTool()({"query": "Apple risk factors", "max_results": 2})
    assert result.success
    assert result.data["results"]
    assert result.citations


def test_web_search_falls_back_to_default_corpus():
    result = WebSearchTool()({"query": "completely unrelated gibberish xyz", "max_results": 1})
    assert result.success
    assert "no indexed source" in result.data["results"][0]["snippet"].lower()


def test_web_search_rejects_empty_query():
    result = WebSearchTool()({"query": "", "max_results": 1})
    assert not result.success
    assert "validation failed" in result.error


def test_financial_data_known_ticker_and_metric():
    result = FinancialDataTool()({"ticker": "aapl", "metric": "revenue_billion_usd", "fiscal_years": [2024]})
    assert result.success
    assert result.data["series"] == {2024: 391.0}
    assert result.citations


def test_financial_data_unknown_ticker_fails_gracefully():
    result = FinancialDataTool()({"ticker": "ZZZZ", "metric": "revenue_billion_usd"})
    assert not result.success
    assert "no financial data" in result.error.lower()


def test_financial_data_unknown_metric_fails_gracefully():
    result = FinancialDataTool()({"ticker": "AAPL", "metric": "sentiment_score"})
    assert not result.success
    assert "not tracked" in result.error.lower()


def test_calculator_basic_arithmetic():
    result = CalculatorTool()({"expression": "((391.0 - 394.3) / 394.3) * 100"})
    assert result.success
    assert round(result.data["result"], 2) == round(((391.0 - 394.3) / 394.3) * 100, 2)


def test_calculator_rejects_unsafe_expression():
    result = CalculatorTool()({"expression": "__import__('os').system('echo pwned')"})
    assert not result.success


def test_calculator_rejects_division_by_zero():
    result = CalculatorTool()({"expression": "1 / 0"})
    assert not result.success


# --- EBITDA (Part B) ---

def test_ebitda_mock_mode():
    result = FinancialDataTool()({"ticker": "AAPL", "metric": "ebitda_billion_usd", "fiscal_years": [2024]})
    assert result.success
    assert result.data["series"] == {2024: 134.7}


def _fake_facts(concepts: dict[str, list[dict]]) -> dict:
    """A minimal fixture shaped like SEC's real companyfacts response."""
    return {"facts": {"us-gaap": {name: {"units": {"USD": entries}} for name, entries in concepts.items()}}}


def test_extract_da_series_combined_tag():
    """AAPL/NVDA-shaped filers: one tag carries the full D&A figure."""
    facts = _fake_facts(
        {
            "DepreciationDepletionAndAmortization": [
                {"form": "10-K", "start": "2023-10-01", "end": "2024-09-28", "val": 11_445_000_000},
            ],
        }
    )
    da, approximated = _extract_da_series(facts, [2024])
    assert da == {2024: 11_445_000_000}
    assert approximated == []


def test_extract_da_series_split_tags_summed():
    """MSFT-shaped filers: no combined tag ever exists, must sum the two halves."""
    facts = _fake_facts(
        {
            "Depreciation": [{"form": "10-K", "start": "2023-07-01", "end": "2024-06-30", "val": 15_000_000_000}],
            "AmortizationOfIntangibleAssets": [
                {"form": "10-K", "start": "2023-07-01", "end": "2024-06-30", "val": 5_000_000_000}
            ],
        }
    )
    da, approximated = _extract_da_series(facts, [2024])
    assert da == {2024: 20_000_000_000}
    assert approximated == []


def test_extract_da_series_depreciation_only_is_flagged_approximated():
    """TSLA-shaped filers: only Depreciation has annual coverage — usable, but must be labeled partial."""
    facts = _fake_facts(
        {"Depreciation": [{"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "val": 4_667_000_000}]}
    )
    da, approximated = _extract_da_series(facts, [2023])
    assert da == {2023: 4_667_000_000}
    assert approximated == [2023]


def test_ebitda_sec_edgar_combines_operating_income_and_da():
    facts = _fake_facts(
        {
            "OperatingIncomeLoss": [
                {"form": "10-K", "start": "2023-10-01", "end": "2024-09-28", "val": 123_000_000_000}
            ],
            "DepreciationDepletionAndAmortization": [
                {"form": "10-K", "start": "2023-10-01", "end": "2024-09-28", "val": 11_000_000_000}
            ],
        }
    )
    with patch("src.tools.financial_data._sec_get_json", return_value=facts):
        result = FinancialDataTool()._run_sec_edgar(
            FinancialDataInput(ticker="AAPL", metric="ebitda_billion_usd", fiscal_years=[2024]), cik=320193
        )
    assert result["series"] == {2024: 134.0}
    assert "approximated_years" not in result


def test_ebitda_not_available_internationally():
    with pytest.raises(ToolError):
        FinancialDataTool()._run_international(
            FinancialDataInput(ticker="RELIANCE.NS", metric="ebitda_billion_usd")
        )


# --- International tickers via Yahoo Finance (Part A) ---

class _FakeYahooResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_run_international_yahoo_success():
    payload = json.dumps(
        {
            "quoteSummary": {
                "result": [
                    {
                        "financialData": {
                            "totalRevenue": {"raw": 2_200_493_096_960},
                            "profitMargins": {"raw": 0.1314},
                            "debtToEquity": {"raw": 100.415},
                        },
                        "defaultKeyStatistics": {"trailingEps": {"raw": 34.5}},
                    }
                ]
            }
        }
    ).encode("utf-8")

    class _FakeOpener:
        def open(self, req, timeout=10):
            return _FakeYahooResponse(payload)

    with patch("src.tools.financial_data._yahoo_get_crumb", return_value=("fake-crumb", object())), patch(
        "src.tools.financial_data._yahoo_opener", return_value=_FakeOpener()
    ):
        result = FinancialDataTool()._run_international(
            FinancialDataInput(ticker="BHARTIARTL.NS", metric="revenue_billion_usd")
        )

    assert result["source"] == "yahoo_unofficial"
    assert result["period"] == "ttm"
    assert list(result["series"].values()) == [round(2_200_493_096_960 / 1e9, 2)]


def test_run_international_debt_to_equity_carries_distinct_definition():
    payload = json.dumps(
        {"quoteSummary": {"result": [{"financialData": {"debtToEquity": {"raw": 78.445}}}]}}
    ).encode("utf-8")

    class _FakeOpener:
        def open(self, req, timeout=10):
            return _FakeYahooResponse(payload)

    with patch("src.tools.financial_data._yahoo_get_crumb", return_value=("fake-crumb", object())), patch(
        "src.tools.financial_data._yahoo_opener", return_value=_FakeOpener()
    ):
        result = FinancialDataTool()._run_international(
            FinancialDataInput(ticker="AAPL.MOCK", metric="debt_to_equity")
        )

    assert "definition" in result  # must never be silently compared to the SEC-path ratio
    assert list(result["series"].values()) == [0.78]


# --- Real web search via Tavily (Part C) ---

def test_tavily_missing_key_fails_gracefully():
    from src.config import settings

    original = settings.tavily_api_key
    try:
        # settings is a frozen dataclass — patch via object.__setattr__ for the duration of the test
        object.__setattr__(settings, "tavily_api_key", None)
        object.__setattr__(settings, "web_search_source", "tavily")
        result = WebSearchTool()({"query": "Bharti Airtel business risks"})
        assert not result.success
        assert "TAVILY_API_KEY" in result.error
    finally:
        object.__setattr__(settings, "tavily_api_key", original)
        object.__setattr__(settings, "web_search_source", "mock")


def test_tavily_maps_results_into_common_shape():
    from src.config import settings

    payload = json.dumps(
        {"results": [{"title": "Bharti Airtel Risk Factors", "content": "Regulatory and forex risk.", "url": "https://example.com/a"}]}
    ).encode("utf-8")

    class _FakeResp:
        def read(self):
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    object.__setattr__(settings, "tavily_api_key", "fake-key")
    object.__setattr__(settings, "web_search_source", "tavily")
    try:
        with patch("src.tools.web_search.urllib.request.urlopen", return_value=_FakeResp()):
            result = WebSearchTool()({"query": "Bharti Airtel business risks"})
    finally:
        object.__setattr__(settings, "tavily_api_key", None)
        object.__setattr__(settings, "web_search_source", "mock")

    assert result.success
    assert result.data["results"][0]["snippet"] == "Regulatory and forex risk."
    assert result.citations == ["https://example.com/a"]
