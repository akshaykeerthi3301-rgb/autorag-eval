from src.tools.calculator import CalculatorTool
from src.tools.financial_data import FinancialDataTool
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
