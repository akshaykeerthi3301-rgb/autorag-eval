"""Financial metric retrieval tool — read-only, offline mock dataset.

Real-money safety: this tool has no write path and no broker/exchange
connectivity. Swapping `_MOCK_FINANCIALS` for a live filings/market-data API
in `_run` does not change the Pydantic contract or the retry/error-boundary
behavior inherited from `Tool`.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.tools.base import Tool, ToolError

# ticker -> metric -> {fiscal_year: value}
_MOCK_FINANCIALS: dict[str, dict[str, dict[int, float]]] = {
    "AAPL": {
        "revenue_billion_usd": {2022: 394.3, 2023: 383.3, 2024: 391.0},
        "net_margin_pct": {2022: 25.3, 2023: 25.3, 2024: 26.4},
        "eps_usd": {2022: 6.11, 2023: 6.13, 2024: 6.75},
        "debt_to_equity": {2022: 1.95, 2023: 1.79, 2024: 1.64},
    },
    "MSFT": {
        "revenue_billion_usd": {2022: 198.3, 2023: 211.9, 2024: 245.1},
        "net_margin_pct": {2022: 36.7, 2023: 34.1, 2024: 36.0},
        "eps_usd": {2022: 9.65, 2023: 9.68, 2024: 11.80},
        "debt_to_equity": {2022: 0.42, 2023: 0.36, 2024: 0.31},
    },
    "TSLA": {
        "revenue_billion_usd": {2022: 81.5, 2023: 96.8, 2024: 97.7},
        "net_margin_pct": {2022: 15.4, 2023: 7.9, 2024: 6.5},
        "eps_usd": {2022: 3.62, 2023: 3.12, 2024: 2.04},
        "debt_to_equity": {2022: 0.11, 2023: 0.09, 2024: 0.08},
    },
    "NVDA": {
        "revenue_billion_usd": {2022: 26.9, 2023: 60.9, 2024: 130.5},
        "net_margin_pct": {2022: 16.2, 2023: 48.9, 2024: 55.7},
        "eps_usd": {2022: 0.44, 2023: 1.19, 2024: 2.94},
        "debt_to_equity": {2022: 0.41, 2023: 0.23, 2024: 0.13},
    },
}

SUPPORTED_TICKERS = tuple(_MOCK_FINANCIALS.keys())
SUPPORTED_METRICS = ("revenue_billion_usd", "net_margin_pct", "eps_usd", "debt_to_equity")


class FinancialDataInput(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)
    metric: str
    fiscal_years: list[int] = Field(default_factory=list)


class FinancialDataTool(Tool):
    name = "financial_data"
    input_model = FinancialDataInput

    def _run(self, validated_input: FinancialDataInput) -> dict:
        ticker = validated_input.ticker.upper()
        if ticker not in _MOCK_FINANCIALS:
            raise ToolError(
                f"no financial data for ticker '{ticker}'. "
                f"supported: {SUPPORTED_TICKERS}"
            )
        metric_data = _MOCK_FINANCIALS[ticker].get(validated_input.metric)
        if metric_data is None:
            raise ToolError(
                f"metric '{validated_input.metric}' not tracked for {ticker}. "
                f"supported: {SUPPORTED_METRICS}"
            )
        years = validated_input.fiscal_years or sorted(metric_data.keys())
        series = {y: metric_data[y] for y in years if y in metric_data}
        if not series:
            raise ToolError(f"no data for {ticker}/{validated_input.metric} in years {years}")
        return {"ticker": ticker, "metric": validated_input.metric, "series": series}

    def citations_for(self, validated_input: FinancialDataInput, data: dict) -> list[str]:
        return [f"mock-financial-db://{data['ticker']}/{data['metric']}"]
