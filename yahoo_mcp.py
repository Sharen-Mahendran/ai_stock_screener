from __future__ import annotations

import asyncio
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Iterable

import pandas as pd
import yfinance as yf


YAHOO_MCP_REPO = "https://github.com/Alex2Yang97/yahoo-finance-mcp"

FINANCIAL_TYPES = {
    "Annual income statement": "income_stmt",
    "Quarterly income statement": "quarterly_income_stmt",
    "Annual balance sheet": "balance_sheet",
    "Quarterly balance sheet": "quarterly_balance_sheet",
    "Annual cash flow": "cashflow",
    "Quarterly cash flow": "quarterly_cashflow",
}

HOLDER_TYPES = {
    "Major holders": "major_holders",
    "Institutional holders": "institutional_holders",
    "Mutual fund holders": "mutualfund_holders",
    "Insider transactions": "insider_transactions",
    "Insider purchases": "insider_purchases",
    "Insider roster holders": "insider_roster_holders",
}

RECOMMENDATION_TYPES = {
    "Recommendations": "recommendations",
    "Upgrades and downgrades": "upgrades_downgrades",
}


@dataclass(frozen=True)
class MCPResult:
    """Container for data returned by the MCP server or local fallback."""

    data: Any
    source: str
    error: str | None = None


def _safe_records_from_json(raw_text: str) -> list[dict[str, Any]]:
    """Convert Yahoo MCP JSON text into a list of row dictionaries for Streamlit."""
    parsed = json.loads(raw_text)
    if isinstance(parsed, list):
        return [row for row in parsed if isinstance(row, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    return [{"value": parsed}]


def _dataframe_from_yfinance_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Normalize a yfinance DataFrame into JSON-like records."""
    if frame is None or frame.empty:
        return []
    return frame.reset_index().to_dict(orient="records")


def _json_default(value: Any) -> Any:
    """Make pandas/numpy values serializable when data is displayed as JSON."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _extract_mcp_text(call_result: Any) -> str:
    """Read text content from an MCP call result without depending on exact SDK internals."""
    content = getattr(call_result, "content", None) or []
    text_parts = [getattr(item, "text", "") for item in content if getattr(item, "text", "")]
    return "\n".join(text_parts)


async def _call_mcp_tool_async(tool_name: str, arguments: dict[str, Any]) -> str:
    """Start the Yahoo MCP stdio server, call one tool, then close the session."""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as exc:
        raise RuntimeError("Install dependencies with `pip install -r requirements.txt` to enable MCP.") from exc

    command = os.getenv("YAHOO_MCP_COMMAND", "uvx")
    args = os.getenv(
        "YAHOO_MCP_ARGS",
        f"--from git+{YAHOO_MCP_REPO} yahoo-finance-mcp",
    ).split()

    server_params = StdioServerParameters(command=command, args=args)
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            return _extract_mcp_text(result)


def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> str:
    """Synchronous wrapper used by Streamlit cache functions."""
    return asyncio.run(_call_mcp_tool_async(tool_name, arguments))


def _fallback_history(ticker: str, period: str, interval: str) -> list[dict[str, Any]]:
    stock = yf.Ticker(ticker)
    history = stock.history(period=period, interval=interval).reset_index()
    return history.to_dict(orient="records")


def _fallback_stock_info(ticker: str) -> dict[str, Any]:
    return yf.Ticker(ticker).get_info()


def _fallback_news(ticker: str) -> str:
    news_items = yf.Ticker(ticker).news
    rows = []
    for item in news_items:
        content = item.get("content", {})
        if content.get("contentType") != "STORY":
            continue
        title = content.get("title", "")
        summary = content.get("summary", "")
        url = content.get("canonicalUrl", {}).get("url", "")
        rows.append(f"Title: {title}\nSummary: {summary}\nURL: {url}")
    return "\n\n".join(rows) if rows else f"No news found for {ticker}."


def _fallback_actions(ticker: str) -> list[dict[str, Any]]:
    return _dataframe_from_yfinance_frame(yf.Ticker(ticker).actions)


def _fallback_financial_statement(ticker: str, financial_type: str) -> list[dict[str, Any]]:
    stock = yf.Ticker(ticker)
    statement = getattr(stock, financial_type)
    if statement is None or statement.empty:
        return []

    # Match the MCP server's date-per-record shape so the UI can display both sources the same way.
    rows = []
    for column in statement.columns:
        row = {"date": column.strftime("%Y-%m-%d") if isinstance(column, pd.Timestamp) else str(column)}
        row.update({key: None if pd.isna(value) else value for key, value in statement[column].items()})
        rows.append(row)
    return rows


def _fallback_holder_info(ticker: str, holder_type: str) -> list[dict[str, Any]]:
    stock = yf.Ticker(ticker)
    frame = getattr(stock, holder_type)
    return _dataframe_from_yfinance_frame(frame)


def _fallback_option_expiration_dates(ticker: str) -> list[str]:
    return list(yf.Ticker(ticker).options)


def _fallback_option_chain(ticker: str, expiration_date: str, option_type: str) -> list[dict[str, Any]]:
    chain = yf.Ticker(ticker).option_chain(expiration_date)
    frame = chain.calls if option_type == "calls" else chain.puts
    return frame.to_dict(orient="records")


def _fallback_recommendations(ticker: str, recommendation_type: str, months_back: int) -> list[dict[str, Any]]:
    stock = yf.Ticker(ticker)
    if recommendation_type == "recommendations":
        return _dataframe_from_yfinance_frame(stock.recommendations)

    upgrades = stock.upgrades_downgrades.reset_index()
    if upgrades.empty or "GradeDate" not in upgrades.columns:
        return []
    cutoff_date = pd.Timestamp.now(tz=upgrades["GradeDate"].dt.tz) - pd.DateOffset(months=months_back)
    upgrades = upgrades[upgrades["GradeDate"] >= cutoff_date]
    upgrades = upgrades.sort_values("GradeDate", ascending=False)
    return upgrades.drop_duplicates(subset=["Firm"]).to_dict(orient="records")


def run_yahoo_tool(tool_name: str, arguments: dict[str, Any]) -> MCPResult:
    """Call the Yahoo MCP server first and fall back to yfinance if MCP is unavailable."""
    try:
        raw_text = call_mcp_tool(tool_name, arguments)
        if tool_name in {"get_yahoo_finance_news"}:
            return MCPResult(raw_text, "Yahoo Finance MCP")
        if tool_name == "get_option_expiration_dates":
            return MCPResult(json.loads(raw_text), "Yahoo Finance MCP")
        return MCPResult(_safe_records_from_json(raw_text), "Yahoo Finance MCP")
    except Exception as exc:
        try:
            fallback_data = run_yfinance_fallback(tool_name, arguments)
            return MCPResult(fallback_data, "local yfinance fallback", str(exc))
        except Exception as fallback_exc:
            error = f"MCP failed: {exc}. Fallback failed: {fallback_exc}"
            if tool_name == "get_yahoo_finance_news":
                return MCPResult("", "local yfinance fallback", error)
            return MCPResult([], "local yfinance fallback", error)


def run_yfinance_fallback(tool_name: str, arguments: dict[str, Any]) -> Any:
    """Local implementations mirror the Yahoo MCP tool map for reliable development."""
    ticker = arguments["ticker"]
    if tool_name == "get_historical_stock_prices":
        return _fallback_history(ticker, arguments.get("period", "1mo"), arguments.get("interval", "1d"))
    if tool_name == "get_stock_info":
        return _fallback_stock_info(ticker)
    if tool_name == "get_yahoo_finance_news":
        return _fallback_news(ticker)
    if tool_name == "get_stock_actions":
        return _fallback_actions(ticker)
    if tool_name == "get_financial_statement":
        return _fallback_financial_statement(ticker, arguments["financial_type"])
    if tool_name == "get_holder_info":
        return _fallback_holder_info(ticker, arguments["holder_type"])
    if tool_name == "get_option_expiration_dates":
        return _fallback_option_expiration_dates(ticker)
    if tool_name == "get_option_chain":
        return _fallback_option_chain(ticker, arguments["expiration_date"], arguments["option_type"])
    if tool_name == "get_recommendations":
        return _fallback_recommendations(ticker, arguments["recommendation_type"], arguments.get("months_back", 12))
    raise ValueError(f"Unsupported Yahoo tool: {tool_name}")


def top_price_movers(tickers: Iterable[str], period: str = "5d", top_n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the biggest gainers and losers using recent Yahoo historical prices."""
    rows = []
    for ticker in tickers:
        try:
            history = yf.Ticker(ticker).history(period=period, interval="1d")
            closes = history["Close"].dropna()
            if len(closes) < 2:
                continue
            start_price = float(closes.iloc[0])
            end_price = float(closes.iloc[-1])
            if start_price <= 0 or not all(math.isfinite(value) for value in [start_price, end_price]):
                continue
            rows.append(
                {
                    "Ticker": ticker,
                    "Start Price": start_price,
                    "Latest Price": end_price,
                    "Change %": ((end_price - start_price) / start_price) * 100,
                }
            )
        except Exception:
            continue

    movers = pd.DataFrame(rows)
    if movers.empty:
        return movers, movers
    gainers = movers.sort_values("Change %", ascending=False).head(top_n).reset_index(drop=True)
    losers = movers.sort_values("Change %", ascending=True).head(top_n).reset_index(drop=True)
    return gainers, losers


def as_display_frame(data: Any) -> pd.DataFrame:
    """Convert MCP or fallback data into a DataFrame when table display is possible."""
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, dict):
        return pd.DataFrame([data])
    if isinstance(data, list):
        if all(isinstance(item, dict) for item in data):
            return pd.DataFrame(data)
        return pd.DataFrame({"value": data})
    return pd.DataFrame()


def compact_stock_info(info: dict[str, Any]) -> pd.DataFrame:
    """Show the most useful stock info fields before the full JSON payload."""
    fields = {
        "symbol": "Symbol",
        "longName": "Name",
        "sector": "Sector",
        "industry": "Industry",
        "currentPrice": "Current Price",
        "marketCap": "Market Cap",
        "trailingPE": "Trailing P/E",
        "forwardPE": "Forward P/E",
        "dividendYield": "Dividend Yield",
        "fiftyTwoWeekLow": "52W Low",
        "fiftyTwoWeekHigh": "52W High",
        "recommendationKey": "Recommendation",
        "targetMeanPrice": "Target Mean Price",
    }
    rows = [{"Metric": label, "Value": info.get(key)} for key, label in fields.items() if info.get(key) is not None]
    return pd.DataFrame(rows)


def json_preview(data: Any) -> str:
    """Pretty-print nested Yahoo data for Streamlit code blocks."""
    return json.dumps(data, indent=2, default=_json_default)
