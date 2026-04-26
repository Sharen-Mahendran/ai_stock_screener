from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from ai_stock_screener.screener import (
    ScreenConfig,
    fetch_quote_fields,
    get_nifty_500_symbols,
    get_nyse_symbols,
    normalize_custom_symbols,
    rank_results,
    technical_candidates,
)
from ai_stock_screener.yahoo_mcp import (
    FINANCIAL_TYPES,
    HOLDER_TYPES,
    RECOMMENDATION_TYPES,
    as_display_frame,
    compact_stock_info,
    json_preview,
    run_yahoo_tool,
    top_price_movers,
)


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def cached_universe(market: str) -> list[str]:
    if market == "Nifty 500":
        return get_nifty_500_symbols()
    return get_nyse_symbols()


@st.cache_data(ttl=5 * 60, show_spinner=False)
def cached_technical_candidates(tickers: tuple[str, ...], config: ScreenConfig) -> pd.DataFrame:
    return technical_candidates(list(tickers), config)


@st.cache_data(ttl=10 * 60, show_spinner=False)
def cached_pe_values(tickers: tuple[str, ...]) -> dict[str, dict[str, float | None]]:
    return fetch_quote_fields(tickers)


def format_results(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    shown = df[["ticker", "current_price", "pe", "volume_ratio", "rsi", "score"]].copy()
    shown.columns = ["Ticker", "Current Price", "P/E", "Volume Ratio", "RSI", "Score"]
    return shown


@st.cache_data(ttl=5 * 60, show_spinner=False)
def cached_price_movers(tickers: tuple[str, ...], period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return top_price_movers(tickers, period=period, top_n=10)


@st.cache_data(ttl=5 * 60, show_spinner=False)
def cached_yahoo_tool(tool_name: str, arguments: dict) -> object:
    return run_yahoo_tool(tool_name, arguments)


def render_data_result(title: str, result: object) -> None:
    """Render a Yahoo MCP result with source/error context for easy troubleshooting."""
    st.subheader(title)
    source = getattr(result, "source", "unknown")
    error = getattr(result, "error", None)
    data = getattr(result, "data", result)

    st.caption(f"Source: {source}")
    if error:
        st.warning(f"MCP unavailable, showing yfinance fallback data. Reason: {error}")

    frame = as_display_frame(data)
    if not frame.empty:
        st.dataframe(frame, hide_index=True, use_container_width=True)
    elif isinstance(data, str):
        st.write(data)
    else:
        st.info("No data returned.")


def render_screener() -> None:
    """Existing stock screener workflow."""
    with st.sidebar:
        st.header("Scan Settings")
        market = st.radio("Market", ["Nifty 500", "NYSE"], horizontal=True)
        use_custom = st.checkbox("Use custom tickers")
        custom_symbols = st.text_area(
            "Custom tickers",
            placeholder="RELIANCE,TCS,HDFCBANK or AAPL,IBM,KO",
            disabled=not use_custom,
        )
        max_tickers = st.slider("Max tickers per scan", 25, 500, 120, 25)
        top_n = st.slider("Top results", 5, 100, 25, 5)
        refresh_seconds = st.slider("UI refresh interval seconds", 60, 900, 300, 60)
        max_pe = st.number_input("Max P/E", min_value=1.0, max_value=100.0, value=20.0, step=1.0)
        min_volume_ratio = st.number_input("Min volume ratio", min_value=1.0, max_value=20.0, value=2.0, step=0.25)
        min_rsi = st.number_input("Min RSI", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
        run_scan = st.button("Run scan", type="primary", use_container_width=True)

    st.caption(
        "Data is delayed or near real-time depending on Yahoo Finance availability. "
        "Large scans are cached and throttled to reduce rate-limit pressure."
    )

    st.markdown(
        f"""
        <script>
          setTimeout(function() {{
            window.location.reload();
          }}, {refresh_seconds * 1000});
        </script>
        """,
        unsafe_allow_html=True,
    )

    if "scan_requested" not in st.session_state:
        st.session_state.scan_requested = False
    if run_scan:
        st.session_state.scan_requested = True

    if not st.session_state.scan_requested:
        st.info("Choose a market and click Run scan.")
        return

    config = ScreenConfig(
        market=market,
        max_tickers=max_tickers,
        min_volume_ratio=min_volume_ratio,
        max_pe=max_pe,
        min_rsi=min_rsi,
        top_n=top_n,
    )

    try:
        if use_custom:
            tickers = normalize_custom_symbols(custom_symbols, market)
        else:
            with st.spinner(f"Loading {market} universe..."):
                tickers = cached_universe(market)
    except Exception as exc:
        st.error(f"Could not load symbols: {exc}")
        return

    tickers = tickers[:max_tickers]

    summary_cols = st.columns(4)
    summary_cols[0].metric("Market", market)
    summary_cols[1].metric("Tickers scanned", len(tickers))
    summary_cols[2].metric("Refresh", f"{refresh_seconds}s")
    summary_cols[3].metric("Last run", datetime.now().strftime("%H:%M:%S"))

    if not tickers:
        st.warning("No tickers selected.")
        return

    try:
        with st.spinner("Fetching price and volume history in batch..."):
            candidates = cached_technical_candidates(tuple(tickers), config)

        if candidates.empty:
            st.warning("No stocks passed the RSI and volume spike filters.")
            return

        with st.spinner(f"Fetching P/E and quote price for {len(candidates)} technical candidates..."):
            quote_values = cached_pe_values(tuple(candidates["ticker"].tolist()))

        results = rank_results(candidates, quote_values, config)
    except Exception as exc:
        st.error(f"Screening failed: {exc}")
        return

    if results.empty:
        st.warning("No stocks passed all filters.")
    else:
        st.subheader("Ranked Results")
        st.dataframe(
            format_results(results),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Current Price": st.column_config.NumberColumn(format="%.2f"),
                "P/E": st.column_config.NumberColumn(format="%.2f"),
                "Volume Ratio": st.column_config.NumberColumn(format="%.2fx"),
                "RSI": st.column_config.NumberColumn(format="%.2f"),
                "Score": st.column_config.NumberColumn(format="%.3f"),
            },
        )

        csv = format_results(results).to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, "stock_screener_results.csv", "text/csv")


def render_yahoo_research() -> None:
    """Yahoo Finance MCP research panel covering the full tool map."""
    st.header("Yahoo Finance MCP Research")
    st.caption(
        "Uses the Alex2Yang97 Yahoo Finance MCP server first. "
        "If the MCP runtime is not installed or cannot start, the app falls back to local yfinance calls."
    )

    with st.sidebar:
        st.header("Yahoo Research")
        research_market = st.radio("Mover market", ["Nifty 500", "NYSE"], horizontal=True, key="research_market")
        mover_limit = st.slider("Mover scan size", 10, 200, 50, 10)
        mover_period = st.selectbox("Mover period", ["1d", "5d", "1mo", "3mo"], index=1)
        ticker = st.text_input("Ticker", value="AAPL", help="Examples: AAPL, MSFT, RELIANCE.NS").strip().upper()

    if not ticker:
        st.info("Enter a ticker to load Yahoo Finance MCP data.")
        return

    # Top movers are not a single upstream MCP tool, so this computes them from Yahoo price history.
    st.subheader("Top 10 Biggest Gains and Dips")
    try:
        mover_tickers = cached_universe(research_market)[:mover_limit]
        gainers, losers = cached_price_movers(tuple(mover_tickers), mover_period)
        gains_col, dips_col = st.columns(2)
        gains_col.markdown("**Top 10 gains**")
        gains_col.dataframe(gainers, hide_index=True, use_container_width=True)
        dips_col.markdown("**Top 10 dips**")
        dips_col.dataframe(losers, hide_index=True, use_container_width=True)
    except Exception as exc:
        st.error(f"Could not calculate top movers: {exc}")

    feature = st.selectbox(
        "Yahoo MCP data",
        [
            "Historical stock price",
            "Stock information",
            "Finance news",
            "Stock actions",
            "Financial statements",
            "Holder info",
            "Option expiration dates",
            "Option chain",
            "Stock recommendations",
        ],
    )

    if feature == "Historical stock price":
        period = st.selectbox("History period", ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"], index=2)
        interval = st.selectbox("History interval", ["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo", "3mo"], index=8)
        result = cached_yahoo_tool(
            "get_historical_stock_prices",
            {"ticker": ticker, "period": period, "interval": interval},
        )
        render_data_result("Historical stock price", result)

    elif feature == "Stock information":
        result = cached_yahoo_tool("get_stock_info", {"ticker": ticker})
        st.subheader("Stock information")
        st.caption(f"Source: {result.source}")
        if result.error:
            st.warning(f"MCP unavailable, showing yfinance fallback data. Reason: {result.error}")
        if isinstance(result.data, dict):
            compact = compact_stock_info(result.data)
            if not compact.empty:
                st.dataframe(compact, hide_index=True, use_container_width=True)
            with st.expander("Full stock info JSON"):
                st.code(json_preview(result.data), language="json")
        else:
            render_data_result("Stock information", result)

    elif feature == "Finance news":
        result = cached_yahoo_tool("get_yahoo_finance_news", {"ticker": ticker})
        st.subheader("Finance news")
        st.caption(f"Source: {result.source}")
        if result.error:
            st.warning(f"MCP unavailable, showing yfinance fallback data. Reason: {result.error}")
        st.write(result.data)

    elif feature == "Stock actions":
        result = cached_yahoo_tool("get_stock_actions", {"ticker": ticker})
        render_data_result("Stock actions: dividends and splits", result)

    elif feature == "Financial statements":
        financial_label = st.selectbox("Financial statement", list(FINANCIAL_TYPES))
        result = cached_yahoo_tool(
            "get_financial_statement",
            {"ticker": ticker, "financial_type": FINANCIAL_TYPES[financial_label]},
        )
        render_data_result(financial_label, result)

    elif feature == "Holder info":
        holder_label = st.selectbox("Holder type", list(HOLDER_TYPES))
        result = cached_yahoo_tool(
            "get_holder_info",
            {"ticker": ticker, "holder_type": HOLDER_TYPES[holder_label]},
        )
        render_data_result(holder_label, result)

    elif feature == "Option expiration dates":
        expiration_result = cached_yahoo_tool("get_option_expiration_dates", {"ticker": ticker})
        expirations = expiration_result.data if isinstance(expiration_result.data, list) else []
        st.subheader("Option expiration dates")
        st.caption(f"Source: {expiration_result.source}")
        if expiration_result.error:
            st.warning(f"MCP unavailable, showing yfinance fallback data. Reason: {expiration_result.error}")
        st.write(expirations if expirations else "No option expiration dates returned.")

    elif feature == "Option chain":
        expiration_result = cached_yahoo_tool("get_option_expiration_dates", {"ticker": ticker})
        expirations = expiration_result.data if isinstance(expiration_result.data, list) else []
        if expirations:
            expiration_date = st.selectbox("Expiration date", expirations)
            option_type = st.radio("Option type", ["calls", "puts"], horizontal=True)
            chain_result = cached_yahoo_tool(
                "get_option_chain",
                {"ticker": ticker, "expiration_date": expiration_date, "option_type": option_type},
            )
            render_data_result(f"Option chain: {option_type}", chain_result)
        else:
            st.info("No option expiration dates returned, so an option chain cannot be loaded.")

    elif feature == "Stock recommendations":
        recommendation_label = st.selectbox("Recommendation type", list(RECOMMENDATION_TYPES))
        months_back = st.slider("Months back", 1, 36, 12)
        result = cached_yahoo_tool(
            "get_recommendations",
            {
                "ticker": ticker,
                "recommendation_type": RECOMMENDATION_TYPES[recommendation_label],
                "months_back": months_back,
            },
        )
        render_data_result(recommendation_label, result)


def main() -> None:
    st.set_page_config(page_title="NSE / NYSE Stock Screener", layout="wide")
    st.title("NSE / NYSE Stock Screener")

    with st.sidebar:
        view = st.radio("View", ["Scanner", "Yahoo MCP Research"])

    if view == "Scanner":
        render_screener()
    else:
        render_yahoo_research()


if __name__ == "__main__":
    main()
