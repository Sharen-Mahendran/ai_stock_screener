from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from screener import (
    ScreenConfig,
    fetch_quote_fields,
    get_nifty_500_symbols,
    get_nyse_symbols,
    normalize_custom_symbols,
    rank_results,
    technical_candidates,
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


def main() -> None:
    st.set_page_config(page_title="NSE / NYSE Stock Screener", layout="wide")
    st.title("NSE / NYSE Stock Screener")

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
        st.stop()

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
        st.stop()

    tickers = tickers[:max_tickers]

    summary_cols = st.columns(4)
    summary_cols[0].metric("Market", market)
    summary_cols[1].metric("Tickers scanned", len(tickers))
    summary_cols[2].metric("Refresh", f"{refresh_seconds}s")
    summary_cols[3].metric("Last run", datetime.now().strftime("%H:%M:%S"))

    if not tickers:
        st.warning("No tickers selected.")
        st.stop()

    try:
        with st.spinner("Fetching price and volume history in batch..."):
            candidates = cached_technical_candidates(tuple(tickers), config)

        if candidates.empty:
            st.warning("No stocks passed the RSI and volume spike filters.")
            st.stop()

        with st.spinner(f"Fetching P/E and quote price for {len(candidates)} technical candidates..."):
            quote_values = cached_pe_values(tuple(candidates["ticker"].tolist()))

        results = rank_results(candidates, quote_values, config)
    except Exception as exc:
        st.error(f"Screening failed: {exc}")
        st.stop()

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


if __name__ == "__main__":
    main()
