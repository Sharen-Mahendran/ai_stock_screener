from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import math
import time
from typing import Iterable

import numpy as np
import pandas as pd
import requests
import yfinance as yf


NIFTY_500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
NYSE_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


@dataclass(frozen=True)
class ScreenConfig:
    market: str
    max_tickers: int = 120
    min_volume_ratio: float = 2.0
    max_pe: float = 20.0
    min_rsi: float = 50.0
    top_n: int = 25


def get_nifty_500_symbols() -> list[str]:
    response = requests.get(NIFTY_500_URL, headers=REQUEST_HEADERS, timeout=20)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))
    if "Symbol" not in df.columns:
        raise ValueError("Nifty 500 constituent file did not contain a Symbol column.")
    return sorted({f"{symbol.strip()}.NS" for symbol in df["Symbol"].dropna().astype(str)})


def get_nyse_symbols() -> list[str]:
    response = requests.get(NYSE_LISTED_URL, headers=REQUEST_HEADERS, timeout=20)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text), sep="|")
    if "ACT Symbol" not in df.columns or "Exchange" not in df.columns:
        raise ValueError("NYSE symbol file did not contain expected columns.")
    listed = df[df["Exchange"].eq("N")]["ACT Symbol"].dropna().astype(str)
    return sorted({symbol.strip().replace(".", "-") for symbol in listed if symbol.strip()})


def normalize_custom_symbols(raw_symbols: str, market: str) -> list[str]:
    suffix = ".NS" if market == "Nifty 500" else ""
    symbols: list[str] = []
    for part in raw_symbols.replace("\n", ",").split(","):
        symbol = part.strip().upper()
        if not symbol:
            continue
        if suffix and not symbol.endswith(suffix):
            symbol = f"{symbol}{suffix}"
        symbols.append(symbol)
    return sorted(set(symbols))


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _extract_field(history: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame()
    if isinstance(history.columns, pd.MultiIndex):
        if field in history.columns.get_level_values(0):
            data = history[field]
        else:
            data = history.xs(field, axis=1, level=1)
    else:
        data = history[[field]].rename(columns={field: tickers[0]})
    return data.dropna(axis=1, how="all")


def fetch_history(tickers: list[str], period: str = "3mo") -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    return yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        group_by="column",
        auto_adjust=False,
        threads=False,
        progress=False,
    )


def performance_table(symbols: dict[str, str], period: str = "5d") -> pd.DataFrame:
    """Return recent price performance for a display-name to Yahoo-symbol map."""
    if not symbols:
        return pd.DataFrame()

    tickers = list(symbols.values())
    history = fetch_history(tickers, period=period)
    close = _extract_field(history, "Close", tickers)
    if close.empty:
        return pd.DataFrame()

    rows = []
    symbol_to_name = {symbol: name for name, symbol in symbols.items()}
    for symbol in close.columns:
        prices = close[symbol].dropna()
        if len(prices) < 2:
            continue

        start_price = float(prices.iloc[0])
        latest_price = float(prices.iloc[-1])
        if start_price <= 0 or not all(math.isfinite(value) for value in [start_price, latest_price]):
            continue

        rows.append(
            {
                "Name": symbol_to_name.get(symbol, symbol),
                "Symbol": symbol,
                "Latest": latest_price,
                "Change %": ((latest_price - start_price) / start_price) * 100,
            }
        )

    return pd.DataFrame(rows).sort_values("Change %", ascending=False).reset_index(drop=True)


def technical_candidates(tickers: list[str], config: ScreenConfig) -> pd.DataFrame:
    history = fetch_history(tickers)
    close = _extract_field(history, "Close", tickers)
    volume = _extract_field(history, "Volume", tickers)
    if close.empty or volume.empty:
        return pd.DataFrame()

    rows = []
    for ticker in sorted(set(close.columns).intersection(volume.columns)):
        prices = close[ticker].dropna()
        volumes = volume[ticker].dropna()
        if len(prices) < 22 or len(volumes) < 22:
            continue

        current_price = float(prices.iloc[-1])
        current_volume = float(volumes.iloc[-1])
        avg_volume = float(volumes.iloc[-21:-1].mean())
        latest_rsi = float(rsi(prices).iloc[-1])

        if not all(math.isfinite(value) for value in [current_price, current_volume, avg_volume, latest_rsi]):
            continue
        if avg_volume <= 0:
            continue

        volume_ratio = current_volume / avg_volume
        if volume_ratio >= config.min_volume_ratio and latest_rsi > config.min_rsi:
            rows.append(
                {
                    "ticker": ticker,
                    "current_price": current_price,
                    "volume_ratio": volume_ratio,
                    "rsi": latest_rsi,
                }
            )

    return pd.DataFrame(rows)


def fetch_quote_fields(tickers: Iterable[str], delay_seconds: float = 0.25) -> dict[str, dict[str, float | None]]:
    quote_values: dict[str, dict[str, float | None]] = {}
    for ticker in tickers:
        values: dict[str, float | None] = {"pe": None, "last_price": None}
        try:
            stock = yf.Ticker(ticker)
            fast_info = stock.fast_info
            last_price = fast_info.get("last_price") if fast_info else None
            if last_price is not None and math.isfinite(float(last_price)):
                values["last_price"] = float(last_price)

            info = stock.get_info()
            pe = info.get("trailingPE") or info.get("forwardPE")
            if pe is not None and math.isfinite(float(pe)):
                values["pe"] = float(pe)
        except Exception:
            pass
        quote_values[ticker] = values
        time.sleep(delay_seconds)
    return quote_values


def rank_results(
    candidates: pd.DataFrame,
    quote_values: dict[str, dict[str, float | None]],
    config: ScreenConfig,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    results = candidates.copy()
    results["pe"] = results["ticker"].map(lambda ticker: quote_values.get(ticker, {}).get("pe"))
    results["live_price"] = results["ticker"].map(lambda ticker: quote_values.get(ticker, {}).get("last_price"))
    results["current_price"] = results["live_price"].fillna(results["current_price"])
    results = results.drop(columns=["live_price"])
    results = results.dropna(subset=["pe"])
    results = results[results["pe"] < config.max_pe]
    if results.empty:
        return results

    results["score"] = (
        results["volume_ratio"].rank(pct=True)
        + results["rsi"].rank(pct=True)
        + (1 - results["pe"].rank(pct=True))
    )
    results = results.sort_values(["score", "volume_ratio", "rsi"], ascending=False)
    return results.head(config.top_n).reset_index(drop=True)
