# AI Stock Screener

Streamlit-based Python stock screener for either:

- Indian NSE stocks from the Nifty 500 universe
- US NYSE-listed stocks

It uses `yfinance` for price, volume, and fundamental data, then filters for:

- P/E below 20
- Volume ratio above 2x the 20-day average
- RSI above 50

The Yahoo MCP Research tab uses the Yahoo Finance MCP server from:

```text
https://github.com/Alex2Yang97/yahoo-finance-mcp
```

It implements:

- Top 10 biggest gains and dips
- Historical stock prices
- Stock information
- Finance news
- Stock actions
- Financial statements
- Holder information
- Options expiration dates and option chains
- Stock recommendations and upgrades/downgrades

## Project Structure

```text
ai_stock_screener/
├── docs/
├── src/
│   └── ai_stock_screener/
│       ├── __init__.py
│       ├── app.py
│       ├── screener.py
│       └── yahoo_mcp.py
├── tests/
├── pyproject.toml
├── requirements.txt
├── streamlit_app.py
└── README.md
```

- `streamlit_app.py` is the Streamlit entrypoint.
- `src/ai_stock_screener/app.py` contains the UI.
- `src/ai_stock_screener/screener.py` contains the screening logic.
- `src/ai_stock_screener/yahoo_mcp.py` contains Yahoo MCP and yfinance fallback logic.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py --server.port 8501
```

Then open:

```text
http://localhost:8501
```

By default, the app starts the MCP server with:

```bash
uvx --from git+https://github.com/Alex2Yang97/yahoo-finance-mcp yahoo-finance-mcp
```

If you need a different MCP launch command, set:

```bash
export YAHOO_MCP_COMMAND="uvx"
export YAHOO_MCP_ARGS="--from git+https://github.com/Alex2Yang97/yahoo-finance-mcp yahoo-finance-mcp"
```

If MCP cannot start, the app shows a warning and falls back to local `yfinance` calls.

## Development

Install the package in editable mode when working on imports or tests:

```bash
pip install -e .
```

Run a syntax check:

```bash
python3 -m compileall streamlit_app.py src
```

## Rate Limit Notes

Yahoo Finance/yfinance does not publish a stable official request quota. This app reduces request pressure by:

- Fetching historical price/volume in batches
- Fetching P/E only after technical filters reduce the candidate list
- Caching universe lists, history, and fundamentals
- Providing a configurable refresh interval
- Limiting the scan universe size from the UI

For broad scans, prefer a refresh interval of 5 minutes or more.
