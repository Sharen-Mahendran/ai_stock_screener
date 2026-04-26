# Stock Screener UI

Browser-based Python stock screener for either:

- Indian NSE stocks from the Nifty 500 universe
- US NYSE-listed stocks

It uses `yfinance` for price, volume, and fundamental data, then filters for:

- P/E below 20
- Volume ratio above 2x the 20-day average
- RSI above 50

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.port 8501
```

Then open:

```text
http://localhost:8501
```

## Rate Limit Notes

Yahoo Finance/yfinance does not publish a stable official request quota. This app reduces request pressure by:

- Fetching historical price/volume in batches
- Fetching P/E only after technical filters reduce the candidate list
- Caching universe lists, history, and fundamentals
- Providing a configurable refresh interval
- Limiting the scan universe size from the UI

For broad scans, prefer a refresh interval of 5 minutes or more.
