# AI Analyst Copilot

AI Analyst Copilot is the Streamlit prototype I built for my BSc Computing dissertation at the University of Portsmouth. It helps a beginner interpret stock-market indicators by placing plain-English explanations beside the underlying calculations and charts.

![Streamlit analysis screen showing fictional prices and computed indicators](docs/synthetic-dashboard.webp)

The screenshot shows the real application running the offline synthetic demo.

## What it does

- Retrieves historical market bars from Yahoo Finance through `yfinance` when using a live ticker.
- Calculates returns, annualised volatility, Sharpe ratio, moving averages, RSI, MACD and Bollinger Bands with pandas and NumPy.
- Visualises those indicators in Plotly and lets you compare the normalised prices of up to four tickers.
- Provides a rule-based explanation and optionally prompts GPT-4o mini to explain performance, momentum and volatility. The user starts model generation explicitly.
- Includes an indicator guide and downloads for the price data and metric summary.

## System design

```mermaid
flowchart LR
    A[Yahoo Finance history] --> C[pandas and NumPy indicators]
    B[Synthetic OHLCV demo] --> C
    C --> D[Streamlit and Plotly]
    C --> E[Rule-based explanation]
    C --> F[Optional GPT prompt for live ticker]
    E --> D
    F --> D
    C --> G[CSV export]
```

`app_v2.py` is the Streamlit entry point. `AI_analyst.py` contains separate analytical functions from the dissertation implementation. `test_app.py` exercises the backend and the Streamlit interface.

## Run locally

```bash
git clone https://github.com/dbtechintern/AI-Analyst-Copilot.git
cd AI-Analyst-Copilot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app_v2.py --server.address 127.0.0.1
```

Choose **Try synthetic demo** to load deterministic fictional prices without a Yahoo Finance request, an API key or model spend. Toggle Bollinger Bands or open the explanation tab and download a CSV.

For a live look-up, enter a ticker and choose a time period. For optional model use, enter your API key in **Settings** and select **Generate AI explanation** on the analysis page. Settings keeps the key in browser-session state and offers a clear button. A local server can also read `OPENAI_API_KEY` from its environment. The model request sends the ticker, basic company metadata and calculated metrics to OpenAI.

## Verification

```bash
python -m pytest -q
```

The audit build passed 15 offline tests. Tests cover mocked market-data retrieval, indicator calculations, synthetic analysis across Streamlit reruns, and session-scoped API keys. A browser check exercised the offline demo, the Bollinger Bands toggle and the rule-based explanation. No paid model requests were used for this verification.

## Limitations

Live Yahoo Finance availability varies. Annualisation assumes 252 trading days, and the Sharpe ratio assumes a 5% risk-free rate. Some indicators need more observations than a short period supplies. Model commentary can contain unsupported interpretations. Compare explanations with the displayed inputs and charts. The dissertation evaluated the implementation through functional and system checks without human participants. This local prototype is for financial education.
