"""
Unit tests for the AI Analyst Copilot
Run with: python3 -m pytest test_app.py -v
"""

from types import SimpleNamespace

import pytest
import yfinance
import pandas as pd
import numpy as np

from AI_analyst import (
    fetch_stock_data,
    calculate_all_metrics,
    StockDataError,
)


# FIXTURES

@pytest.fixture
def sample_stock_data():
    """Create fake stock data for testing without hitting the internet."""
    dates = pd.date_range(start='2024-01-01', periods=252, freq='D')
    np.random.seed(42)

    prices = 150 + np.cumsum(np.random.randn(252) * 2)

    data = pd.DataFrame({
        'Open': prices + np.random.randn(252) * 0.5,
        'High': prices + np.abs(np.random.randn(252)),
        'Low': prices - np.abs(np.random.randn(252)),
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, 252)
    }, index=dates)

    return data


# DATA FETCHER TESTS

def test_fetch_valid_ticker(monkeypatch, sample_stock_data):
    """Verify ticker normalisation and history request against an offline provider."""
    def ticker(symbol):
        assert symbol == "AAPL"
        def history(period):
            assert period == "1mo"
            return sample_stock_data
        return SimpleNamespace(history=history)

    monkeypatch.setattr(yfinance, "Ticker", ticker)
    data = fetch_stock_data(" aapl ", "1mo")
    assert data is not None
    assert len(data) > 0
    assert 'Close' in data.columns


def test_fetch_invalid_ticker(monkeypatch):
    """Verify that an empty provider result raises StockDataError."""
    monkeypatch.setattr(yfinance, "Ticker", lambda symbol: SimpleNamespace(history=lambda period: pd.DataFrame()))
    with pytest.raises(StockDataError, match="No data found"):
        fetch_stock_data("XYZ123INVALID", "1mo")


def test_fetch_empty_ticker():
    """Test that an empty ticker raises StockDataError."""
    with pytest.raises(StockDataError):
        fetch_stock_data("", "1mo")


# METRICS CALCULATION TESTS

def test_all_metrics_returns_dict(sample_stock_data):
    """Test that calculate_all_metrics returns a dictionary."""
    result = calculate_all_metrics(sample_stock_data)
    assert isinstance(result, dict)


def test_metrics_contains_returns(sample_stock_data):
    """Test that metrics contains returns information."""
    result = calculate_all_metrics(sample_stock_data)
    assert 'returns' in result


def test_metrics_contains_volatility(sample_stock_data):
    """Test that metrics contains volatility information."""
    result = calculate_all_metrics(sample_stock_data)
    # Check for volatility somewhere in the result
    expected = sample_stock_data["Close"].pct_change().dropna().std() * np.sqrt(252)
    assert result["volatility"]["annualized_volatility"] == pytest.approx(expected)


def test_metrics_contains_rsi(sample_stock_data):
    """Test that metrics contains RSI information."""
    result = calculate_all_metrics(sample_stock_data)
    assert 'rsi' in result


def test_metrics_contains_macd(sample_stock_data):
    """Test that metrics contains MACD information."""
    result = calculate_all_metrics(sample_stock_data)
    assert 'macd' in result


def test_metrics_contains_bollinger(sample_stock_data):
    """Test that metrics contains Bollinger Bands information."""
    result = calculate_all_metrics(sample_stock_data)
    assert 'bollinger' in result


def test_metrics_contains_moving_avg(sample_stock_data):
    """Test that metrics contains moving averages."""
    result = calculate_all_metrics(sample_stock_data)
    assert 'moving_avg' in result


def test_returns_has_daily_returns(sample_stock_data):
    """Test that returns section has daily returns data."""
    result = calculate_all_metrics(sample_stock_data)
    assert 'daily_returns' in result['returns']


def test_macd_has_crossover(sample_stock_data):
    """Test that MACD has a crossover signal."""
    result = calculate_all_metrics(sample_stock_data)
    crossover = result['macd']['crossover']
    assert crossover in ['bullish', 'bearish']


def test_bollinger_has_band_width(sample_stock_data):
    """Test that Bollinger has a band width value."""
    result = calculate_all_metrics(sample_stock_data)
    assert 'band_width' in result['bollinger']



def test_synthetic_demo_keeps_analysis_visible_on_chart_toggle(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-value")
    app = AppTest.from_file("app_v2.py").run()
    next(button for button in app.button if button.label == "Try synthetic demo").click().run()
    assert not app.exception
    assert any("no API calls" in notice.value for notice in app.info)
    assert not any(button.label == "Generate AI explanation" for button in app.button)
    next(box for box in app.checkbox if box.label == "Show Bollinger Bands").check().run()
    assert not app.exception
    assert any("no API calls" in notice.value for notice in app.info)


def test_browser_api_key_is_session_scoped(monkeypatch):
    import os
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file("app_v2.py").run()
    app.radio[0].set_value("⚙️ Settings").run()
    next(field for field in app.text_input if field.label == "OpenAI API key").input("session-fixture")
    next(button for button in app.button if button.label == "Save key").click().run()
    assert app.session_state["openai_key"] == "session-fixture"
    assert "OPENAI_API_KEY" not in os.environ
    next(button for button in app.button if button.label == "Clear session key").click().run()
    assert "openai_key" not in app.session_state
