# Stock price predictor (LSTM)

My first-semester project: an LSTM network that forecasts the next 30 days of a stock's closing price, served by a Flask API.

- Pulls 2 years of daily prices from Yahoo Finance (`yfinance`).
- Scales with `MinMaxScaler` and trains a 3-layer LSTM (50 units each, 0.2 dropout) on 60-day windows.
- Ships pre-trained models for AAPL, GOOGL, MSFT, META, NFLX, TSLA, WMT, TCS and INFY in `saved_models/`.

## API

| Method | Path | Body | Does |
|---|---|---|---|
| POST | `/predict` | `{"ticker": "AAPL"}` | Returns the 30-day forecast from the saved model (call `/train` first for a new ticker) |
| POST | `/train` | `{"ticker": "AAPL"}` | Retrains and saves the model and scaler |

```bash
pip install flask flask-cors yfinance pandas numpy scikit-learn tensorflow
python app.py          # http://localhost:5020
```

`index.html` is a simple front end for the API.

> A learning project. Not financial advice: LSTMs on price history alone are not reliable forecasters.
