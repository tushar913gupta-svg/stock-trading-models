# Stock Trading Models

Per-sector Soft Actor-Critic trading models in PyTorch, with a Flask app (`main.py`) that loads them and turns their output into buy/sell/hold signals for tracked portfolios. Training code is in `buy_or_sell.ipynb`.

## Models

Sector comes from yfinance:

| Sector | Model file | Trained on |
| --- | --- | --- |
| Consumer Cyclical | `models/cyclic_stocks.pt` | AMZN, TM, MCD, MAR |
| Consumer Defensive | `models/defensive_stocks.pt` | KO, PG, WMT, HSY |
| Technology | `models/tech_stocks.pt` | MSFT, META, GOOGL, ORCL |
| Communication Services | `models/comm_stocks.pt` | VZ, LYV, DIS, CHTR |
| Industrials, Basic Materials | `models/industrial_stocks.pt` | DE, FDX, GE, BA |
| Energy | `models/energy_stocks.pt` | XOM, CVX, COP, EOG |
| Financial Services, Real Estate | `models/finance_stocks_alt.pt` | JPM, HSBC, C, BLK |
| Healthcare | `models/healthcare_stocks.pt` | MRK, AMGN, VRTX, LLY |
| Utilities | `models/utilites_stocks.pt` | NEE, SO, DUK, AEP |

Stocks with no sector (most ETFs) fall back to `finance_stocks_alt.pt`. Each model is the same network: 34 inputs, two hidden layers of 256, and 3 outputs (hold/buy/sell).

Inputs are 32 indicators plus position value and cash fraction: SMA 5, RSI, MACD, ATR, ATR as a percent of price, Bollinger width, OBV, and volume relative to its 200-day mean. Each is a rolling z-score over 10/50/100/200-day windows, clipped at ±5.

Training uses the notebook's `TradingEnv`: 200-bar episodes from a random start in 2020–2025 data, $10,000 balance. Buys pay ask (close plus half the 0.02% spread) plus 0.03% slippage, 35% of affordable, capped at 1,000 units scaled by balance. Sells close the oldest lot (FIFO) at bid less slippage, minus the SEC fee and the capped FINRA charge; open positions are liquidated the same way at episode end. Reward is 1.5x equity change per step, 0.5x sell profit, a holding cost on buys, and −0.1 for an invalid buy/sell (treated as hold; without it the agent spams them). Each sector trains on its four tickers in rotation.

The agent is discrete SAC with twin critics and target networks, a 200,000-transition replay buffer, batches of 64, γ = 0.99, τ = 0.005, Adam at 3e-4, and auto-tuned entropy (target −log(1/3)). Training samples actions from the softmax; the app takes the argmax. Only the actor's `state_dict` is saved; the app rebuilds it, loads weights on CUDA if available, and runs it once per page load.

The app doesn't use the training env. It builds state from the latest row plus your actual balance and holdings, and fills at the close price with none of the training costs. Features and ordering are identical, hence the ~400-bar warmup before the first valid input.

## App

Sign up, create a portfolio for a ticker with starting cash, and the preview page scores the fundamentals (margins, growth, ROE, cash vs debt) out of 100 before you confirm. The trade page shows the chart, cash, units, and the current signal; executing buys 35% of what you can afford or sells the oldest lot. Predictions are saved with time, action, and price. Backtests take a date range, download a year of extra data before the start for indicator warmup, and still start on the entered date. Expenses, budgets, and goals are tracked too. If the model says buy but you can't afford one share, or sell with nothing held, it becomes a hold.

## Running it

Python 3.12, in a virtualenv:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install flask flask-sqlalchemy flask-login werkzeug sqlalchemy yfinance pandas numpy torch forex-python
python main.py
```

Open http://localhost:5000 and make an account. First run creates `instance/trading.db`. No migrations: if the schema changes, delete the file and start over. Back it up if you care about the data.

`main.py` is the backend, training is in `buy_or_sell.ipynb`, weights are in `models/`, and the pages are in `templates/` and `static/`.

Research paper (preprint): https://doi.org/10.5281/zenodo.24834189
