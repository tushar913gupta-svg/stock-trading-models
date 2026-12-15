import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yfinance as yf

from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy.exc import IntegrityError
from forex_python.converter import CurrencyRates

app = Flask(__name__)
app.config["SECRET_KEY"] = "dev-secret"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///trading.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"


class User(UserMixin, db.Model):
    __tablename__ = "user"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(128), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class ExpenseCategory(db.Model):
    __tablename__ = "expense_category"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False)
    description = db.Column(db.String(200))


class Expense(db.Model):
    __tablename__ = "expense"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    category_id = db.Column(db.Integer, db.ForeignKey("expense_category.id"))
    amount = db.Column(db.Float, nullable=False)
    date = db.Column(db.Date, nullable=False, default=datetime.utcnow)
    notes = db.Column(db.String(300))
    category = db.relationship("ExpenseCategory", backref="expenses")


class Budget(db.Model):
    __tablename__ = "budget"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    period = db.Column(db.String(20), nullable=False)
    limit_amount = db.Column(db.Float, nullable=False)


class Goal(db.Model):
    __tablename__ = "goal"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    name = db.Column(db.String(120), nullable=False)
    amount = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Asset(db.Model):
    __tablename__ = "asset"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    name = db.Column(db.String(120), nullable=False)
    symbol = db.Column(db.String(20), unique=True, nullable=False)


class Portfolio(db.Model):
    __tablename__ = "portfolio"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    name = db.Column(db.String(120), nullable=False)
    type = db.Column(db.String(50))
    balance = db.Column(db.Float, nullable=False, default=0.0)
    holdings = db.relationship("Holding", backref="portfolio", lazy=True)


class Holding(db.Model):
    __tablename__ = "holding"
    id = db.Column(db.Integer, primary_key=True)
    portfolio_id = db.Column(db.Integer, db.ForeignKey("portfolio.id"), nullable=False)
    asset_id = db.Column(db.Integer, db.ForeignKey("asset.id"), nullable=False)
    buy_price = db.Column(db.Float, nullable=False)
    qty = db.Column(db.Integer, nullable=False)
    asset = db.relationship("Asset")


class Transaction(db.Model):
    __tablename__ = "transaction"
    id = db.Column(db.Integer, primary_key=True)
    portfolio_id = db.Column(db.Integer, db.ForeignKey("portfolio.id"), nullable=False)
    asset_id = db.Column(db.Integer, db.ForeignKey("asset.id"), nullable=False)
    type = db.Column(db.String(10), nullable=False)
    amount = db.Column(db.Float, nullable=False)
    date = db.Column(db.DateTime, default=datetime.utcnow)
    asset = db.relationship("Asset")


class Model(db.Model):
    __tablename__ = "model"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    sector = db.Column(db.String(80))
    industry = db.Column(db.String(80))
    version = db.Column(db.String(20))


class Prediction(db.Model):
    __tablename__ = "prediction"
    id = db.Column(db.Integer, primary_key=True)
    model_id = db.Column(db.Integer, db.ForeignKey("model.id"), nullable=False)
    asset_id = db.Column(db.Integer, db.ForeignKey("asset.id"), nullable=False)
    action = db.Column(db.String(10))
    price = db.Column(db.Float)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    model_rel = db.relationship("Model")
    asset = db.relationship("Asset")


@login_manager.user_loader
def load_user(uid):
    return User.query.get(int(uid))


def valid_email(email):
    return re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email)


def safe_price(symbol):
    try:
        hist = yf.Ticker(symbol).history(period="1d")
        if hist.empty:
            return None
        return float(hist["Close"].iloc[-1])
    except:
        return None


def calculate_net_worth(user_id):
    portfolios = Portfolio.query.filter_by(user_id=user_id).all()
    total = 0.0
    for p in portfolios:
        total += p.balance
        for h in p.holdings:
            price = safe_price(h.asset.symbol)
            if price:
                total += h.qty * price
    return round(total, 2)


def compute_atr(df, window=14):
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(window).mean()


def rolling_normalize(series, window):
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return ((series - mean) / (std + 1e-9)).clip(-5, 5)


def fetch_data(symbol, lookback=730):
    try:
        df = yf.Ticker(symbol).history(period=f"{lookback}d").reset_index()
        if df.empty:
            return None
    except:
        return None

    df["SMA_5"] = df["Close"].rolling(window=5).mean()
    df["SMA_10"] = df["Close"].rolling(window=10).mean()

    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))

    exp1 = df["Close"].ewm(span=12, adjust=False).mean()
    exp2 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = exp1 - exp2
    df["Signal_Line"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df["ATR"] = compute_atr(df)
    df["ATR_Percent"] = df["ATR"] / (df["Close"] + 1e-9)
    df["Bollinger_Width"] = (df["Close"].rolling(20).std() * 2) / (df["Close"].rolling(20).mean() + 1e-9)
    df["OBV"] = (np.sign(df["Close"].diff()) * df["Volume"]).cumsum()
    df["Volume_Relative"] = df["Volume"] / (df["Volume"].rolling(200).mean() + 1e-9)

    df["Close_Norm_10"] = rolling_normalize(df["Close"], 10)
    df["Close_Norm_50"] = rolling_normalize(df["Close"], 50)
    df["Close_Norm_100"] = rolling_normalize(df["Close"], 100)
    df["Close_Norm_200"] = rolling_normalize(df["Close"], 200)

    df["SMA_5_Norm_10"] = rolling_normalize(df["SMA_5"], 10)
    df["SMA_5_Norm_50"] = rolling_normalize(df["SMA_5"], 50)
    df["SMA_5_Norm_100"] = rolling_normalize(df["SMA_5"], 100)
    df["SMA_5_Norm_200"] = rolling_normalize(df["SMA_5"], 200)

    df["RSI_Norm_10"] = rolling_normalize(df["RSI"], 10)
    df["RSI_Norm_50"] = rolling_normalize(df["RSI"], 50)
    df["RSI_Norm_100"] = rolling_normalize(df["RSI"], 100)
    df["RSI_Norm_200"] = rolling_normalize(df["RSI"], 200)

    df["MACD_Norm_10"] = rolling_normalize(df["MACD"], 10)
    df["MACD_Norm_50"] = rolling_normalize(df["MACD"], 50)
    df["MACD_Norm_100"] = rolling_normalize(df["MACD"], 100)
    df["MACD_Norm_200"] = rolling_normalize(df["MACD"], 200)

    df["ATR_Norm_10"] = rolling_normalize(df["ATR"], 10)
    df["ATR_Norm_50"] = rolling_normalize(df["ATR"], 50)
    df["ATR_Norm_100"] = rolling_normalize(df["ATR"], 100)
    df["ATR_Norm_200"] = rolling_normalize(df["ATR"], 200)

    df["ATR_Percent_Norm_10"] = rolling_normalize(df["ATR_Percent"], 10)
    df["ATR_Percent_Norm_50"] = rolling_normalize(df["ATR_Percent"], 50)
    df["ATR_Percent_Norm_100"] = rolling_normalize(df["ATR_Percent"], 100)
    df["ATR_Percent_Norm_200"] = rolling_normalize(df["ATR_Percent"], 200)

    df["Bollinger_Width_Norm_10"] = rolling_normalize(df["Bollinger_Width"], 10)
    df["Bollinger_Width_Norm_50"] = rolling_normalize(df["Bollinger_Width"], 50)
    df["Bollinger_Width_Norm_100"] = rolling_normalize(df["Bollinger_Width"], 100)
    df["Bollinger_Width_Norm_200"] = rolling_normalize(df["Bollinger_Width"], 200)

    df["OBV_Norm_10"] = rolling_normalize(df["OBV"], 10)
    df["OBV_Norm_50"] = rolling_normalize(df["OBV"], 50)
    df["OBV_Norm_100"] = rolling_normalize(df["OBV"], 100)
    df["OBV_Norm_200"] = rolling_normalize(df["OBV"], 200)

    df["Volume_Relative_Norm_10"] = rolling_normalize(df["Volume_Relative"], 10)
    df["Volume_Relative_Norm_50"] = rolling_normalize(df["Volume_Relative"], 50)
    df["Volume_Relative_Norm_100"] = rolling_normalize(df["Volume_Relative"], 100)
    df["Volume_Relative_Norm_200"] = rolling_normalize(df["Volume_Relative"], 200)

    df.dropna(inplace=True)
    return df.reset_index(drop=True)


def fetch_data_range(symbol, start, end):
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    start_dt = (start_dt - timedelta(days=730)).strftime("%Y-%m-%d")

    df = yf.download(symbol, start=start_dt, end=end)
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    df = df.reset_index()

    df["SMA_5"] = df["Close"].rolling(window=5).mean()
    df["SMA_10"] = df["Close"].rolling(window=10).mean()

    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))

    exp1 = df["Close"].ewm(span=12, adjust=False).mean()
    exp2 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = exp1 - exp2
    df["Signal_Line"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df["ATR"] = compute_atr(df)
    df["ATR_Percent"] = df["ATR"] / (df["Close"] + 1e-9)
    df["Bollinger_Width"] = (df["Close"].rolling(20).std() * 2) / (df["Close"].rolling(20).mean() + 1e-9)
    df["OBV"] = (np.sign(df["Close"].diff()) * df["Volume"]).cumsum()
    df["Volume_Relative"] = df["Volume"] / (df["Volume"].rolling(200).mean() + 1e-9)

    df["Close_Norm_10"] = rolling_normalize(df["Close"], 10)
    df["Close_Norm_50"] = rolling_normalize(df["Close"], 50)
    df["Close_Norm_100"] = rolling_normalize(df["Close"], 100)
    df["Close_Norm_200"] = rolling_normalize(df["Close"], 200)

    df["SMA_5_Norm_10"] = rolling_normalize(df["SMA_5"], 10)
    df["SMA_5_Norm_50"] = rolling_normalize(df["SMA_5"], 50)
    df["SMA_5_Norm_100"] = rolling_normalize(df["SMA_5"], 100)
    df["SMA_5_Norm_200"] = rolling_normalize(df["SMA_5"], 200)

    df["RSI_Norm_10"] = rolling_normalize(df["RSI"], 10)
    df["RSI_Norm_50"] = rolling_normalize(df["RSI"], 50)
    df["RSI_Norm_100"] = rolling_normalize(df["RSI"], 100)
    df["RSI_Norm_200"] = rolling_normalize(df["RSI"], 200)

    df["MACD_Norm_10"] = rolling_normalize(df["MACD"], 10)
    df["MACD_Norm_50"] = rolling_normalize(df["MACD"], 50)
    df["MACD_Norm_100"] = rolling_normalize(df["MACD"], 100)
    df["MACD_Norm_200"] = rolling_normalize(df["MACD"], 200)

    df["ATR_Norm_10"] = rolling_normalize(df["ATR"], 10)
    df["ATR_Norm_50"] = rolling_normalize(df["ATR"], 50)
    df["ATR_Norm_100"] = rolling_normalize(df["ATR"], 100)
    df["ATR_Norm_200"] = rolling_normalize(df["ATR"], 200)

    df["ATR_Percent_Norm_10"] = rolling_normalize(df["ATR_Percent"], 10)
    df["ATR_Percent_Norm_50"] = rolling_normalize(df["ATR_Percent"], 50)
    df["ATR_Percent_Norm_100"] = rolling_normalize(df["ATR_Percent"], 100)
    df["ATR_Percent_Norm_200"] = rolling_normalize(df["ATR_Percent"], 200)

    df["Bollinger_Width_Norm_10"] = rolling_normalize(df["Bollinger_Width"], 10)
    df["Bollinger_Width_Norm_50"] = rolling_normalize(df["Bollinger_Width"], 50)
    df["Bollinger_Width_Norm_100"] = rolling_normalize(df["Bollinger_Width"], 100)
    df["Bollinger_Width_Norm_200"] = rolling_normalize(df["Bollinger_Width"], 200)

    df["OBV_Norm_10"] = rolling_normalize(df["OBV"], 10)
    df["OBV_Norm_50"] = rolling_normalize(df["OBV"], 50)
    df["OBV_Norm_100"] = rolling_normalize(df["OBV"], 100)
    df["OBV_Norm_200"] = rolling_normalize(df["OBV"], 200)

    df["Volume_Relative_Norm_10"] = rolling_normalize(df["Volume_Relative"], 10)
    df["Volume_Relative_Norm_50"] = rolling_normalize(df["Volume_Relative"], 50)
    df["Volume_Relative_Norm_100"] = rolling_normalize(df["Volume_Relative"], 100)
    df["Volume_Relative_Norm_200"] = rolling_normalize(df["Volume_Relative"], 200)

    df.dropna(inplace=True)
    return df.reset_index(drop=True)


def get_model_path(symbol):
    try:
        info = yf.Ticker(symbol).info
    except:
        return "models/finance_stocks_alt.pt"

    sector = (info.get("sector") or "").lower()

    if "consumer cyclical" in sector:
        return "models/cyclic_stocks.pt"
    if "consumer defensive" in sector:
        return "models/defensive_stocks.pt"
    if "technology" in sector:
        return "models/tech_stocks.pt"
    if "communication" in sector:
        return "models/comm_stocks.pt"
    if "industrials" in sector or "basic materials" in sector:
        return "models/industrial_stocks.pt"
    if "energy" in sector:
        return "models/energy_stocks.pt"
    if "financial" in sector or "real estate" in sector:
        return "models/finance_stocks_alt.pt"
    if "healthcare" in sector:
        return "models/healthcare_stocks.pt"
    if "utilities" in sector:
        return "models/utilites_stocks.pt"
    return "models/finance_stocks_alt.pt"


def stock_scoring(symbol):
    try:
        info = yf.Ticker(symbol).info
    except:
        return 0

    score = 0
    margins = info.get("profitMargins", 0) or 0
    if margins > 0.25: score += 30
    elif margins > 0.15: score += 20
    elif margins > 0.05: score += 10
    elif margins > 0: score += 5
    elif margins > -0.05: score -= 5
    elif margins > -0.15: score -= 10
    else: score -= 20

    growth = info.get("revenueGrowth", 0) or 0
    if growth > 0.20: score += 20
    elif growth > 0.10: score += 15
    elif growth > 0: score += 5
    elif growth > -0.05: score -= 5
    elif growth > -0.15: score -= 10
    else: score -= 20

    roe = info.get("returnOnEquity", 0) or 0
    if roe > 0.20: score += 20
    elif roe > 0.10: score += 10
    elif roe > 0: score += 5
    elif roe > -0.10: score -= 5
    else: score -= 15

    cash = info.get("totalCash", 0) or 0
    debt = info.get("totalDebt", 0) or 0
    if cash > (debt * 1.5): score += 30
    elif cash > debt: score += 20
    elif cash > (debt * 0.5): score += 5
    elif debt > (cash * 3): score -= 25
    elif debt > (cash * 2): score -= 15
    else: score -= 5

    return max(0, min(100, score))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.head = nn.Linear(256, action_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.head.bias)

    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        return self.head(x)


def load_actor(path, map_location=device):
    try:
        state_dict = torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        actor = torch.load(path, map_location=map_location, weights_only=False)
        actor.eval()
        return actor

    state_dim = state_dict["fc1.weight"].shape[1]
    action_dim = state_dict["head.weight"].shape[0]
    actor = Actor(state_dim, action_dim).to(map_location)
    actor.load_state_dict(state_dict)
    actor.eval()
    return actor


class TradingEnv:
    def __init__(self, df, balance, inventory):
        self.df = df
        self.balance = balance
        self.inventory = list(inventory)
        self.states = [
            "SMA_5_Norm_10", "SMA_5_Norm_50", "SMA_5_Norm_100", "SMA_5_Norm_200",
            "RSI_Norm_10", "RSI_Norm_50", "RSI_Norm_100", "RSI_Norm_200",
            "MACD_Norm_10", "MACD_Norm_50", "MACD_Norm_100", "MACD_Norm_200",
            "ATR_Norm_10", "ATR_Norm_50", "ATR_Norm_100", "ATR_Norm_200",
            "ATR_Percent_Norm_10", "ATR_Percent_Norm_50", "ATR_Percent_Norm_100", "ATR_Percent_Norm_200",
            "Bollinger_Width_Norm_10", "Bollinger_Width_Norm_50", "Bollinger_Width_Norm_100", "Bollinger_Width_Norm_200",
            "OBV_Norm_10", "OBV_Norm_50", "OBV_Norm_100", "OBV_Norm_200",
            "Volume_Relative_Norm_10", "Volume_Relative_Norm_50", "Volume_Relative_Norm_100", "Volume_Relative_Norm_200"
        ]
        self.step = len(df) - 1

    def get_state(self):
        row = self.df.iloc[self.step]
        base = row[self.states].values.astype(np.float32)
        price = float(row["Close"])
        qty = sum(q for _, q in self.inventory)
        equity = self.balance + qty * price
        pos_val = (qty * price) / (equity + 1e-9)
        cash_frac = self.balance / (equity + 1e-9)
        return np.concatenate([base, [pos_val, cash_frac]])

    def apply_action(self, action):
        price = float(self.df.iloc[self.step]["Close"])
        if action == 1:
            affordable = int(self.balance // price)
            if affordable > 0:
                qty = max(1, int(affordable * 0.35))
                self.inventory.append((price, qty))
                self.balance -= qty * price
        elif action == 2:
            if self.inventory:
                bp, qty = self.inventory.pop(0)
                self.balance += qty * price


def _save_prediction(symbol, model_path, action_idx):
    asset = Asset.query.filter_by(symbol=symbol).first()
    if not asset:
        try:
            name = yf.Ticker(symbol).info.get("longName", symbol)
        except:
            name = symbol
        asset = Asset(user_id=current_user.id, name=name, symbol=symbol)
        db.session.add(asset)
        db.session.flush()

    model_name = model_path.split("/")[-1].replace(".pt", "")
    mdl = Model.query.filter_by(name=model_name).first()
    if not mdl:
        mdl = Model(name=model_name, version="1.0")
        db.session.add(mdl)
        db.session.flush()

    action = ["HOLD", "BUY", "SELL"][action_idx]
    pred = Prediction(
        model_id=mdl.id,
        asset_id=asset.id,
        action=action,
        price=safe_price(symbol),
    )
    db.session.add(pred)
    db.session.commit()


def fmt(n):
    if n is None:
        return "—"
    try:
        n = float(n)
    except:
        return "—"
    if abs(n) >= 1e12: return f"{n/1e12:.2f}T"
    if abs(n) >= 1e9: return f"{n/1e9:.2f}B"
    if abs(n) >= 1e6: return f"{n/1e6:.2f}M"
    if abs(n) >= 1e3: return f"{n/1e3:.2f}K"
    return f"{n:.2f}"


def pct(n):
    if n is None:
        return "—"
    try:
        return f"{float(n)*100:.2f}%"
    except:
        return "—"


app.jinja_env.filters["fmt"] = fmt
app.jinja_env.filters["pct"] = pct


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not username or not email or not password:
            flash("Please complete all fields.", "danger")
            return redirect("/signup")
        if not valid_email(email):
            flash("Enter a valid email address.", "danger")
            return redirect("/signup")
        if User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "warning")
            return redirect("/signup")
        if User.query.filter_by(username=username).first():
            flash("Username already taken.", "warning")
            return redirect("/signup")

        try:
            user = User(username=username, email=email, password=generate_password_hash(password))
            db.session.add(user)
            db.session.commit()

            defaults = [
                ("Food & Dining", "Restaurants, groceries, coffee"),
                ("Transport", "Fuel, transit, ride-shares"),
                ("Housing", "Rent, utilities, maintenance"),
                ("Entertainment", "Streaming, events, hobbies"),
                ("Healthcare", "Medical, dental, pharmacy"),
                ("Shopping", "Clothing, electronics, misc"),
                ("Other", "Uncategorised expenses"),
            ]
            for name, desc in defaults:
                db.session.add(ExpenseCategory(name=name, description=desc))
            db.session.commit()

            flash("Account created successfully.", "success")
            return redirect("/login")
        except IntegrityError:
            db.session.rollback()
            flash("Account already exists.", "warning")
            return redirect("/signup")

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Please complete all fields.", "danger")
            return redirect("/login")

        user = User.query.filter_by(email=email).first()
        if not user:
            flash("No account found with that email.", "warning")
            return redirect("/login")
        if not check_password_hash(user.password, password):
            flash("Incorrect password.", "danger")
            return redirect("/login")

        login_user(user)
        return redirect("/")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect("/login")


@app.route("/")
@login_required
def dashboard():
    portfolios = Portfolio.query.filter_by(user_id=current_user.id).all()
    net_worth = calculate_net_worth(current_user.id)

    port_ids = [p.id for p in portfolios]
    recent = (Transaction.query
                 .filter(Transaction.portfolio_id.in_(port_ids))
                 .order_by(Transaction.date.desc())
                 .limit(5).all()) if port_ids else []

    now = datetime.utcnow()
    month = now.strftime("%Y-%m")
    budget = Budget.query.filter_by(user_id=current_user.id, period=month).first()
    month_expenses = (db.session.query(db.func.sum(Expense.amount))
                      .filter_by(user_id=current_user.id)
                      .filter(db.func.strftime("%Y-%m", Expense.date) == month)
                      .scalar() or 0.0)

    goals = Goal.query.filter_by(user_id=current_user.id).all()

    return render_template("dashboard.html",
                           portfolios=portfolios,
                           net_worth=net_worth,
                           recent_tx=recent,
                           budget=budget,
                           month_expenses=month_expenses,
                           goals=goals)


@app.route("/profile")
@login_required
def profile():
    net_worth = calculate_net_worth(current_user.id)
    portfolios = Portfolio.query.filter_by(user_id=current_user.id).all()
    goals = Goal.query.filter_by(user_id=current_user.id).all()
    return render_template("profile.html", net_worth=net_worth, portfolios=portfolios, goals=goals)


@app.route("/portfolio", methods=["POST"])
@login_required
def preview_portfolio():
    symbol = request.form.get("ticker", "").upper()
    balance = float(request.form.get("balance", 0))
    show = request.form.get("show", "true") != "false"

    stock = yf.Ticker(symbol)
    info = stock.info
    score = stock_scoring(symbol)
    financials = stock.quarterly_financials
    cur = info.get("financialCurrency") or "USD"

    try:
        c = CurrencyRates()
        rate = c.get_rate(cur, "USD")
    except:
        rate = 1.0

    def get(df, key):
        try:
            return float(df.loc[key].iloc[0])
        except:
            return None

    def to_usd(val):
        if val is None:
            return None
        try:
            return float(val) * rate
        except:
            return None

    rev_q = get(financials, "Total Revenue")
    ni_q = get(financials, "Net Income")

    fundamentals = {
        "name": info.get("longName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "marketCap": info.get("marketCap"),
        "peRatio": info.get("trailingPE"),
        "forwardPE": info.get("forwardPE"),
        "pegRatio": info.get("pegRatio"),
        "eps": info.get("trailingEps"),
        "revenue_q": to_usd(rev_q),
        "netIncome_q": to_usd(ni_q),
        "revenueGrowth": info.get("revenueGrowth"),
        "earningsGrowth": info.get("earningsGrowth"),
        "profitMargins": info.get("profitMargins"),
        "operatingMargins": info.get("operatingMargins"),
        "roe": info.get("returnOnEquity"),
        "roa": info.get("returnOnAssets"),
        "debt": to_usd(info.get("totalDebt")),
        "cash": to_usd(info.get("totalCash")),
        "currentRatio": info.get("currentRatio"),
        "quickRatio": info.get("quickRatio"),
        "dividendYield": info.get("dividendYield"),
    }

    return render_template("preview.html",
                           ticker=symbol,
                           balance=balance,
                           score=score,
                           fundamentals=fundamentals,
                           show=show)


@app.route("/confirm_portfolio", methods=["POST"])
@login_required
def confirm_portfolio():
    symbol = request.form.get("ticker", "").upper()
    balance = float(request.form.get("balance", 0))
    p_type = request.form.get("type", "equity")

    asset = Asset.query.filter_by(symbol=symbol).first()
    if not asset:
        try:
            name = yf.Ticker(symbol).info.get("longName", symbol)
        except:
            name = symbol
        asset = Asset(user_id=current_user.id, name=name, symbol=symbol)
        db.session.add(asset)
        db.session.flush()

    p = Portfolio(user_id=current_user.id, name=f"{symbol} Portfolio", type=p_type, balance=balance)
    db.session.add(p)
    db.session.commit()
    return redirect("/")


@app.route("/update_balance/<int:pid>", methods=["POST"])
@login_required
def update_balance(pid):
    p = Portfolio.query.get_or_404(pid)
    if p.user_id != current_user.id:
        return redirect("/")
    amount = float(request.form.get("amount", 0))
    action = request.form.get("action")
    if action == "add":
        p.balance += amount
    elif action == "withdraw" and p.balance >= amount:
        p.balance -= amount
    db.session.commit()
    return redirect(url_for("profile"))


@app.route("/trade/<symbol>")
@login_required
def trade(symbol):
    p = Portfolio.query.filter_by(user_id=current_user.id, name=f"{symbol} Portfolio").first_or_404()
    asset = Asset.query.filter_by(symbol=symbol).first()

    db_holdings = Holding.query.filter_by(portfolio_id=p.id).all() if asset else []
    inventory = [(h.buy_price, h.qty) for h in db_holdings]

    df = fetch_data(symbol)
    env = TradingEnv(df, p.balance, inventory)

    model_path = get_model_path(symbol)
    model = load_actor(model_path)
    state = np.expand_dims(env.get_state(), 0)
    with torch.no_grad():
        logits = model(torch.as_tensor(state, dtype=torch.float32, device=device)).cpu().numpy()[0]
    action = int(np.argmax(logits))
    if action == 1 and env.balance < float(df.iloc[-1]["Close"]):
        action = 0
    elif action == 2 and not env.inventory:
        action = 0
    _save_prediction(symbol, model_path, action)

    labels = df["Date"].dt.strftime("%Y-%m-%d").tolist()
    prices = df["Close"].tolist()
    units = sum(q for _, q in inventory)

    pred_history = []
    if asset:
        pred_history = (Prediction.query
                        .filter_by(asset_id=asset.id)
                        .order_by(Prediction.timestamp.desc())
                        .limit(5).all())

    return render_template("trade.html",
                           ticker=symbol,
                           action=["HOLD", "BUY", "SELL"][action],
                           balance=p.balance,
                           units=units,
                           labels=labels,
                           prices=prices,
                           pred_history=pred_history)


@app.route("/execute_trade/<symbol>", methods=["POST"])
@login_required
def execute_trade(symbol):
    asset = Asset.query.filter_by(symbol=symbol).first()
    if not asset:
        flash("Asset not found.", "danger")
        return redirect("/")

    p = Portfolio.query.filter_by(user_id=current_user.id, name=f"{symbol} Portfolio").first_or_404()
    db_holdings = Holding.query.filter_by(portfolio_id=p.id).all()
    inventory = [(h.buy_price, h.qty) for h in db_holdings]

    df = fetch_data(symbol)
    env = TradingEnv(df, p.balance, inventory)

    model = load_actor(get_model_path(symbol))
    state = np.expand_dims(env.get_state(), 0)
    with torch.no_grad():
        logits = model(torch.as_tensor(state, dtype=torch.float32, device=device)).cpu().numpy()[0]
    action = int(np.argmax(logits))
    if action == 1 and env.balance < float(df.iloc[-1]["Close"]):
        action = 0
    elif action == 2 and not env.inventory:
        action = 0

    env.apply_action(action)

    Holding.query.filter_by(portfolio_id=p.id).delete()
    for bp, qty in env.inventory:
        db.session.add(Holding(portfolio_id=p.id, asset_id=asset.id, buy_price=bp, qty=qty))

    price = float(df.iloc[-1]["Close"])
    if action in (1, 2):
        tx_type = "buy" if action == 1 else "sell"
        db.session.add(Transaction(portfolio_id=p.id, asset_id=asset.id, type=tx_type, amount=price))

    p.balance = env.balance
    db.session.commit()
    return redirect(url_for("trade", symbol=symbol))


@app.route("/sell_all/<symbol>", methods=["POST"])
@login_required
def sell_all(symbol):
    p = Portfolio.query.filter_by(user_id=current_user.id, name=f"{symbol} Portfolio").first_or_404()
    asset = Asset.query.filter_by(symbol=symbol).first()
    db_holdings = Holding.query.filter_by(portfolio_id=p.id).all()
    price = safe_price(symbol)
    if price:
        total_units = sum(h.qty for h in db_holdings)
        p.balance += total_units * price
    Holding.query.filter_by(portfolio_id=p.id).delete()
    if asset:
        db.session.add(Transaction(portfolio_id=p.id, asset_id=asset.id, type="sell", amount=price or 0))
        Prediction.query.filter_by(asset_id=asset.id).delete()
        db.session.delete(asset)
    db.session.delete(p)
    db.session.flush()
    db.session.commit()
    return redirect("/")


def evaluate(symbol, actor, start, end, balance):
    df = fetch_data_range(symbol, start, end)
    df = df[df["Date"].dt.strftime("%Y-%m-%d") >= start].reset_index(drop=True)
    env = TradingEnv(df, balance, [])
    signals = []

    for i in range(len(df)):
        env.step = i
        state = env.get_state().reshape(1, -1)
        with torch.no_grad():
            logits = actor(torch.as_tensor(state, dtype=torch.float32, device=device)).cpu().numpy()[0]
        action = int(np.argmax(logits))
        price = float(df.iloc[i]["Close"])

        if action == 1 and env.balance < price:
            action = 0
        elif action == 2 and not env.inventory:
            action = 0

        env.apply_action(action)
        signals.append(action)

    df["Signal"] = signals
    final_balance = env.balance + sum(q * df.iloc[-1]["Close"] for _, q in env.inventory)
    profit = final_balance - balance
    return df, profit, final_balance


@app.route("/backtest", methods=["GET", "POST"])
@login_required
def backtest():
    if request.method == "POST":
        symbol = request.form.get("ticker", "").upper()
        start = request.form.get("start")
        end = request.form.get("end")
        balance = float(request.form.get("balance"))

        try:
            actor = load_actor(get_model_path(symbol))
            df, profit, final_bal = evaluate(symbol, actor, start, end, balance)

            labels = df["Date"].dt.strftime("%Y-%m-%d").tolist()
            prices = df["Close"].tolist()
            signals = df["Signal"].tolist()
            buy_points = [prices[i] if signals[i] == 1 else None for i in range(len(signals))]
            sell_points = [prices[i] if signals[i] == 2 else None for i in range(len(signals))]

            results = {
                "profit": round(profit, 2),
                "balance": round(final_bal, 2),
                "buys": signals.count(1),
                "sells": signals.count(2),
                "holds": signals.count(0),
                "labels": labels,
                "prices": prices,
                "buy_points": buy_points,
                "sell_points": sell_points,
            }
        except Exception as e:
            results = None

        return render_template("backtest.html", results=results)

    return render_template("backtest.html", results=None)


@app.route("/expenses", methods=["GET", "POST"])
@login_required
def expenses():
    if request.method == "POST":
        cat_id = request.form.get("category_id")
        amount = float(request.form.get("amount", 0))
        date_s = request.form.get("date")
        notes = request.form.get("notes", "")
        date = datetime.strptime(date_s, "%Y-%m-%d").date() if date_s else datetime.utcnow().date()

        db.session.add(Expense(user_id=current_user.id, category_id=cat_id or None,
                               amount=amount, date=date, notes=notes))
        db.session.commit()
        flash("Expense recorded.", "success")
        return redirect("/expenses")

    categories = ExpenseCategory.query.all()
    expenses = (Expense.query.filter_by(user_id=current_user.id)
                .order_by(Expense.date.desc()).limit(50).all())

    month = datetime.utcnow().strftime("%Y-%m")
    budget = Budget.query.filter_by(user_id=current_user.id, period=month).first()
    spent = (db.session.query(db.func.sum(Expense.amount))
             .filter_by(user_id=current_user.id)
             .filter(db.func.strftime("%Y-%m", Expense.date) == month)
             .scalar() or 0.0)

    return render_template("expenses.html",
                           categories=categories,
                           expenses=expenses,
                           budget=budget,
                           spent=spent,
                           month=month)


@app.route("/expenses/delete/<int:eid>", methods=["POST"])
@login_required
def delete_expense(eid):
    e = Expense.query.get_or_404(eid)
    if e.user_id == current_user.id:
        db.session.delete(e)
        db.session.commit()
    return redirect("/expenses")


@app.route("/budget", methods=["GET", "POST"])
@login_required
def budget():
    if request.method == "POST":
        period = request.form.get("period")
        limit = float(request.form.get("limit_amount", 0))
        existing = Budget.query.filter_by(user_id=current_user.id, period=period).first()
        if existing:
            existing.limit_amount = limit
        else:
            db.session.add(Budget(user_id=current_user.id, period=period, limit_amount=limit))
        db.session.commit()
        flash("Budget saved.", "success")
        return redirect("/budget")

    budgets = Budget.query.filter_by(user_id=current_user.id).order_by(Budget.period.desc()).all()
    budget_data = []
    for b in budgets:
        spent = (db.session.query(db.func.sum(Expense.amount))
                 .filter_by(user_id=current_user.id)
                 .filter(db.func.strftime("%Y-%m", Expense.date) == b.period)
                 .scalar() or 0.0)
        budget_data.append({"budget": b, "spent": round(spent, 2)})

    return render_template("budget.html", budget_data=budget_data)


@app.route("/goals", methods=["GET", "POST"])
@login_required
def goals():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        amount = float(request.form.get("amount", 0))
        if name and amount > 0:
            db.session.add(Goal(user_id=current_user.id, name=name, amount=amount))
            db.session.commit()
            flash("Goal added.", "success")
        return redirect("/goals")

    all_goals = Goal.query.filter_by(user_id=current_user.id).all()
    net_worth = calculate_net_worth(current_user.id)
    return render_template("goals.html", goals=all_goals, net_worth=net_worth)


@app.route("/goals/delete/<int:gid>", methods=["POST"])
@login_required
def delete_goal(gid):
    g = Goal.query.get_or_404(gid)
    if g.user_id == current_user.id:
        db.session.delete(g)
        db.session.commit()
    return redirect("/goals")


@app.route("/assets")
@login_required
def assets():
    all_assets = Asset.query.filter_by(user_id=current_user.id).all()
    asset_data = []
    for a in all_assets:
        price = safe_price(a.symbol)
        pred = (Prediction.query.filter_by(asset_id=a.id)
                .order_by(Prediction.timestamp.desc()).first())
        asset_data.append({"asset": a, "price": price, "latest_pred": pred})
    return render_template("assets.html", asset_data=asset_data)


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)