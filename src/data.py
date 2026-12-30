from pathlib import Path

import pandas as pd
import yfinance as yf

from src.universe import END, MARKET, RISK_FREE, START, TICKERS

DATA = Path(__file__).resolve().parents[1] / "data"
TRADING_DAYS = 252
yf.set_tz_cache_location(str(DATA / ".yfinance"))


def download_prices():
    symbols = TICKERS + [MARKET, RISK_FREE]
    raw = yf.download(
        symbols, start=START, end=END, auto_adjust=False, progress=False, threads=False
    )
    prices = raw["Adj Close"][symbols]
    empty = prices.columns[prices.isna().all()].tolist()
    if empty:
        raise RuntimeError(f"Yahoo returned no data for {empty}; run it again")
    return prices


def load_prices(refresh=False):
    path = DATA / "prices.csv"
    if refresh or not path.exists():
        DATA.mkdir(exist_ok=True)
        download_prices().to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_returns():
    prices = load_prices()
    stocks = prices[TICKERS + [MARKET]].dropna()
    returns = stocks.pct_change(fill_method=None).dropna()
    annual_rate = prices[RISK_FREE].ffill().shift(1).reindex(returns.index) / 100
    return returns[TICKERS], returns[MARKET], annual_rate / TRADING_DAYS
