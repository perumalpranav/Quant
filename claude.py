import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import matplotlib.pyplot as plt

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce


@dataclass
class Config:
    ticker: str = "AAPL"
    mode: str = "backtest"                  # "backtest" or "live"
    initial_capital: float = 10_000
    start: datetime = datetime(2020, 1, 1)  # Backtest window
    end: datetime = datetime(2025, 1, 1)
    paper: bool = True                      # Live mode: True = paper account, False = real money


# ---------------------------------------------------------------- Strategies

class Strategy(ABC):
    warmup = 0  # Bars of history needed before the first valid signal

    @abstractmethod
    def generate_signals(self, data):
        """Add a "Position" column (1 = invested, 0 = out) to data and return it."""


class MovingAverageCrossover(Strategy):
    def __init__(self, short=20, long=50):
        self.short = short
        self.long = long
        self.warmup = long

    def generate_signals(self, data):
        price = data["close"]

        #20 & 50 day moving average
        data[f"SMA_{self.short}"] = price.rolling(self.short).mean()
        data[f"SMA_{self.long}"] = price.rolling(self.long).mean()

        # Position (the trading signal) - (NOTE: Nothing about number of stocks here)
        # 1 = invested in stock
        # 0 = out of stock
        data["Position"] = np.where(
            data[f"SMA_{self.short}"] > data[f"SMA_{self.long}"],
            1,
            0
        )
        return data


# ---------------------------------------------------------------------- Data

def get_bars(client, ticker, start, end=None):
    #Data Comes with open, high, low, close, volume, trade_count, vwap
    bars = client.get_stock_bars(
        StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            adjustment=Adjustment.ALL  #Split + dividend adjusted
        )
    ).df

    #Drops the symbol level of the index and days market is not open
    return bars.droplevel("symbol").dropna()


# ------------------------------------------------------------------- Engines

class Backtester:
    def __init__(self, strategy, config):
        self.strategy = strategy
        self.config = config

    def run(self, data):
        data = self.strategy.generate_signals(data.copy())
        capital = self.config.initial_capital

        #Calculate percent change for every day using this strategy
        data["Stock_Return"] = data["close"].pct_change()

        data["Strategy_Return"] = (
            data["Position"].shift(1) #Shift position by one day so signal today affects tomorrow
            * data["Stock_Return"] #Multiply by stock return to 'realize' the benefit based on if the stock is held
        )

        #Strategy Return Calculations
        data["Equity"] = capital * (1 + data["Strategy_Return"].fillna(0)).cumprod()

        #Buy and Hold Return Calculations
        data["Buy_Hold"] = capital * (1 + data["Stock_Return"].fillna(0)).cumprod()

        #Calculate return numbers to print
        final_strategy_value = data["Equity"].iloc[-1]
        final_buy_hold_value = data["Buy_Hold"].iloc[-1]

        strategy_return = (final_strategy_value / capital - 1)
        buy_hold_return = (final_buy_hold_value / capital - 1)

        print(f"Initial capital: ${capital:,.2f}")
        print(f"Strategy value:  ${final_strategy_value:,.2f}")
        print(f"Buy & hold:      ${final_buy_hold_value:,.2f}")

        print(f"Strategy return:  {strategy_return:.2%}")
        print(f"Buy & hold:       {buy_hold_return:.2%}")

        return data

    def plot(self, data):
        plt.figure(figsize=(12, 6))

        plt.plot(data.index, data["Equity"], label="Moving Average Strategy")
        plt.plot(data.index, data["Buy_Hold"], label="Buy & Hold")

        plt.title(f"{self.config.ticker} Backtest")
        plt.xlabel("Date")
        plt.ylabel("Portfolio Value")

        plt.legend()
        plt.grid()

        plt.show()


class LiveTrader:
    def __init__(self, strategy, config, trading_client):
        self.strategy = strategy
        self.config = config
        self.trading_client = trading_client

    def run(self, data):
        data = self.strategy.generate_signals(data.copy())
        ticker = self.config.ticker

        target = int(data["Position"].iloc[-1])  #Latest signal = target position
        held = any(p.symbol == ticker for p in self.trading_client.get_all_positions())

        if target == 1 and not held:
            self.trading_client.submit_order(
                MarketOrderRequest(
                    symbol=ticker,
                    notional=self.config.initial_capital,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY
                )
            )
            print(f"BUY ${self.config.initial_capital:,.2f} of {ticker}")
        elif target == 0 and held:
            self.trading_client.close_position(ticker)
            print(f"SELL {ticker}")
        else:
            print(f"HOLD {ticker} (target={target}, held={held})")


# ---------------------------------------------------------------------- Main

def main():
    config = Config(mode="backtest")
    strategy = MovingAverageCrossover(short=20, long=50)

    key = os.environ["ALPACA_API_KEY"]
    secret = os.environ["ALPACA_SECRET_KEY"]
    data_client = StockHistoricalDataClient(key, secret)

    if config.mode == "backtest":
        data = get_bars(data_client, config.ticker, config.start, config.end)
        backtester = Backtester(strategy, config)
        backtester.plot(backtester.run(data))

    elif config.mode == "live":
        start = datetime.now() - timedelta(days=strategy.warmup * 2)  #Calendar days > trading days
        data = get_bars(data_client, config.ticker, start)
        trading_client = TradingClient(key, secret, paper=config.paper)
        LiveTrader(strategy, config, trading_client).run(data)

    else:
        raise ValueError(f"Unknown mode: {config.mode}")


if __name__ == "__main__":
    main()