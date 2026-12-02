import os
from datetime import datetime, timedelta

import numpy as np
import matplotlib.pyplot as plt

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment

from alpaca.trading.client import TradingClient


# ============================================================
# CONFIGURATION
# ============================================================

MODE = "backtest"          # "backtest" or "live"
PAPER_TRADING = True

TICKER = "AAPL"
INITIAL_CAPITAL = 10_000

BACKTEST_START = datetime(2020, 1, 1)
BACKTEST_END = datetime(2025, 1, 1)


# ============================================================
# STRATEGIES
# ============================================================

def moving_average_strategy(data):
    """
    Returns the target position for every timestamp.

    1 = invested
    0 = out of stock
    """

    price = data["close"]

    data["SMA_20"] = price.rolling(20).mean()
    data["SMA_50"] = price.rolling(50).mean()

    return np.where(
        data["SMA_20"] > data["SMA_50"],
        1,
        0
    )


# Swap this to any other strategy function later.
STRATEGY = moving_average_strategy


# ============================================================
# TRADING SYSTEM
# ============================================================

class TradingSystem:

    def __init__(self, strategy):
        self.strategy = strategy

        self.data_client = StockHistoricalDataClient(
            os.environ["ALPACA_API_KEY"],
            os.environ["ALPACA_SECRET_KEY"]
        )

        self.trading_client = TradingClient(
            os.environ["ALPACA_API_KEY"],
            os.environ["ALPACA_SECRET_KEY"],
            paper=PAPER_TRADING
        )


    def backtest(self, ticker, start, end, initial_capital):
        """Run the complete historical backtest."""

        request = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            adjustment=Adjustment.ALL
        )

        data = self.data_client.get_stock_bars(request).df

        if "symbol" in data.index.names:
            data = data.xs(ticker, level="symbol")

        data = data.dropna()

        price = data["close"]

        # Generate target positions using the selected strategy
        data["Position"] = self.strategy(data)

        # Daily stock return
        data["Stock_Return"] = price.pct_change()

        # Apply yesterday's position to today's return
        data["Strategy_Return"] = (
            data["Position"].shift(1)
            * data["Stock_Return"]
        )

        # Strategy equity curve
        data["Equity"] = (
            initial_capital
            * (1 + data["Strategy_Return"].fillna(0)).cumprod()
        )

        # Buy & hold equity curve
        data["Buy_Hold"] = (
            initial_capital
            * (1 + data["Stock_Return"].fillna(0)).cumprod()
        )

        final_strategy_value = data["Equity"].iloc[-1]
        final_buy_hold_value = data["Buy_Hold"].iloc[-1]

        strategy_return = (
            final_strategy_value / initial_capital - 1
        )

        buy_hold_return = (
            final_buy_hold_value / initial_capital - 1
        )

        print(f"Initial capital: ${initial_capital:,.2f}")
        print(f"Strategy value:  ${final_strategy_value:,.2f}")
        print(f"Buy & hold:      ${final_buy_hold_value:,.2f}")
        print(f"Strategy return: {strategy_return:.2%}")
        print(f"Buy & hold:      {buy_hold_return:.2%}")

        return data


    def plot_results(self, data, ticker):
        """Plot strategy performance against buy & hold."""

        dates = data.index

        plt.figure(figsize=(12, 6))

        plt.plot(
            dates,
            data["Equity"],
            label="Strategy"
        )

        plt.plot(
            dates,
            data["Buy_Hold"],
            label="Buy & Hold"
        )

        plt.title(f"{ticker} Backtest")
        plt.xlabel("Date")
        plt.ylabel("Portfolio Value")

        plt.legend()
        plt.grid()
        plt.show()


    def make_trading_decision(self, data):
        """
        Generate the latest target position.

        This is the interface between the strategy and live execution.
        TradingClient can later be used here to submit the required order.
        """

        position = self.strategy(data)[-1]

        print(f"Target position: {position}")

        return position


# ============================================================
# PROGRAM
# ============================================================

if __name__ == "__main__":

    system = TradingSystem(STRATEGY)

    if MODE == "backtest":

        data = system.backtest(
            TICKER,
            BACKTEST_START,
            BACKTEST_END,
            INITIAL_CAPITAL
        )

        system.plot_results(data, TICKER)

    elif MODE == "live":

        end = datetime.now()
        start = end - timedelta(days=100)

        request = StockBarsRequest(
            symbol_or_symbols=TICKER,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            adjustment=Adjustment.ALL
        )

        data = system.data_client.get_stock_bars(request).df

        if "symbol" in data.index.names:
            data = data.xs(TICKER, level="symbol")

        data = data.dropna()

        system.make_trading_decision(data)

    else:
        raise ValueError("MODE must be 'backtest' or 'live'")