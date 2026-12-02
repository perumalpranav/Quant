import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates    

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

load_dotenv()

# =============================================================================
# STRATEGIES
#
# Contract: strategy(data) -> target positions aligned to data.index
#           (1 = invested, 0 = out). `data` is the Alpaca bars DataFrame
#           (lowercase open, high, low, close, volume, ...).
#
# Keep this section free of Alpaca / TradingSystem imports. To move a strategy
# to its own file, cut it out as-is, e.g. strategies/moving_average.py, then:
#   from strategies.moving_average import moving_average_crossover
# =============================================================================

def moving_average_crossover(data, short=20, long=100):
    price = data["close"]

    #20 & 50 day moving average
    sma_short = price.rolling(short).mean()
    sma_long = price.rolling(long).mean()

    # Position (the trading signal) - (NOTE: Nothing about number of stocks here)
    # 1 = invested in stock
    # 0 = out of stock
    return (sma_short > sma_long).astype(int)


# =============================================================================
# TRADING SYSTEM
# =============================================================================

class TradingSystem:

    def __init__(self, strategy, paper=True):
        self.strategy = strategy
        self.paper = paper  # True = paper account, False = real money

        self._key = os.environ["ALPACA_API_KEY"]
        self._secret = os.environ["ALPACA_SECRET_KEY"]

        self.data_client = StockHistoricalDataClient(self._key, self._secret)
        self._trading_client = None

    @property
    def trading_client(self):
        #Created on first use, so backtests never touch the trading account
        if self._trading_client is None:
            self._trading_client = TradingClient(self._key, self._secret, paper=self.paper)
        return self._trading_client

    # ----------------------------------------------------------------- Shared

    def get_bars(self, ticker, start, end=None):
        #Data Comes with open, high, low, close, volume, trade_count, vwap
        bars = self.data_client.get_stock_bars(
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

    def generate_positions(self, data):
        #Single point where the strategy is called, so backtest and live always match
        return pd.Series(self.strategy(data), index=data.index)

    # ------------------------------------------------------------ Historical

    def backtest(self, ticker, start, end, initial_capital):
        """Run the complete historical backtest."""
        data = self.get_bars(ticker, start, end)

        #Uses closing price
        price = data["close"]

        data["Position"] = self.generate_positions(data)

        #Calculate percent change for every day using this strategy
        data["Stock_Return"] = price.pct_change()

        data["Strategy_Return"] = (
            data["Position"].shift(1) #Shift position by one day so signal today affects tomorrow
            * data["Stock_Return"] #Multiply by stock return to 'realize' the benefit based on if the stock is held
        )

        #Strategy Return Calculations
        data["Equity"] = (
            initial_capital
            * (1 + data["Strategy_Return"].fillna(0)).cumprod()
        )

        #Buy and Hold Return Calculations
        data["Buy_Hold"] = (
            initial_capital
            * (1 + data["Stock_Return"].fillna(0)).cumprod()
        )

        #Calculate return numbers to print
        final_strategy_value = data["Equity"].iloc[-1]
        final_buy_hold_value = data["Buy_Hold"].iloc[-1]

        strategy_return = (final_strategy_value / initial_capital - 1)
        buy_hold_return = (final_buy_hold_value / initial_capital - 1)

        #TODO: Perhaps output the strategy used, and the parameters that were set

        print(f"Initial capital: ${initial_capital:,.2f}")
        print(f"Strategy value:  ${final_strategy_value:,.2f}")
        print(f"Buy & hold:      ${final_buy_hold_value:,.2f}")

        print(f"Strategy return:  {strategy_return:.2%}")
        print(f"Buy & hold:       {buy_hold_return:.2%}")

        return data

    def plot_results(self, data, ticker):
        """Plot strategy performance against buy & hold."""
        plt.figure(figsize=(12, 6))

        plt.plot(data.index, data["Equity"], label="Strategy")
        plt.plot(data.index, data["Buy_Hold"], label="Buy & Hold")

        ax = plt.gca()
        ax.format_xdata = mdates.DateFormatter("%m-%d-%y")  #Full date on hover
        ax.format_ydata = lambda y: f"${y:,.2f}"            #No scientific notation on hover

        plt.title(f"{ticker} Backtest")
        plt.xlabel("Date")
        plt.ylabel("Portfolio Value")

        plt.legend()
        plt.grid()

        plt.show()

    # ------------------------------------------------------------------ Live

    def make_trading_decision(self, ticker, lookback_days=365):
        """
        Latest target position from recent data (1 = invested, 0 = out).
        Places no orders. lookback_days is in calendar days and must cover the
        longest window the strategy uses.
        """
        start = datetime.now() - timedelta(days=lookback_days)
        data = self.get_bars(ticker, start)

        target = int(self.generate_positions(data).iloc[-1])
        print(f"Target position for {ticker}: {target}")

        return target

    def execute_trade(self, ticker, target, capital):
        """Move the account toward the target position."""
        held = any(p.symbol == ticker for p in self.trading_client.get_all_positions())

        if target == 1 and not held:
            self.trading_client.submit_order(
                MarketOrderRequest(
                    symbol=ticker,
                    notional=capital,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY
                )
            )
            print(f"BUY ${capital:,.2f} of {ticker}")
        elif target == 0 and held:
            self.trading_client.close_position(ticker)
            print(f"SELL {ticker}")
        else:
            print(f"HOLD {ticker} (target={target}, held={held})")


if __name__ == "__main__":
    RUN_LIVE = False  # False = historical backtest, True = trade (paper account by default)

    TICKER = "IBM"
    INITIAL_CAPITAL = 10_000

    system = TradingSystem(moving_average_crossover)

    if not RUN_LIVE:
        data = system.backtest(TICKER, datetime(2020, 1, 1), datetime(2026, 1, 1), INITIAL_CAPITAL)
        system.plot_results(data, TICKER)
    else:
        target = system.make_trading_decision(TICKER)
        system.execute_trade(TICKER, target, INITIAL_CAPITAL)