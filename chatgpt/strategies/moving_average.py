import numpy as np

from strategies.base import Strategy


class MovingAverageCrossover(Strategy):

    def __init__(self, short=20, long=50):
        self.short = short
        self.long = long
        self.warmup = long

    def generate_signals(self, data):

        data = data.copy()

        price = data["close"]

        data[f"SMA_{self.short}"] = price.rolling(self.short).mean()
        data[f"SMA_{self.long}"] = price.rolling(self.long).mean()

        data["Position"] = np.where(
            data[f"SMA_{self.short}"] > data[f"SMA_{self.long}"],
            1,
            0
        )

        return data