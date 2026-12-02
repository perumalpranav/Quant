from abc import ABC, abstractmethod


class Strategy(ABC):

    warmup = 0

    @abstractmethod
    def generate_signals(self, data):
        """
        Generate target positions.

        1 = Invested
        0 = Out of stock
        """
        pass