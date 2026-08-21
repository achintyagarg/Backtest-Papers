"""Which tickers exist / get downloaded.

``StaticUniverse`` is the V1: a fixed list. The point of the interface is that a future
``HistoricalUniverse`` (point-in-time index membership, survivorship-free) can replace it
without changing anything downstream -- callers only depend on ``get_symbols()``.
"""
from __future__ import annotations


class StaticUniverse:
    def __init__(self, symbols):
        self.symbols = list(symbols)

    def get_symbols(self):
        return list(self.symbols)


# A hard-coded set of large, liquid US names so deciles (~9 stocks each) are meaningful.
# NOTE: survivorship-biased -- these are firms still large/listed today.
DEFAULT_LIQUID = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "JPM", "JNJ", "V",
    "PG", "UNH", "HD", "MA", "XOM", "BAC", "DIS", "ADBE", "CRM", "NFLX",
    "CMCSA", "PFE", "KO", "PEP", "CSCO", "INTC", "VZ", "T", "ABT", "MRK",
    "WMT", "CVX", "MCD", "WFC", "NKE", "TXN", "QCOM", "COST", "AMGN", "IBM",
    "GE", "CAT", "MMM", "GS", "AXP", "BA", "HON", "UNP", "LMT", "SBUX",
    "GILD", "MDT", "BLK", "MO", "BMY", "C", "USB", "LOW", "SCHW", "DE",
    "ADP", "ISRG", "TMO", "DHR", "SYK", "INTU", "MS", "SO", "DUK", "NEE",
    "ITW", "EMR", "APD", "NSC", "CSX", "FDX", "UPS", "GD", "NOC", "RTX",
    "TGT", "TJX", "CL", "KMB", "GIS", "AMT", "SPG", "O",
]
