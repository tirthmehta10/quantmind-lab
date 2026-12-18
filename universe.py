"""
The movers universe.

Why a fixed list rather than a live screener
-------------------------------------------
Free "top gainers" screeners are the flakiest endpoints in retail finance: they
change shape without notice, rate-limit hard, and routinely surface $40m
micro-caps that mean nothing to a group of friends. A curated large-cap
universe gives movers that are (a) always computable from the same batch
download we already make, and (b) actually recognisable — "NVDA -4%" is a
useful sentence, "GLTO +180%" is not.

~130 names covers roughly 75% of S&P 500 market cap plus the mega-cap names
people actually talk about. Edit freely; nothing else depends on its contents.
"""

from __future__ import annotations

MOVERS_UNIVERSE: list[str] = [
    # --- Mega-cap tech ---
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "AVGO", "TSLA", "ORCL",
    "CRM", "AMD", "ADBE", "NFLX", "CSCO", "INTC", "QCOM", "TXN", "IBM", "NOW",
    "INTU", "AMAT", "MU", "LRCX", "KLAC", "PANW", "SNOW", "PLTR", "UBER",
    "ABNB", "SHOP", "SMCI", "ARM", "DELL", "HPQ", "ADI", "MRVL", "CRWD",
    # --- Financials ---
    "BRK-B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "C", "AXP", "SCHW",
    "BLK", "SPGI", "CB", "PGR", "COF", "PYPL", "COIN",
    # --- Health care ---
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "PFE", "DHR", "AMGN",
    "BMY", "GILD", "CVS", "ISRG", "VRTX", "REGN", "MDT",
    # --- Consumer ---
    "WMT", "COST", "PG", "HD", "KO", "PEP", "MCD", "NKE", "SBUX", "TGT",
    "LOW", "TJX", "BKNG", "CMG", "DIS", "MO", "PM", "MDLZ", "CL", "KMB",
    "GM", "F", "LULU", "DG",
    # --- Industrials / transport ---
    "CAT", "BA", "HON", "GE", "UNP", "UPS", "RTX", "LMT", "DE", "MMM",
    "ETN", "EMR", "FDX", "NOC", "GD", "CSX", "WM",
    # --- Energy / materials ---
    "XOM", "CVX", "COP", "SLB", "EOG", "PSX", "MPC", "VLO", "OXY", "KMI",
    "LIN", "APD", "SHW", "FCX", "NEM", "NUE", "DOW",
    # --- Communication / media ---
    "T", "VZ", "TMUS", "CMCSA", "WBD", "EA", "SPOT", "RBLX",
    # --- Utilities / real estate / staples defensives ---
    "NEE", "DUK", "SO", "AEP", "D", "AMT", "PLD", "EQIX", "SPG", "O",
]
