SECTORS = {
    "Technology": ["AAPL", "MSFT", "IBM", "ORCL", "INTC"],
    "Health Care": ["JNJ", "PFE", "MRK", "ABT", "UNH"],
    "Financials": ["JPM", "WFC", "BRK-B", "BAC", "C"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "OXY"],
    "Utilities": ["NEE", "DUK", "SO", "D", "EXC"],
    "Consumer Staples": ["PG", "WMT", "KO", "PEP", "PM"],
    "Consumer Discretionary": ["AMZN", "HD", "MCD", "NKE", "LOW"],
    "Industrials": ["GE", "UNP", "MMM", "CAT", "BA"],
    "Materials": ["LIN", "ECL", "APD", "NEM", "FCX"],
    "Communication": ["VZ", "T", "GOOGL", "CMCSA", "DIS"],
    "Real Estate": ["SPG", "AMT", "PSA", "VTR", "PLD"],
}
TICKERS = [t for ts in SECTORS.values() for t in ts]
SECTOR_OF = {t: s for s, ts in SECTORS.items() for t in ts}
MARKET = "^SP500TR"
RISK_FREE = "^IRX"
START = "2012-01-01"
END = "2026-01-01"
