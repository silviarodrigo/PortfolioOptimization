# Portfolio optimization: Markowitz vs. CVaR

Simulation part of the final degree project. It compares Markowitz and CVaR portfolios with two naive methods, using 55 US companies from 11 sectors (2012-2025, Yahoo Finance).

## Notebooks

| Notebook | Contents |
|---|---|
| `01_data` | Companies, prices, descriptive statistics and correlations |
| `02_markowitz` | Efficient frontier, sector weights, closed form vs. long-only |
| `03_cvar` | Rockafellar-Uryasev linear program and comparison with Markowitz |
| `04_backtest` | Out-of-sample evaluation against the naive methods, robustness and conclusions |
| `05_timing` | Computation time of Markowitz, CVaR and VaR (run it on its own, about 2 minutes) |

## Main result

Out of sample (April 2015 - December 2025):

| | Annual return | Volatility | Sharpe | Sortino | Max drawdown | Daily CVaR 95% |
|---|---|---|---|---|---|---|
| Markowitz min risk | 8.1% | 14.4% | 0.48 | 0.66 | 35.2% | 2.08% |
| Markowitz target | 8.1% | 14.4% | 0.47 | 0.66 | 34.2% | 2.10% |
| Markowitz max ratio | 12.5% | 18.7% | 0.62 | 0.88 | 33.3% | 2.77% |
| CVaR min risk | 8.8% | 14.5% | 0.51 | 0.72 | 33.4% | 2.08% |
| CVaR target | 9.3% | 14.5% | 0.55 | 0.77 | 33.0% | 2.09% |
| CVaR max ratio | 12.7% | 19.0% | 0.62 | 0.88 | 35.0% | 2.77% |
| Naive: best asset | 18.8% | 33.5% | 0.62 | 0.91 | 51.3% | 4.88% |
| Naive: random (median of 1,000) | 13.1% | 17.0% | 0.69 | 0.97 | 36.1% | 2.52% |
| Reference: equal weight (1/N) | 13.1% | 16.8% | 0.70 | 0.98 | 36.0% | 2.50% |

The minimum-risk portfolios reduce risk, but no optimized portfolio beats the random median on Sharpe. Maximum ratio matches "best asset" with much less risk. The Sharpe differences with "best asset" and equal weight are not statistically significant.

## How to run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Prices are downloaded the first time and stored in `data/` (not uploaded to GitHub). Yahoo can revise its data, so the last decimals may change. Tests: `python -m pytest`.

## Code

| File | Contents |
|---|---|
| `src/universe.py` | Companies, sectors and dates |
| `src/data.py` | Download and returns |
| `src/optimizers.py` | Markowitz (QP), CVaR (LP) and naive methods |
| `src/metrics.py` | Sharpe, Sortino, Beta, Max Drawdown, VaR, CVaR, EVaR |
| `src/backtest.py` | Quarterly rebalancing with a rolling window |
| `src/plots.py` | Chart style |
