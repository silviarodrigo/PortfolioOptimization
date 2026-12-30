import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

DAYS = 252


def var(returns, alpha=0.95):
    losses = np.sort(-np.asarray(returns))
    return losses[int(np.ceil(alpha * len(losses) - 1e-9)) - 1]


def cvar(returns, alpha=0.95):
    losses = -np.asarray(returns)
    zeta = var(returns, alpha)
    return zeta + np.maximum(losses - zeta, 0).mean() / (1 - alpha)


def evar(returns, alpha=0.95):
    losses = -np.asarray(returns)
    scale = losses.std()

    def bound(log_z):
        z = scale * np.exp(log_z)
        return z * (logsumexp(losses / z) - np.log(len(losses) * (1 - alpha)))

    return minimize_scalar(bound, bounds=(-6, 6), method="bounded").fun


def max_drawdown(returns):
    wealth = np.concatenate([[1.0], np.cumprod(1 + np.asarray(returns))])
    return (1 - wealth / np.maximum.accumulate(wealth)).max()


def sharpe(returns, rf):
    return (returns - rf).mean() * DAYS / (returns.std() * np.sqrt(DAYS))


def sortino(returns, rf):
    excess = returns - rf
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return excess.mean() * DAYS / (downside * np.sqrt(DAYS))


def beta(returns, market):
    return np.cov(returns, market)[0, 1] / market.var()


def evaluate(returns, market, rf):
    return pd.Series(
        {
            "Annual return": (1 + returns).prod() ** (DAYS / len(returns)) - 1,
            "Volatility": returns.std() * np.sqrt(DAYS),
            "Sharpe": sharpe(returns, rf),
            "Sortino": sortino(returns, rf),
            "Beta": beta(returns, market),
            "Max drawdown": max_drawdown(returns),
            "VaR 95%": var(returns),
            "CVaR 95%": cvar(returns),
            "EVaR 95%": evar(returns),
        }
    )


def sharpe_difference_interval(a, b, rf, block=21, samples=5000, seed=0):
    x, y = (a - rf).values, (b - rf).values
    n = len(x)
    rng = np.random.default_rng(seed)
    differences = np.empty(samples)
    for i in range(samples):
        starts = rng.integers(0, n, int(np.ceil(n / block)))
        rows = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        differences[i] = x[rows].mean() / x[rows].std() - y[rows].mean() / y[rows].std()
    return np.percentile(differences * np.sqrt(DAYS), [2.5, 97.5])
