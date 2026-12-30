import cvxpy as cp
import numpy as np
import pandas as pd


def _solve(objective, constraints, w, columns):
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Solver finished with status {problem.status}")
    weights = np.where(w.value < 1e-5, 0, w.value)
    return pd.Series(weights / weights.sum(), index=columns)


def _long_only(w, mu, target):
    constraints = [cp.sum(w) == 1, w >= 0]
    if target is not None:
        constraints.append(mu @ w >= target)
    return constraints


def min_variance(returns, target=None):
    w = cp.Variable(returns.shape[1])
    sigma = cp.psd_wrap(returns.cov().values * 252)
    constraints = _long_only(w, returns.mean().values * 252, target)
    return _solve(cp.quad_form(w, sigma) / 2, constraints, w, returns.columns)


def min_cvar(returns, target=None, alpha=0.95):
    J, n = returns.shape
    w, zeta, u = cp.Variable(n), cp.Variable(), cp.Variable(J)
    losses = -100 * returns.values @ w
    constraints = _long_only(w, returns.mean().values * 252, target)
    constraints += [u >= losses - zeta, u >= 0]
    objective = zeta + cp.sum(u) / (J * (1 - alpha))
    return _solve(objective, constraints, w, returns.columns)


def closed_form_markowitz(returns, target):
    mu = returns.mean().values * 252
    ones = np.ones(len(mu))
    inv = np.linalg.inv(returns.cov().values * 252)
    A = np.array([[mu @ inv @ mu, mu @ inv @ ones], [ones @ inv @ mu, ones @ inv @ ones]])
    lam, gamma = np.linalg.solve(A, [target, 1])
    return pd.Series(inv @ (lam * mu + gamma * ones), index=returns.columns)


def average_return_target(returns):
    return returns.mean().mean() * 252


def markowitz_target(returns):
    return min_variance(returns, average_return_target(returns))


def cvar_target(returns):
    return min_cvar(returns, average_return_target(returns))


def best_asset(returns):
    weights = pd.Series(0.0, index=returns.columns)
    weights[returns.mean().idxmax()] = 1.0
    return weights


def random_weights(n_assets, n_portfolios, seed):
    return np.random.default_rng(seed).dirichlet(np.ones(n_assets), n_portfolios)


def _max_ratio(returns, rf, risk, constraints, y):
    excess = returns.mean().values * 252 - rf
    if excess.max() <= 0:
        raise RuntimeError("No asset beats the risk-free rate in this window")
    constraints = [*constraints, excess @ y == 1, y >= 0]
    return _solve(risk, constraints, y, returns.columns)


def max_sharpe(returns, rf):
    y = cp.Variable(returns.shape[1])
    sigma = cp.psd_wrap(returns.cov().values * 252)
    return _max_ratio(returns, rf, cp.quad_form(y, sigma), [], y)


def max_return_cvar(returns, rf, alpha=0.95):
    J, n = returns.shape
    y, zeta, u = cp.Variable(n), cp.Variable(), cp.Variable(J)
    risk = zeta + cp.sum(u) / (J * (1 - alpha))
    constraints = [u >= -100 * returns.values @ y - zeta, u >= 0]
    return _max_ratio(returns, rf, risk, constraints, y)


def make_strategies(rf):
    def annual_rf(window):
        return rf.loc[window.index].mean() * 252

    return {
        "Markowitz min risk": min_variance,
        "Markowitz target": markowitz_target,
        "Markowitz max ratio": lambda r: max_sharpe(r, annual_rf(r)),
        "CVaR min risk": min_cvar,
        "CVaR target": cvar_target,
        "CVaR max ratio": lambda r: max_return_cvar(r, annual_rf(r)),
        "Naive best asset": best_asset,
    }
