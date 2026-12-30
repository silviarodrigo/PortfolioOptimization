import numpy as np
import pandas as pd
import pytest
from pypfopt import EfficientCVaR, EfficientFrontier

from src import backtest, data, metrics, optimizers
from src.universe import MARKET, RISK_FREE, TICKERS


@pytest.fixture
def returns():
    rng = np.random.default_rng(1)
    common = rng.standard_t(4, (900, 1)) * 0.006
    data = 0.0004 + common + rng.standard_t(4, (900, 5)) * np.linspace(0.004, 0.012, 5)
    return pd.DataFrame(data, index=pd.bdate_range("2015-01-01", periods=900), columns=list("ABCDE"))


def test_thesis_five_scenario_example():
    returns = -np.array([10, 20, 30, 40, 50])
    assert metrics.var(returns, 0.8) == 40
    assert metrics.cvar(returns, 0.8) == pytest.approx(50)


def test_thesis_two_asset_example():
    a, b = np.array([1, 1, -1, -1]), np.array([1, -1, 1, -1])
    returns = pd.DataFrame({"Bonds": a * np.sqrt(0.02), "Stocks": b * np.sqrt(0.04)})
    assert optimizers.min_variance(returns).values == pytest.approx([2 / 3, 1 / 3], abs=1e-4)


def test_risk_measures_are_ordered(returns):
    r = returns["A"]
    assert metrics.var(r) <= metrics.cvar(r) <= metrics.evar(r) <= -r.min() + 1e-9


def test_markowitz_matches_pypfopt(returns):
    reference = EfficientFrontier(returns.mean() * 252, returns.cov() * 252)
    reference.min_volatility()
    expected = pd.Series(reference.clean_weights())
    assert optimizers.min_variance(returns).values == pytest.approx(expected.values, abs=1e-3)


def test_max_sharpe_matches_pypfopt(returns):
    reference = EfficientFrontier(returns.mean() * 252, returns.cov() * 252)
    reference.max_sharpe(risk_free_rate=0.01)
    expected = pd.Series(reference.clean_weights())
    assert optimizers.max_sharpe(returns, 0.01).values == pytest.approx(expected.values, abs=1e-3)


def test_cvar_matches_pypfopt(returns):
    reference = EfficientCVaR(returns.mean() * 252, returns, beta=0.95)
    reference.min_cvar()
    expected = returns @ pd.Series(reference.clean_weights())
    assert metrics.cvar(returns @ optimizers.min_cvar(returns)) == pytest.approx(
        metrics.cvar(expected), rel=1e-3
    )


def test_max_return_cvar_beats_random_portfolios(returns):
    def ratio(w):
        r = returns.values @ w
        return (r.mean() * 252 - 0.01) / metrics.cvar(r)

    best = ratio(optimizers.max_return_cvar(returns, 0.01).values)
    assert best >= max(ratio(w) for w in optimizers.random_weights(5, 2000, 0)) - 1e-6


def test_closed_form_meets_both_constraints(returns):
    w = optimizers.closed_form_markowitz(returns, 0.15)
    assert w.sum() == pytest.approx(1)
    assert w @ returns.mean() * 252 == pytest.approx(0.15)


def test_strategy_only_sees_the_past(returns):
    seen = []

    def spy(window):
        seen.append(window.index[-1])
        return optimizers.best_asset(window)

    daily, weights, _ = backtest.run_backtest(returns, spy, window=250)
    assert all(last < date for last, date in zip(seen, weights.index))
    assert daily.index.equals(returns.loc[weights.index[0] :].index)


def test_drawdown_counts_a_loss_on_the_first_day():
    assert metrics.max_drawdown([-0.2, 0.1]) == pytest.approx(0.2)


def test_fixed_weights_match_the_general_backtest(returns):
    w = pd.Series(optimizers.random_weights(5, 1, 3)[0], index=returns.columns)
    slow, _, _ = backtest.run_backtest(returns, lambda _: w, window=250, cost=0.001)
    fast = backtest.run_fixed_weights(returns, [w.values], window=250, cost=0.001)
    assert fast[0].values == pytest.approx(slow.values)


def test_performance_ratios_match_their_definitions():
    r = pd.Series([0.03, -0.01, 0.02, -0.02])
    rf = pd.Series([0.001] * 4)
    market = pd.Series([0.02, -0.01, 0.01, -0.02])
    excess = 0.005 - 0.001
    deviation = np.sqrt((0.025**2 + 0.015**2 + 0.015**2 + 0.025**2) / 3)
    downside = np.sqrt((0.011**2 + 0.021**2) / 4)
    assert metrics.sharpe(r, rf) == pytest.approx(excess / deviation * np.sqrt(252))
    assert metrics.sortino(r, rf) == pytest.approx(excess / downside * np.sqrt(252))
    assert metrics.beta(2 * market + 0.01, market) == pytest.approx(2)
    assert metrics.beta(r, market) == pytest.approx(0.0013 / 0.0010)


@pytest.mark.parametrize("strategy", [optimizers.markowitz_target, optimizers.cvar_target])
def test_target_portfolios_reach_the_average_return(returns, strategy):
    returns = returns + np.linspace(0, 0.001, 5)
    achieved = strategy(returns) @ returns.mean() * 252
    assert achieved >= optimizers.average_return_target(returns) - 1e-4


def test_risk_free_rate_is_the_one_known_the_day_before(monkeypatch):
    dates = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame(100.0, index=dates, columns=TICKERS + [MARKET])
    prices[RISK_FREE] = [1.0, 2.0, 3.0, 4.0]
    monkeypatch.setattr(data, "load_prices", lambda: prices)
    _, _, rf = data.load_returns()
    assert (rf * 252).values == pytest.approx([0.01, 0.02, 0.03])


def test_strategies_receive_an_annual_risk_free_rate(returns):
    rf = pd.Series(0.03 / 252, index=returns.index)
    strategies = optimizers.make_strategies(rf)
    expected = optimizers.max_sharpe(returns, 0.03)
    assert strategies["Markowitz max ratio"](returns).values == pytest.approx(expected.values, abs=1e-6)


def test_sharpe_interval_detects_which_portfolio_is_better(returns):
    rf = pd.Series(0.0, index=returns.index)
    better, worse = returns["A"] + 0.003, returns["A"]
    low, high = metrics.sharpe_difference_interval(better, worse, rf, samples=300)
    assert 0 < low < high
    low, high = metrics.sharpe_difference_interval(worse, better, rf, samples=300)
    assert low < high < 0
