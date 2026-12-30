import numpy as np
import pandas as pd


def rebalance_positions(index, window):
    quarter = index.to_period("Q")
    starts = np.flatnonzero(quarter[1:] != quarter[:-1]) + 1
    return starts[starts >= window]


def hold(returns, weights):
    growth = (1 + returns).cumprod()
    value = growth @ weights
    daily = value / value.shift(1, fill_value=1.0) - 1
    return daily, growth.iloc[-1] * weights / value.iloc[-1]


def run_backtest(returns, strategy, window=756, start=None, cost=0.0):
    positions = rebalance_positions(returns.index, window)
    if start is not None:
        positions = positions[returns.index[positions] >= start]
    ends = [*positions[1:], len(returns)]
    daily, weights, turnover = [], {}, {}
    drifted = pd.Series(0.0, index=returns.columns)
    for begin, end in zip(positions, ends):
        w = strategy(returns.iloc[begin - window : begin])
        traded = (w - drifted).abs().sum()
        period, drifted = hold(returns.iloc[begin:end], w)
        period.iloc[0] = (1 + period.iloc[0]) * (1 - cost * traded) - 1
        daily.append(period)
        weights[returns.index[begin]] = w
        turnover[returns.index[begin]] = traded / 2
    return pd.concat(daily), pd.DataFrame(weights).T, pd.Series(turnover)


def run_fixed_weights(returns, weights, window=756, start=None, cost=0.0):
    positions = rebalance_positions(returns.index, window)
    if start is not None:
        positions = positions[returns.index[positions] >= start]
    ends = [*positions[1:], len(returns)]
    target = np.asarray(weights).T
    drifted = np.zeros_like(target)
    blocks = []
    for begin, end in zip(positions, ends):
        growth = (1 + returns.iloc[begin:end]).cumprod()
        value = growth.values @ target
        previous = np.vstack([np.ones(value.shape[1]), value[:-1]])
        daily = value / previous
        daily[0] *= 1 - cost * np.abs(target - drifted).sum(axis=0)
        drifted = growth.values[-1][:, None] * target / value[-1]
        blocks.append(pd.DataFrame(daily - 1, index=growth.index))
    return pd.concat(blocks)
