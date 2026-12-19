import numpy as np
import pytest

from ml_training.investing_allocation_optimizer.utils.metrics import (
    apply_metric,
)


def test_prob_beat_benchmark_raises_without_benchmark_returns():
    returns = np.array([[0.01, 0.02], [0.03, -0.01]])
    with pytest.raises(ValueError):
        apply_metric("prob_beat_benchmark", returns, 12.0)


def test_prob_beat_benchmark_counts_strictly_higher_terminal_wealth():
    # Path 0 beats, path 1 ties, path 2 loses, path 3 beats.
    portfolio = np.array(
        [
            [0.10, 0.05, 0.00, 0.20],
            [0.10, 0.05, 0.00, 0.00],
        ]
    )
    benchmark = np.full((2, 4), 0.05)
    result = apply_metric(
        "prob_beat_benchmark",
        portfolio,
        12.0,
        benchmark_returns=benchmark,
    )
    assert result == pytest.approx(0.5)


def test_sharpe_returns_neg_inf_when_volatility_is_zero():
    returns = np.full((4, 2), 0.01)
    assert apply_metric("sharpe", returns, 12.0) == float("-inf")


def test_sortino_returns_neg_inf_when_downside_std_is_zero():
    returns = np.array(
        [
            [0.01, 0.02],
            [0.03, 0.00],
            [0.02, 0.04],
        ]
    )
    assert apply_metric("sortino", returns, 12.0) == float("-inf")


def test_cagr_returns_neg_inf_when_horizon_is_zero():
    returns = np.empty((0, 2), dtype=float)
    assert apply_metric("cagr", returns, 12.0) == float("-inf")


def test_cvar_5_averages_terminal_returns_at_or_below_p5():
    # 21 single-period paths: 5th percentile lands at index 1 (-0.20),
    # so the tail at or below p5 is [-0.30, -0.20] with mean -0.25.
    returns = np.array([[-0.30, -0.20] + [0.05] * 19])
    assert apply_metric("p5_terminal", returns, 12.0) == pytest.approx(-0.20)
    assert apply_metric("cvar_5", returns, 12.0) == pytest.approx(-0.25)
