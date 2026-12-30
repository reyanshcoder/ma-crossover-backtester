import pandas as pd
import pytest
from metrics import max_drawdown, total_return, cagr, annualized_volatility, sharpe_ratio
from backtest import build_equity_curves

def test_max_drawdown_uses_previous_peak():
    equity = pd.Series([100, 120, 90, 110])
    assert max_drawdown(equity) == pytest.approx(-0.25)

def test_total_return():
    equity = pd.Series([10000, 11000, 12500])
    assert total_return(equity) == pytest.approx(0.25)

def test_cagr_over_two_years():
    equity = pd.Series([10000, 11000, 12100])
    assert cagr(equity, 2) == pytest.approx(0.10)

def test_annualized_volatility():
    daily_returns = pd.Series([-0.01, 0.00, 0.01])
    assert annualized_volatility(daily_returns) == pytest.approx(0.158745)

def test_sharpe_ratio():
    daily_returns = pd.Series([0.00, 0.01, 0.02])
    assert sharpe_ratio(daily_returns) == pytest.approx(15.874508)

def test_equity_curves_with_zero_fees():
    data = pd.DataFrame({
        "ma_short": [102, 104, 105],
        "ma_long": [100, 101, 102],
        "signal": [1, 1, 1],
        "ret": [0.0, 0.10, -0.10],
        "strategy_ret": [0.0, 0.10, -0.10],
    })

    result = build_equity_curves(data, initial_capital = 10000, cost = 0)
    expected = [10000, 11000, 9900]

    for column in ["strategy_equity", "strategy_equity_net",
                   "buy_hold_equity", "buy_hold_equity_net"]:
        assert result[column].tolist() == pytest.approx(expected)