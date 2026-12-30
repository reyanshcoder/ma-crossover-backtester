def max_drawdown(equity):
    running_peak = equity.cummax()
    drawdown = (equity / running_peak) - 1

    return drawdown.min()

def total_return(equity):
    start_value = equity.iloc[0]
    end_value = equity.iloc[-1]

    return (end_value / start_value) - 1

def cagr(equity, years):
    start_value = equity.iloc[0]
    end_value = equity.iloc[-1]

    return (end_value/start_value)**(1/years) - 1

def annualized_volatility(daily_returns):
    return daily_returns.std() * (252 ** 0.5)

def sharpe_ratio(daily_returns, annual_rf = 0.0):
    daily_rf = (1 + annual_rf) ** (1/252) - 1
    excess_returns = daily_returns - daily_rf

    average_excess = excess_returns.mean()
    volatility = excess_returns.std()

    if volatility == 0:
        return float("nan")

    return (average_excess / volatility) * (252 ** 0.5)