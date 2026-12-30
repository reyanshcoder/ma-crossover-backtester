import pandas as pd

def build_equity_curves(df, initial_capital = 10000, cost = 0.001):
    results = df.dropna(subset = ["ma_short", "ma_long"]).copy()
    first_date = results.index[0]
    results.loc[first_date, ["ret", "strategy_ret"]] = 0.0

    results["strategy_equity"] = initial_capital * (1 + results["strategy_ret"]).cumprod()
    results["buy_hold_equity"] = initial_capital * (1 + results["ret"]).cumprod()

    previous_signal = results["signal"].shift(1).fillna(0)
    results["trade_action"] = results["signal"] - previous_signal

    strategy_fee = results["trade_action"].abs() * cost
    buy_hold_fee = pd.Series(0.0, index=results.index)
    buy_hold_fee.iloc[0] = cost

    strategy_growth = (1 + results["strategy_ret"]) * (1 - strategy_fee)
    buy_hold_growth = (1 + results["ret"]) * (1 - buy_hold_fee)

    results["strategy_equity_net"] = initial_capital * strategy_growth.cumprod()
    results["buy_hold_equity_net"] = initial_capital * buy_hold_growth.cumprod()

    return results