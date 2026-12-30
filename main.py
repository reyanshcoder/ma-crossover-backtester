from pathlib import Path
from metrics import max_drawdown, total_return, cagr, annualized_volatility, sharpe_ratio
from backtest import build_equity_curves
import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd

START_DATE = "2021-12-16"
END_DATE = "2026-12-17"

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def net_max_drawdown(equity, initial_capital):
    starting_balance = pd.Series([initial_capital])
    full_equity = pd.concat([starting_balance, equity], ignore_index = True)
    return max_drawdown(full_equity)

def max_drawdown_date(equity):
    running_peak = equity.cummax()
    drawdown = (equity / running_peak) - 1

    return drawdown.idxmin()

def time_in_market(positions):
    return positions.mean()

def prepare_data(ticker, short_window = 20, long_window = 50):
    data = yf.download(ticker, start = START_DATE, end = END_DATE, auto_adjust = True)
    df = data[("Close", ticker)].to_frame(name = "close")

    df["ret"] = df["close"].pct_change()
    df["ma_short"] = df["close"].rolling(short_window).mean()
    df["ma_long"] = df["close"].rolling(long_window).mean()

    df["signal"] = (df["ma_short"] > df["ma_long"]).astype(int)
    df["position"] = df["signal"].shift(1).fillna(0)
    df["strategy_ret"] = df["position"] * df["ret"]

    return df

def backtest(ticker, short_window = 20, long_window = 50, cost = 0.001, initial_capital = 10000):
    data = prepare_data(ticker, short_window, long_window)
    results = build_equity_curves(data, initial_capital = initial_capital, cost = cost)
    return results

def completed_trade_stats(run, cost):
    buys = run.loc[run["trade_action"] == 1]
    sells = run.loc[run["trade_action"] == -1]

    if len(sells) == 0:
        return float("nan"), float("nan")

    wins = 0
    holding_days = []

    for i in range(len(sells)):
        entry_price = buys["close"].iloc[i]
        exit_price = sells["close"].iloc[i]

        net_growth = (exit_price / entry_price) * (1 - cost) ** 2
        if net_growth > 1:
            wins += 1

        entry_row = run.index.get_loc(buys.index[i])
        exit_row = run.index.get_loc(sells.index[i])
        holding_days.append(exit_row - entry_row)

    win_rate = wins / len(sells)
    average_days = sum(holding_days) / len(sells)
    return win_rate, average_days

def market_regime(close, window = 20):
    net_change = close - close.shift(window)
    total_movement = close.diff().abs().rolling(window).sum()

    score = net_change / total_movement
    score = score.mask(total_movement == 0, 0.0)

    regime = pd.Series("sideways", index = close.index)
    regime.loc[score >= 0.5] = "uptrend"
    regime.loc[score <= -0.5] = "downtrend"

    return regime.where(score.notna()).shift(1)

initial_capital = 10000
reliance_history = prepare_data("RELIANCE.NS")
results = build_equity_curves(reliance_history, initial_capital=initial_capital)

strategy_total = total_return(results["strategy_equity"])
buy_hold_total = total_return(results["buy_hold_equity"])

print(f"Strategy total return: {strategy_total:.2%}")
print(f"Buy and hold total return: {buy_hold_total:.2%}")

start_date = results.index[0]
end_date = results.index[-1]

years = (end_date - start_date).days / 365.25

strategy_cagr = cagr(results["strategy_equity"], years)
buy_hold_cagr = cagr(results["buy_hold_equity"], years)

print(f"Backtest duration: {years:.2f} years")
print(f"Strategy CAGR: {strategy_cagr:.2%}")
print(f"Buy and hold CAGR: {buy_hold_cagr:.2%}")

strategy_returns = results["strategy_ret"].iloc[1:]
buy_hold_returns = results["ret"].iloc[1:]

strategy_vol = annualized_volatility(strategy_returns)
buy_hold_vol = annualized_volatility(buy_hold_returns)

print(f"Strategy annualized volatility: {strategy_vol:.2%}")
print(f"Buy and hold annualized volatility: {buy_hold_vol:.2%}")

strategy_sharpe = sharpe_ratio(strategy_returns)
buy_hold_sharpe = sharpe_ratio(buy_hold_returns)

print(f"Strategy Sharpe ratio: {strategy_sharpe:.2f}")
print(f"Buy and hold Sharpe ratio: {buy_hold_sharpe:.2f}")

strategy_mdd = max_drawdown(results["strategy_equity"])
buy_hold_mdd = max_drawdown(results["buy_hold_equity"])

print(f"Strategy max drawdown: {strategy_mdd:.2%}")
print(f"Buy and hold max drawdown: {buy_hold_mdd:.2%}")

strategy_mdd_date = max_drawdown_date(results["strategy_equity"])
buy_hold_mdd_date = max_drawdown_date(results["buy_hold_equity"])

print(f"Strategy worst drawdown date: {strategy_mdd_date.date()}")
print(f"Buy and hold worst drawdown date: {buy_hold_mdd_date.date()}")

strategy_exposure = time_in_market(results["position"].iloc[1:])

print(f"Strategy time in market: {strategy_exposure:.2%}")
print("Buy and hold time in market: 100.00%")

previous_signal = results["signal"].shift(1).fillna(0)

results["trade_action"] = results["signal"] - previous_signal

trade_rows = results.loc[
    results["trade_action"] != 0,
    ["close", "signal", "trade_action"]
]

print(trade_rows.to_string())

entries = (results["trade_action"] == 1).sum()
exits = (results["trade_action"] == -1).sum()

print(f"Enteries: {entries}")
print(f"Completed trades: {exits}")
print(f"Open trades at the end: {entries - exits}")

buy_rows = results.loc[results["trade_action"] == 1]
sell_rows = results.loc[results["trade_action"] == -1]

completed_trades = []

for i in range(len(sell_rows)):
    entry_date = buy_rows.index[i]
    exit_date = sell_rows.index[i]

    entry_row = results.index.get_loc(entry_date)
    exit_row = results.index.get_loc(exit_date)
    holding_days = exit_row - entry_row

    entry_price = buy_rows["close"].iloc[i]
    exit_price = sell_rows["close"].iloc[i]

    trade_return = (exit_price / entry_price) - 1

    completed_trades.append({
        "entry_date": entry_date,
        "exit_date": exit_date,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "trade_return": trade_return,
        "holding_days": holding_days
    })

trades = pd.DataFrame(
    completed_trades,
    columns = [
        "entry_date", "exit_date", "entry_price", "exit_price", "trade_return", "holding_days"
    ]
)

print(trades.to_string(index=False))

if len(trades) > 0:
    win_rate = (trades["trade_return"] > 0).mean()
    print(f"Completed trade win rate: {win_rate:.2%}")
    average_holding_days = trades["holding_days"].mean()
    print(f"Average holding period: {average_holding_days:.1f} trading days")
else:
    print("No completed trades yet")

summary = pd.DataFrame(
    {
        "MA strategy": [
            f"{strategy_total:.2%}",
            f"{strategy_cagr:.2%}",
            f"{strategy_vol:.2%}",
            f"{strategy_sharpe:.2f}",
            f"{strategy_mdd:.2%}",
            f"{strategy_mdd_date.date()}",
            f"{strategy_exposure:.2%}",
            exits,
            f"{win_rate:.2%}" if exits > 0 else "N/A",
            f"{average_holding_days:.1f}" if exits > 0 else "N/A",
        ],
        "Buy and hold": [
            f"{buy_hold_total:.2%}",
            f"{buy_hold_cagr:.2%}",
            f"{buy_hold_vol:.2%}",
            f"{buy_hold_sharpe:.2f}",
            f"{buy_hold_mdd:.2%}",
            f"{buy_hold_mdd_date.date()}",
            "100.00%",
            0,
            "N/A",
            "N/A",
        ],
    },
    index = [
        "Total return",
        "CAGR",
        "Annualized volatility",
        "Sharpe ratio (0% risk free rate)",
        "Maximum drawdown",
        "Worst drawdown date",
        "Time in market",
        "Completed trades",
        "Win rate of completed trades",
        "Average holding period (trading days, completed trades)",
    ],
)

print(summary.to_string())

strategy_net_return = results["strategy_equity_net"].iloc[-1] / initial_capital - 1
buy_hold_net_return = results["buy_hold_equity_net"].iloc[-1] / initial_capital - 1

print(f"Strategy return after costs: {strategy_net_return:.2%}")
print(f"Buy and hold return after costs: {buy_hold_net_return:.2%}")

strategy_actions = int(results["trade_action"].abs().sum())

for fee_rate in [0.0, 0.0005, 0.001, 0.002]:
    strategy_net = (1 + strategy_total) * (1 - fee_rate) ** strategy_actions - 1
    buy_hold_net = (1 + buy_hold_total) * (1 - fee_rate) - 1

    print(f"Fee {fee_rate:.2%} | MA: {strategy_net:.2%} | {buy_hold_net:.2%}")

initial_capital = 10000
comparison_rows = []

results_by_ticker = {}

for ticker in ["RELIANCE.NS", "TCS.NS", "INFY.NS"]:
    results = backtest(ticker, initial_capital = initial_capital)
    results_by_ticker[ticker] = results

    strategy_final = results["strategy_equity_net"].iloc[-1]
    buy_hold_final = results["buy_hold_equity_net"].iloc[-1]

    comparison_rows.append({
        "Ticker": ticker,
        "Start": results.index[0].date(),
        "End": results.index[-1].date(),
        "MA net return": strategy_final / initial_capital - 1,
        "Buy and hold net return": buy_hold_final / initial_capital - 1
    })

comparison = pd.DataFrame(comparison_rows)

print(comparison.to_string(
    index = False,
    formatters = {
        "MA net return": "{:.2%}".format,
        "Buy and hold net return": "{:.2%}".format,
    }
))

history = reliance_history
print("First downloaded date:", history.index[0].date())
print("Last downloaded date:", history.index[-1].date())
split_date = history.index[0] + pd.DateOffset(years = 3)

training = history.loc[history.index < split_date].copy()
testing = history.loc[history.index >= split_date].copy()

print("Training:", training.index[0].date(), "to", training.index[-1].date())
print("Testing:", testing.index[0].date(), "to", testing.index[-1].date())

training["ma10"] = training["close"].rolling(10).mean()

print(training[["close", "ma10", "ma_short", "ma_long"]].tail())

ready = training.dropna(subset=["ma10", "ma_short", "ma_long"])
signal_10_50 = ready["ma10"] > ready["ma_long"]
signal_20_50 = ready["ma_short"] > ready["ma_long"]

print(ready.loc[signal_10_50 != signal_20_50,
                ["close", "ma10", "ma_short", "ma_long"]].tail(1))

def evaluate_signal(ready, signal):
    data = ready.copy()
    data["signal"] = signal.astype(int)
    data["position"] = data["signal"].shift(1).fillna(0)
    data["strategy_ret"] = data["position"] * data["ret"]

    return build_equity_curves(data, initial_capital = 10000, cost = 0.001)

run_10_50 = evaluate_signal(ready, signal_10_50)
run_20_50 = evaluate_signal(ready, signal_20_50)

for rule, run in [("10/50", run_10_50), ("20/50", run_20_50)]:
    equity = run["strategy_equity_net"]
    net_return = equity.iloc[-1] / 10000 - 1

    daily_net_returns = equity.pct_change().iloc[1:].copy()
    daily_net_returns.iloc[0] = equity.iloc[1] / 10000 - 1

    sharpe = sharpe_ratio(daily_net_returns)
    print(f"{rule} | Net return: {net_return:.2%} | Sharpe: {sharpe:.2f}")

short_windows = [10, 20, 30]
long_windows = [40, 45, 50]
sharpe_grid = pd.DataFrame(index = short_windows, columns = long_windows, dtype = float)

for short in short_windows:
    for long in long_windows:
        short_ma = training["close"].rolling(short).mean()
        long_ma = training["close"].rolling(long).mean()
        signal = (short_ma > long_ma).loc[ready.index]

        run = evaluate_signal(ready, signal)
        equity = run["strategy_equity_net"]

        daily_net = equity.pct_change().iloc[1:].copy()
        daily_net.iloc[0] = equity.iloc[1] / 10000 - 1

        sharpe_grid.loc[short, long] = sharpe_ratio(daily_net)

print(sharpe_grid.round(2))

fig, ax = plt.subplots(figsize=(6, 4))
heatmap = ax.imshow(sharpe_grid, cmap="viridis", aspect = "auto")

ax.set_xticks(range(len(long_windows)), labels = long_windows)
ax.set_yticks(range(len(short_windows)), labels = short_windows)
ax.set_xlabel("Long moving average (trading days)")
ax.set_ylabel("Short moving average (trading days)")
ax.set_title("Reliance: training Sharpe after fees")
fig.colorbar(heatmap, ax=ax, label="Annualized Sharpe")

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "reliance_training_heatmap.png", dpi=150)

best_short, best_long = sharpe_grid.stack().idxmax()
training_sharpe = sharpe_grid.loc[best_short, best_long]

print(f"Selected rule: {best_short}/{best_long}")
print(f"Training Sharpe: {training_sharpe:.2f}")

short_ma = history["close"].rolling(best_short).mean()
long_ma = history["close"].rolling(best_long).mean()
test_signal = (short_ma > long_ma).loc[testing.index]

test_run = evaluate_signal(testing, test_signal)

test_equity = test_run["strategy_equity_net"]
test_daily = test_equity.pct_change().iloc[1:].copy()
test_daily.iloc[0] = test_equity.iloc[1] / 10000 - 1

test_sharpe = sharpe_ratio(test_daily)
test_return = test_equity.iloc[-1] / 10000 - 1
hold_return = test_run["buy_hold_equity_net"].iloc[-1] / 10000 - 1

print(f"Testing Sharpe: {test_sharpe:.2f}")
print(f"Testing MA net return: {test_return:.2%}")
print(f"Testing buy and hold return: {hold_return:.2%}")

risk_rows = []

def net_daily_returns(equity, initial_capital):
    daily = equity.pct_change().iloc[1:].copy()
    daily.iloc[0] = equity.iloc[1] / initial_capital - 1
    return daily

for ticker, run in results_by_ticker.items():
    ma_equity = run["strategy_equity_net"]
    hold_equity = run["buy_hold_equity_net"]

    win_rate, average_days = completed_trade_stats(run, cost = 0.001)

    risk_rows.append({
        "Ticker": ticker,
        "MA return": ma_equity.iloc[-1] / initial_capital - 1,
        "Buy hold return": hold_equity.iloc[-1] / initial_capital - 1,
        "MA drawdown": net_max_drawdown(ma_equity, initial_capital),
        "Buy hold drawdown": net_max_drawdown(hold_equity, initial_capital),
        "MA Sharpe": sharpe_ratio(net_daily_returns(ma_equity, initial_capital)),
        "Buy hold Sharpe": sharpe_ratio(net_daily_returns(hold_equity, initial_capital)),
        "MA time in market": time_in_market(run["position"].iloc[1:]),
        "MA completed trades": (run["trade_action"] == -1).sum(),
        "MA win rate after fees": win_rate,
        "MA average holding days": average_days,
    })

risk_table = pd.DataFrame(risk_rows).set_index("Ticker")
risk_table.to_csv(OUTPUT_DIR / "stock_comparison.csv")
print(risk_table.to_string(formatters={
    "MA return": "{:.2%}".format,
    "Buy hold return": "{:.2%}".format,
    "MA drawdown": "{:.2%}".format,
    "Buy hold drawdown": "{:.2%}".format,
    "MA Sharpe": "{:.2f}".format,
    "Buy hold Sharpe": "{:.2f}".format,
    "MA time in market": "{:.2%}".format,
    "MA win rate after fees": "{:.2%}".format,
    "MA average holding days": "{:.1f}".format,
}))

for ticker, run in results_by_ticker.items():
    daily = pd.DataFrame({
        "Regime": market_regime(run["close"]),
        "MA": net_daily_returns(run["strategy_equity_net"], initial_capital),
        "Buy and hold": net_daily_returns(run["buy_hold_equity_net"], initial_capital),
    }).dropna()

    summary = daily.groupby("Regime")[["MA", "Buy and hold"]].mean()
    summary["MA advantage"] = summary["MA"] - summary["Buy and hold"]
    summary["Days"] = daily.groupby("Regime").size()

    print(f"\n{ticker} - average daily return after fees")
    print(summary.to_string(formatters={
        "MA": "{:.3%}".format,
        "Buy and hold": "{:.3%}".format,
        "MA advantage": "{:+.3%}".format,
    }))

for ticker, stock_results in results_by_ticker.items():
    fig, (price_ax, equity_ax) = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(ticker)

    stock_results[["close", "ma_short", "ma_long"]].plot(ax = price_ax)
    price_ax.set_title("Closing price and moving averages")
    price_ax.set_ylabel("Adjusted price (INR)")
    price_ax.grid(True)

    stock_results[["strategy_equity_net", "buy_hold_equity_net"]].plot(ax = equity_ax)
    equity_ax.set_title("MA strategy vs buy and hold after fees")
    equity_ax.set_ylabel("Account value (INR)")
    equity_ax.set_xlabel("Date")
    equity_ax.grid(True)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{ticker}_backtest.png", dpi=150)

plt.show()