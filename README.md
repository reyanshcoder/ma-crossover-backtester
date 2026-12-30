# Moving-Average Crossover Backtester

I built this project to answer a question I had about trend following: if a moving average only signals a buy after a stock has started rising, is there enough of the move left to beat simply holding it?

I tested a 20-day/50-day moving-average crossover on Reliance, TCS, and Infosys using Python and pandas. After trading costs, the strategy had a smaller maximum drawdown than buy-and-hold on all three stocks. It finished ahead only on Infosys, where both approaches lost money.

## How the backtest works

Each stock starts with a separate simulated ₹10,000 account. The backtest uses daily adjusted prices from Yahoo Finance, downloaded with `yfinance` for December 16, 2021 through December 16, 2026.

- **Trading rule:** Hold the stock when its 20-day moving average is above its 50-day moving average. Otherwise, hold cash.
- **Benchmark:** Buy the same stock and hold it. Both approaches start on the same date, once 50 closing prices are available.
- **Signal timing:** A signal calculated at today's close determines the position that earns the next close-to-close return.
- **Trading costs:** The baseline deducts 0.1% of account value on each purchase and sale. Buy-and-hold pays once on entry. Open positions are valued at the final close. The project also compares costs of 0%, 0.05%, 0.1%, and 0.2%.
- **Risk assumptions:** Cash earns zero interest. The annualized Sharpe ratio uses daily returns, 252 trading days per year, and a 0% risk-free rate.

## Results

| Stock | Higher after-fee return | Smaller maximum drawdown |
|---|---|---|
| Reliance | Buy-and-hold | MA strategy |
| TCS | Buy-and-hold | MA strategy |
| Infosys | MA strategy | MA strategy |

TCS illustrates why I measured both return and drawdown. The crossover strategy experienced a smaller decline from its peak, but buy-and-hold still finished with more money.

The [full results table](outputs/stock_comparison.csv) includes after-fee returns, drawdowns, Sharpe ratios, time in the market, completed trades, win rates, and average holding periods.

![Reliance closing prices, moving averages, and after-fee equity curves](outputs/RELIANCE.NS_backtest.png)

See the corresponding charts for [TCS](outputs/TCS.NS_backtest.png) and [Infosys](outputs/INFY.NS_backtest.png).

## Did the best training rule hold up?

For Reliance, I tested nine combinations of short windows (10, 20, and 30 days) and long windows (40, 45, and 50 days). I compared them over the same evaluation dates in the first three years and selected the pair with the highest after-fee Sharpe ratio.

The 20/40 rule ranked first during training. I kept those windows fixed and ran the rule on the later two years. Its Sharpe ratio turned negative, and it underperformed buy-and-hold during that period.

![Reliance training Sharpe ratios for nine moving-average combinations](outputs/reliance_training_heatmap.png)

I also compared the original 20/50 strategy across uptrends, downtrends, and sideways periods. Each day's label uses price movements known by the previous close. This lets me examine when the strategy gained or lost ground without using that day's return to assign its label.

## Run locally on Windows

Open PowerShell in the project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py
```

The six tests cover total return, CAGR, annualized volatility, Sharpe ratio, maximum drawdown, and a three-day equity curve with zero fees. The full backtest requires internet access to download prices. It prints the results and saves the comparison CSV, three stock charts, and the heatmap in `outputs/`.

## Limitations

- The simulation assumes a trade can execute at the same closing price used to calculate its signal. Actual execution prices can differ.
- A flat percentage fee approximates trading costs. The model does not separately estimate the bid-ask spread or slippage.
- The study covers three stocks selected from companies trading today. Results depend on the stocks and dates chosen.
- I had already viewed the full Reliance price chart before splitting the data. The later period is a retrospective check of the training-selected rule.