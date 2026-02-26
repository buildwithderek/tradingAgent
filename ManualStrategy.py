"""
Code implementing a ManualStrategy object (your Manual Strategy) in the strategy_evaluation/ directory.
It should implement testPolicy() which returns a trades data frame (see below).
The main part of this code should call marketsimcode as necessary to generate the plots used in the report.
 NOTE: You will have to create this file yourself
"""
import pandas as pd
import util
import marketsimcode as ms
import indicators as ind
import datetime as dt
import matplotlib.pyplot as plt

def author():
    return "dpunaro3"

class ManualStrategy(object):
    """
    A Manual Strategy

    :param verbose: If "verbose" is True, your code can print out information for debugging.
        If verbose = False your code should not generate ANY output.
    :type verbose: bool
    :param impact: The market impact of each transaction, defaults to 0.0
    :type impact: float
    :param commission: The commission amount charged, defaults to 0.0
    :type commission: float
    """
    # constructor
    def __init__(self, verbose=False, impact=0.0, commission=0.0):
        """
        Constructor method
        """
        self.verbose = verbose
        self.impact = impact
        self.commission = commission

    def testPolicy(self, symbol="JPM", sd=dt.datetime(2008, 1, 1), ed=dt.datetime(2009, 12, 31), sv=100000):
        """
        This method implements the manual trading strategy using technical indicators.

        :param symbol: The stock symbol to trade
        :type symbol: str
        :param sd: Start date of the trading period
        :type sd: datetime
        :param ed: End date of the trading period
        :type ed: datetime
        :param sv: Starting portfolio value
        :type sv: int
        :return: DataFrame with trades (+1000 for BUY, -1000 for SELL, 0 for HOLD)
        :rtype: pandas.DataFrame
        """
        # Add a lookback window to calculate indicators properly
        lookback = 20  # Days needed for indicator calculation
        lookback_start = sd - dt.timedelta(days=lookback * 2)  # Extra days for market closures

        # Get price data using your approach with SPY
        dates = pd.date_range(lookback_start, ed)
        prices_all = util.get_data([symbol], dates, addSPY=True)

        # Get the symbol price data
        prices = prices_all[[symbol]]

        # Get additional price data needed for indicators
        highs = util.get_data([symbol], dates, colname="High", addSPY=True)
        lows = util.get_data([symbol], dates, colname="Low", addSPY=True)
        closes = util.get_data([symbol], dates, colname="Close", addSPY=True)

        # Create a dataframe for all data and fill NaN values
        data_df = pd.DataFrame(index=prices.index)
        data_df["Price"] = prices[symbol]
        data_df["High"] = highs[symbol]
        data_df["Low"] = lows[symbol]
        data_df["Close"] = closes[symbol]
        # Fix FutureWarning by using ffill() and bfill() instead of method='ffill'
        data_df = data_df.ffill().bfill()

        # Calculate the indicators
        indicators_obj = ind.Indicators(data_df)

        # 1. Bollinger Band %B
        percent_b = indicators_obj.percent_Band("Price")

        # 2. Stochastic Oscillator
        stoch = indicators_obj.stochastics("Low", "High", "Close")

        # 3. Commodity Channel Index
        cci = indicators_obj.commodity_channel_index("High", "Low", "Close")

        # Trading days will be all days after start date
        trading_days = prices_all.index[prices_all.index >= sd]

        # Create trades DataFrame using only actual trading days
        trades = pd.DataFrame(0, index=trading_days, columns=["Trades"])

        # Current position tracker (0 = no position, 1000 = long, -1000 = short)
        position = 0

        # Thresholds and trading logic
        for date in trades.index:
            # Skip if data is missing or before calculations are valid
            if date not in percent_b.index or date not in stoch.index or date not in cci.index:
                continue

            # Get indicator values for the current date
            pb_value = percent_b.loc[date]
            stoch_value = stoch.loc[date]
            cci_value = cci.loc[date]

            # Generate signal based on indicator values
            signal = 0  # Default is no signal

            # Entry rules:
            # BUY signal: %B is < 0.2 (oversold) AND Stochastic < 20 (oversold) AND CCI < -100 (oversold)
            if pb_value < 0.2 and stoch_value < 20 and cci_value < -100:
                signal = 1

            # SELL signal: %B is > 0.8 (overbought) AND Stochastic > 80 (overbought) AND CCI > 100 (overbought)
            elif pb_value > 0.8 and stoch_value > 80 and cci_value > 100:
                signal = -1

            # Determine trade based on signal and current position
            trade = 0

            # No position case
            if position == 0:
                if signal == 1:  # Buy signal
                    trade = 1000
                    position = 1000
                elif signal == -1:  # Sell signal
                    trade = -1000
                    position = -1000

            # Long position case
            elif position == 1000:
                if signal == -1:  # Sell signal
                    trade = -2000  # Sell 1000 and short 1000
                    position = -1000

            # Short position case
            elif position == -1000:
                if signal == 1:  # Buy signal
                    trade = 2000  # Cover short 1000 and buy 1000
                    position = 1000

            # Record trade
            trades.loc[date, "Trades"] = trade

        # Ensure we close out position on the last day if still open
        if position != 0:
            trades.loc[trades.index[-1], "Trades"] = -position

        return trades

    def generate_plots(self, symbol="JPM", sd_in=dt.datetime(2008, 1, 1), ed_in=dt.datetime(2009, 12, 31),
                       sd_out=dt.datetime(2010, 1, 1), ed_out=dt.datetime(2011, 12, 31), sv=100000):
        """
        Generate plots comparing manual strategy to benchmark for both in-sample and out-of-sample periods.

        :param symbol: The stock symbol to trade
        :param sd_in: Start date for in-sample period
        :param ed_in: End date for in-sample period
        :param sd_out: Start date for out-of-sample period
        :param ed_out: End date for out-of-sample period
        :param sv: Starting value
        :return: Stats DataFrames for in-sample and out-of-sample periods
        """
        # Generate in-sample comparison
        stats_in = self._compare_to_benchmark(symbol, sd_in, ed_in, sv, "In-Sample")

        # Generate out-of-sample comparison
        stats_out = self._compare_to_benchmark(symbol, sd_out, ed_out, sv, "Out-of-Sample")

        return stats_in, stats_out

    def _compare_to_benchmark(self, symbol, sd, ed, sv, period_name):
        """
        Helper method to compare manual strategy to benchmark for a given period.

        :param symbol: The stock symbol to trade
        :param sd: Start date
        :param ed: End date
        :param sv: Starting value
        :param period_name: Name of the period (for plot title)
        :return: DataFrame with performance statistics
        """
        # Get trades for the manual strategy
        ms_trades = self.testPolicy(symbol, sd, ed, sv)

        # Get portfolio values for manual strategy
        ms_portvals = ms.revised_market_simulator(ms_trades, symbol, sv, self.commission, self.impact)

        # Create benchmark trades (buy and hold 1000 shares)
        bench_trades = pd.DataFrame(0, index=ms_trades.index, columns=["Trades"])
        bench_trades.iloc[0] = 1000  # Buy 1000 shares on first day

        # Get portfolio values for benchmark
        bench_portvals = ms.revised_market_simulator(bench_trades, symbol, sv, self.commission, self.impact)

        # Normalize both portfolios
        ms_norm = ms_portvals / ms_portvals.iloc[0]
        bench_norm = bench_portvals / bench_portvals.iloc[0]

        # Create plot
        plt.figure(figsize=(12, 6))
        plt.plot(ms_norm, 'r', label='Manual Strategy')
        plt.plot(bench_norm, 'purple', label='Benchmark')


        # Plot invisible points just to create legend entries for the lines
        plt.plot([], [], color='blue', linewidth=1, label='Long Entry')
        plt.plot([], [], color='black', linewidth=1, label='Short Entry')

        # Add vertical lines for entry points (Keep this loop as is)
        last_position = 0
        for date, row in ms_trades.iterrows():
            trade_value = row["Trades"]
            # Check for entry points (not just any trade)
            if trade_value > 0 >= last_position:  # Long entry
                plt.axvline(date, color='blue', linewidth=1, alpha=0.5)  # No label needed here now
            elif trade_value < 0 <= last_position:  # Short entry
                plt.axvline(date, color='black', linewidth=1, alpha=0.5)  # No label needed here now
            # Update position after trade
            last_position += trade_value

        plt.title(f"Manual Strategy vs Benchmark ({period_name})")
        plt.xlabel("Date")
        plt.ylabel("Normalized Portfolio Value")
        # --- Modify this line to move the legend ---
        plt.legend(loc='upper left')  # Changed from plt.legend()
        # --- End modification ---
        plt.grid(True)

        # Save the plot
        plt.savefig("./images/manual_strategy.png")
        plt.close()

        # Calculate statistics
        ms_daily_rets = ms_portvals.pct_change().iloc[1:]
        bench_daily_rets = bench_portvals.pct_change().iloc[1:]

        ms_cum_ret = (ms_portvals.iloc[-1] / ms_portvals.iloc[0]) - 1
        bench_cum_ret = (bench_portvals.iloc[-1] / bench_portvals.iloc[0]) - 1

        # Fix FutureWarning by using .iloc[] instead of [0] for accessing Series elements
        stats = pd.DataFrame(
            index=["Benchmark", "Manual Strategy"],
            data={
                "Cumulative Return": [bench_cum_ret.iloc[0], ms_cum_ret.iloc[0]],
                "Std Dev of Daily Returns": [bench_daily_rets.std().iloc[0], ms_daily_rets.std().iloc[0]],
                "Mean of Daily Returns": [bench_daily_rets.mean().iloc[0], ms_daily_rets.mean().iloc[0]]
            }
        )

        if self.verbose:
            print(f"\n{period_name} Performance Statistics:")
            print(stats)

        return stats

def main():
    """
    Main function to test the ManualStrategy implementation.
    """
    # Initialize strategy with default parameters (matches assignment)
    manual_strat = ManualStrategy(verbose=True, impact=0.005, commission=9.95)

    # Generate plots and get statistics for in-sample and out-of-sample periods
    stats_in, stats_out = manual_strat.generate_plots()

    # Display statistics
    print("\nIn-Sample Performance Statistics:")
    print(stats_in)

    print("\nOut-of-Sample Performance Statistics:")
    print(stats_out)

if __name__ == "__main__":
    main()