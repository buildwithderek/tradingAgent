
import datetime as dt
import pandas as pd
import matplotlib.pyplot as plt
import StrategyLearner as sl
import marketsimcode

def author():
    """
    :return: The GT username of the student
    :rtype: str
    """
    return 'dpunaro3'

def experiment2():
    symbol = "JPM"
    sd_in = dt.datetime(2008, 1, 1)
    ed_in = dt.datetime(2009, 12, 31)
    sv = 100000
    commission = 0.0
    impact_values = [0.0, 0.005, 0.01]

    # Store normalized portfolio values for plotting
    normalized_portvals_all = {}
    # Still useful to store summary metrics for the report
    summary_metrics = {}

    for impact in impact_values:
        print(f"Running experiment for impact: {impact}")
        learner = sl.StrategyLearner(verbose=False, impact=impact, commission=commission)
        learner.add_evidence(symbol=symbol, sd=sd_in, ed=ed_in, sv=sv)
        trades = learner.testPolicy(symbol=symbol, sd=sd_in, ed=ed_in, sv=sv)
        portvals = marketsimcode.revised_market_simulator(trades, symbol, sv, commission, impact)

        # **NEW:** Calculate normalized portfolio values and store them
        norm_portvals = portvals / portvals.iloc[0]
        normalized_portvals_all[impact] = norm_portvals

        # **KEEP:** Calculate summary metrics as before (needed for report)
        cum_ret = (portvals.iloc[-1] / portvals.iloc[0]) - 1
        daily_rets = portvals.pct_change().iloc[1:]
        std_daily_ret = daily_rets.std().iloc[0]
        num_trades = (trades['Trades'] != 0).sum()
        summary_metrics[impact] = {
            'Cumulative Return': cum_ret.iloc[0],
            'Std Dev Daily Returns': std_daily_ret,
            'Num Trades': num_trades
        }

    # Optional: Convert summary metrics to DataFrame for printing/report
    summary_df = pd.DataFrame.from_dict(summary_metrics, orient='index')
    print("\nExperiment 2 Summary Metrics:")
    print(summary_df)

    # --- Create the plot comparing portfolio time series ---
    fig, ax = plt.subplots(figsize=(12, 6))  # Use plt.subplots() for more control

    # Loop through the stored normalized portfolio values and plot each one
    for impact, norm_portvals in normalized_portvals_all.items():
        # Ensure you're plotting the correct column if DataFrame has multiple
        ax.plot(norm_portvals.index, norm_portvals.iloc[:, 0], label=f"impact = {impact}")

    # Add plot titles and labels (similar to the example graph)
    ax.set_title("Strategy Learner Portfolio Performance across different impacts")
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Portfolio Value")
    ax.legend(loc='best')  # Add a legend to identify lines
    ax.grid(True)

    # Save the combined plot
    plt.savefig("./images/experiment2_portfolio_impact_comparison.png")
    plt.close()

    # --- Optional: Still generate plots for summary metrics if needed for report ---
    # (You can include the code from the previous plan here to plot e.g., Num Trades vs Impact)
    # Example:
    plt.figure(figsize=(10, 6))
    plt.plot(summary_df.index, summary_df['Num Trades'], marker='o', linestyle='-')
    plt.title("Experiment 2: Number of Trades vs. Market Impact (In-Sample)")
    plt.xlabel("Market Impact Value")
    plt.ylabel("Number of Trades")
    plt.grid(True)
    plt.xticks(impact_values)
    plt.savefig("./images/experiment2_num_trades_vs_impact.png")
    plt.close()


if __name__ == "__main__":
    experiment2()