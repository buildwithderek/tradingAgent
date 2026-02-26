
import ManualStrategy as ms
import StrategyLearner as sl
import marketsimcode
import pandas as pd
import matplotlib.pyplot as plt
import datetime as dt

def author():
    """
    :return: The GT username of the student
    :rtype: str
    """
    return 'dpunaro3'

def experiment1():
    symbol = "JPM"
    start_date_in = dt.datetime(2008,1,1)
    end_date_in = dt.datetime(2009,12,31)
    start_date_out =dt.datetime(2010,1,1)
    end_date_out =dt.datetime(2011,12,31)
    starting_value = 100000
    commission = 9.95
    impact = 0.005

    # Instantiates strategies
    manual_strat = ms.ManualStrategy(commission=commission, impact=impact)
    strat_learner = sl.StrategyLearner(commission=commission, impact=impact)

    # Train Strategy Learner
    strat_learner.add_evidence(symbol=symbol, sd=start_date_in, ed=end_date_in, sv=starting_value)

    # In- sample comparison
    ms_trades_in = manual_strat.testPolicy(symbol=symbol, sd=start_date_in, ed=end_date_in, sv=starting_value)
    sl_trades_in = strat_learner.testPolicy(symbol=symbol, sd=start_date_in, ed=end_date_in, sv=starting_value)

    # Benchmark Trades
    in_sample_dates = ms_trades_in.index
    bench_trades_in = pd.DataFrame(0, index=in_sample_dates, columns=['Trades'])
    bench_trades_in.iloc[0] = 1000

    # Calculate Portofilo Values using marketsim
    ms_portvals_in = marketsimcode.revised_market_simulator(ms_trades_in, symbol, starting_value, commission, impact)
    sl_portvals_in = marketsimcode.revised_market_simulator(sl_trades_in, symbol, starting_value, commission, impact)
    bench_portvals_in = marketsimcode.revised_market_simulator(bench_trades_in, symbol, starting_value, commission, impact)

    # Normalize Values
    ms_norm_in = ms_portvals_in / ms_portvals_in.iloc[0]
    sl_norm_in = sl_portvals_in / sl_portvals_in.iloc[0]
    bench_norm_in = bench_portvals_in / bench_portvals_in.iloc[0]

    # Plot In-Sample
    plt.figure(figsize=(12, 6))
    plt.plot(ms_norm_in, 'r', label='Manual Strategy')
    plt.plot(sl_norm_in,'blue',label='Strategy Learner')
    plt.plot(bench_norm_in, 'purple', label='Benchmark')
    plt.title("Experiment1: in-sample portfolio value comparisons.")
    plt.xlabel("Date")
    plt.ylabel("Normalized Portfolio Value")
    plt.legend(loc='best')
    plt.savefig("./images/experiment1_in_sample.png")
    plt.close()

    # Out-of-Sample
    ms_trades_out = manual_strat.testPolicy(symbol=symbol, sd=start_date_out, ed=end_date_out, sv=starting_value)
    sl_trades_out = strat_learner.testPolicy(symbol=symbol, sd=start_date_out, ed=end_date_out, sv=starting_value)

    # Benchmark Trades

    out_sample_dates = ms_trades_out.index
    bench_trades_out = pd.DataFrame(0, index=out_sample_dates, columns=['Trades'])
    bench_trades_out.iloc[0] = 1000

    # calculate Portfolio values
    ms_portvals_out= marketsimcode.revised_market_simulator(ms_trades_out, symbol, starting_value, commission, impact)
    sl_portvals_out = marketsimcode.revised_market_simulator(sl_trades_out, symbol, starting_value, commission, impact)
    bench_portvals_out = marketsimcode.revised_market_simulator(bench_trades_out, symbol, starting_value, commission,
                                                                impact)
    # Normalize Out-of-sample values
    ms_norm_out = ms_portvals_out / ms_portvals_out.iloc[0]
    sl_norm_out = sl_portvals_out / sl_portvals_out.iloc[0]
    bench_norm_out = bench_portvals_out / bench_portvals_out.iloc[0]

    # Plot In-Sample
    plt.figure(figsize=(12, 6))
    plt.plot(ms_norm_out, 'r', label='Manual Strategy')
    plt.plot(sl_norm_out, 'blue', label='Strategy Learner')
    plt.plot(bench_norm_out, 'purple', label='Benchmark')
    plt.title("Experiment1: Out-of-sample portfolio value comparisons.")
    plt.xlabel("Date")
    plt.ylabel("Normalized Portfolio Value")
    plt.legend(loc='best')
    plt.savefig("./images/experiment1_out_of_sample.png")
    plt.close()

if __name__ == '__main__':
    experiment1()