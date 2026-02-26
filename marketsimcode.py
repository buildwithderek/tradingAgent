"""
An improved version of your marketsim code accepts a “trades” DataFrame (instead of a file).
More info on the trades data frame is below.

It is OK not to submit this file if you have subsumed its functionality into one of your other required code files.
This file has a different name and a slightly different setup than your previous project.

However, that solution can be used with several edits for the new requirements.
"""
import util
import pandas as pd
import numpy as np

def author():
    return "dpunaro3"


def revised_market_simulator(df,stock_symbol="JPM",sv=100000,commissions=0.0, impact= 0.0):
    dates = df.index
    price_data = util.get_data([stock_symbol], dates, addSPY=False)[stock_symbol]
    cleaned_prices_data = price_data.sort_index().ffill().bfill() #if you do not sort index, ffill will not work.

    holdings = df['Trades'].cumsum()
    trade_series = df['Trades']
    cash_change_per_day_series = pd.Series(
        np.where(trade_series > 0, - (trade_series * cleaned_prices_data * (1 + impact) + commissions),
        np.where(trade_series < 0, (abs(trade_series) * cleaned_prices_data * (1 - impact) - commissions),
                 0.0)
        ),
        index=dates
    )
    cash = sv + cash_change_per_day_series.cumsum()
    port_vals = cash + (holdings * cleaned_prices_data)
    return pd.DataFrame(port_vals, columns=['Portfolio Value'])