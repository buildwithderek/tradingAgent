"""
This file implements technical trading indicators for financial analysis.
The indicators are designed as functions operating on price DataFrames.
When run as a main script, it generates charts illustrating these indicators.

:return: Various technical indicators as single result vectors
:rtype: pandas.Series
"""
import numpy as np

def author():
    return "dpunaro3"


class Indicators:
    def __init__(self, df):
        # Initialize any necessary variables or data structures here
        self.df = df

    # Public Indicator 1: Simple Moving Average
    def SMA(self, column, look_back_period = 20):
        """
           Calculates a simple moving average over the specified window.

           :param column: Price column to analyze (typically 'Adj Close')
           :type column: str
           :param look_back_period: Number of days to include in the average
           :type look_back_period: int
           :return: Series containing the SMA values
           :rtype: pandas.Series
        """
        price = self.df[column]
        return price.rolling(window=look_back_period).mean()

    # Public Indicator 2: %Band
    def percent_Band(self, column, look_back_period = 20):
        """
        Calculates the %B indicator from Bollinger Bands.

        The %B shows where price is in relation to the bands:
        - Values > 1: Price above upper band
        - Values = 1: Price at upper band
        - Values = 0.5: Price at middle band
        - Values = 0: Price at lower band
        - Values < 0: Price below lower band

        :param column: Price column to analyze
        :type column: str
        :param look_back_period: Window size for calculations
        :type look_back_period: int
        :return: Series containing %B values
        :rtype: pandas.Series
        """
        price = self.df[column]
        moving_average = price.rolling(window=look_back_period).mean()
        moving_std = price.rolling(window=look_back_period).std()
        standard_deviations = 2
        upper_band = moving_average + standard_deviations * moving_std
        lower_band = moving_average - standard_deviations * moving_std
        percent_b = (price - lower_band) / (upper_band - lower_band)
        return percent_b

    # Public Indicator 3
    def stochastics(self, low_col, high_col, close_col, look_back_period=14, d=3):
        """
        Computes the slow stochastic oscillator indicator.

        Calculation steps:
        1. Fast %K = (Current Close - Lowest Low) / (Highest High - Lowest Low) * 100
        2. Fast %D = SMA(Fast %K, d)
        3. Slow %K = Fast %D
        4. Slow %D = SMA(Slow %K, d)

        :param low_col: Column name for low prices
        :type low_col: str
        :param high_col: Column name for high prices
        :type high_col: str
        :param close_col: Column name for closing prices
        :type close_col: str
        :param look_back_period: Window for %K calculation (typically 14)
        :type look_back_period: int
        :param d: Smoothing period (typically 3)
        :type d: int
        :return: Slow %D as the result vector
        :rtype: pandas.Series

        """
        lowest_low = self.df[low_col].rolling(window=look_back_period).min()
        highest_high = self.df[high_col].rolling(window=look_back_period).max()

        # Compute fast %K and fast %D
        k_fast = 100 * (self.df[close_col] - lowest_low) / (highest_high - lowest_low) # citation: https://stackoverflow.com/questions/30261541/slow-stochastic-implementation-in-python-pandas
        k_fast = k_fast.ffill()  # handle NaN values from initial windows
        d_fast = k_fast.rolling(window=d).mean()

        # Slow stochastic: using fast %D as slow %K, and slow %D is its SMA.
        k_slow = d_fast
        d_slow = k_slow.rolling(window=d).mean()

        return d_slow  # single results vector, consider fast in test

    # Public Indicator 4
    def rate_of_change_indicator(self, close_col, n_day_periods=12):
        """
        Calculates the Rate of Change (ROC) indicator.

        ROC measures the percentage change in price between the current price
        and the price n periods ago, expressed as a percentage.

        Formula: ROC = ((Current Price - Price n periods ago) / Price n periods ago) * 100

        :param close_col: Column name for closing prices
        :type close_col: str
        :param n_day_periods: Lookback period for comparison (typically 12)
        :type n_day_periods: int
        :return: Series containing ROC values as percentages
        :rtype: pandas.Series
        """
        # Public method ind4
        # Implement your logic here
        roc = (self.df[close_col] - self.df[close_col].shift(n_day_periods) ) / self.df[close_col].shift(n_day_periods) * 100
        return roc

    # Public Indicator 5
    def commodity_channel_index(self,high_col,low_col,close_col,look_back_period = 20, constant = 0.015):
        """
        Calculates the Commodity Channel Index (CCI).

        CCI = (Typical Price - SMA of Typical Price) / (constant * Mean Deviation)

        :param high_col: Column name for high prices
        :type high_col: str
        :param low_col: Column name for low prices
        :type low_col: str
        :param close_col: Column name for closing prices
        :type close_col: str
        :param look_back_period: Analysis window size
        :type look_back_period: int
        :param constant: Scaling factor (typically 0.015)
        :type constant: float
        :return: Series containing CCI values
        :rtype: pandas.Series

        """
        typical_price = (self.df[high_col] + self.df[low_col] + self.df[close_col]) / 3
        sma_look_back_period =typical_price.rolling(window=look_back_period).mean()
        mean_deviation = typical_price.rolling(window=look_back_period).apply(self.__mean_deviation_function)
        CCI = (typical_price - sma_look_back_period) / (constant * mean_deviation)
        return CCI

    # Unlimited PRIVATE methods and indicators
    # These can only be called by methods and indicators in this class
    #
    def __mean_deviation_function(self, array):
        """
        Calculate the mean deviation of a series.

        Mean Deviation = Σ|x − μ| / N

        Source: https://www.mathsisfun.com/data/mean-deviation.html

        :param array: Series of values to analyze
        :type array: numpy.ndarray or pandas.Series
        :return: Mean deviation value
        :rtype: float

        """
        series_mean = np.mean(array)
        abs_deviation = np.abs(array - series_mean)
        mean_deviation = np.mean(abs_deviation)
        return mean_deviation

    def _private_method2(self):
        # Private method 2
        # Implement any helper functions/indicators or logic here
        pass

    def _private_method3(self):
        # Private method 3
        # Implement any helper functions/indicators or logic here
        pass
