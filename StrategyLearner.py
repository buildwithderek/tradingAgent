"""
Implementation of StrategyLearner utilizing Q-Learning and Technical Indicators
CS 4646/7646: Machine Learning for Trading

Copyright 2018, Georgia Institute of Technology (Georgia Tech)
Atlanta, Georgia 30332
All Rights Reserved

Template code for CS 4646/7646

Georgia Tech asserts copyright ownership of this template and all derivative
works, including solutions to the projects assigned in this course. Students
and other users of this template code are advised not to share it with others
or to make it available on publicly viewable websites including repositories
such as github and gitlab. This copyright statement should not be removed
or edited.

We do grant permission to share solutions privately with non-students such
as potential employers. However, sharing with other current or future
students of CS 7646 is prohibited and subject to being investigated as a
GT honor code violation.

-----do not edit anything above this line---

Student Name: Derek Punaro
GT User ID: dpunaro3
GT ID: 904077030
"""

import datetime as dt
import pandas as pd
import numpy as np
import util as ut
import QLearner as ql
import indicators as ind
from typing import Dict, Tuple, Union, Optional


def author():
    """
    :return: The GT username of the student
    :rtype: str
    """
    return "dpunaro3"


class StrategyLearner(object):
    """
    A reinforcement learning-based trading strategy that leverages technical indicators
    to learn optimal trading decisions through Q-Learning. This was the toughest part of the project.

    This implementation uses a discretized state space based on multiple technical indicators:
    - Percent B (derived from Bollinger Bands)
    - Stochastic Oscillator
    - Commodity Channel Index (CCI)

    The learner maps each state to one of three possible actions:
    - HOLD (0): Maintain current position
    - BUY (1): Enter or maintain long position
    - SELL (2): Enter or maintain short position

    :param verbose: If "verbose" is True, enables diagnostic output for debugging
    :type verbose: bool
    :param impact: The market impact of each transaction, defaults to 0.0
    :type impact: float
    :param commission: The commission amount charged, defaults to 0.0
    :type commission: float
    """
    # Constants for action space
    HOLD = 0
    BUY = 1
    SELL = 2

    def __init__(self, verbose: bool = False, impact: float = 0.0, commission: float = 0.0):
        """
        Initialize the StrategyLearner with trading parameters and Q-Learning configuration.
        """
        self.verbose = verbose
        self.impact = impact
        self.commission = commission

        # State space dimensionality
        self.num_bins = 10  # Discretization level per indicator
        self.num_actions = 3  # HOLD, BUY, SELL
        self.num_states = self.num_bins ** 3  # Total state space cardinality

        # Initialize Q-Learning agent with optimized hyperparameters
        self.learner = ql.QLearner(
            num_states=self.num_states,
            num_actions=self.num_actions,
            alpha=0.2,              # Learning rate - moderate for stable convergence
            gamma=0.9,              # Discount factor - high to value future rewards
            rar=0.2,                # Initial random action rate
            radr=0.98,              # Random action decay rate - gradual exploration decay
            dyna=0,                 # No Dyna-Q model-based learning
            verbose=False
        )

        # Indicators configuration
        self.lookback = 10  # Base lookback period (effective 20 days with implementation)

        # Discretization bins for indicators (initialized during training)
        self.pb_bins = None
        self.stoch_bins = None
        self.cci_bins = None

        # Policy storage for deterministic action selection
        self.policy: Dict[int, int] = {}

    def _fetch_market_data(self, symbol: str, start_date: dt.datetime, end_date: dt.datetime) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Retrieve and prepare all necessary market data for indicator calculation.

        :param symbol: The ticker symbol
        :param start_date: The start date including lookback period
        :param end_date: The end date
        :return: Tuple of price and indicator DataFrames
        """
        # Get primary price data
        prices_all = ut.get_data([symbol], pd.date_range(start_date, end_date), addSPY=True)
        prices = prices_all[[symbol]]  # Extract symbol column

        # Get additional OHLC data for technical indicators
        high_data = ut.get_data([symbol], pd.date_range(start_date, end_date), colname="High", addSPY=True)
        low_data = ut.get_data([symbol], pd.date_range(start_date, end_date), colname="Low", addSPY=True)

        # Construct a consolidated DataFrame for indicator calculation
        data_df = pd.DataFrame(index=prices.index)
        data_df["Price"] = prices[symbol]
        data_df["High"] = high_data[symbol]
        data_df["Low"] = low_data[symbol]
        data_df["Close"] = prices[symbol]

        return prices, data_df, high_data, low_data

    def _compute_indicators(self, data_df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Calculate technical indicators used for state representation.

        :param data_df: DataFrame with price data
        :return: Tuple of indicator Series
        """
        indicators_obj = ind.Indicators(data_df)

        # Calculate technical indicators
        percent_b = indicators_obj.percent_Band("Price", look_back_period=self.lookback)
        stoch = indicators_obj.stochastics("Low", "High", "Close", look_back_period=14, d=3)
        cci = indicators_obj.commodity_channel_index("High", "Low", "Close", look_back_period=self.lookback)

        return percent_b, stoch, cci

    def _discretize_state(self, pb_val: float, stoch_val: float, cci_val: float) -> int:
        """
        Convert continuous indicator values to a discrete state index.

        :param pb_val: Percent B value
        :param stoch_val: Stochastic oscillator value
        :param cci_val: CCI value
        :return: Integer state index
        """
        # Handle indicator discretization with robust error handling
        try:
            pb_bin_num = pd.cut([pb_val], bins=self.pb_bins, labels=False, include_lowest=True)[0]
            stoch_bin_num = pd.cut([stoch_val], bins=self.stoch_bins, labels=False, include_lowest=True)[0]
            cci_bin_num = pd.cut([cci_val], bins=self.cci_bins, labels=False, include_lowest=True)[0]
        except:
            # Gracefully handle edge cases and out-of-bounds values
            pb_bin_num = 0 if pb_val <= self.pb_bins[1] else self.num_bins-1
            stoch_bin_num = 0 if stoch_val <= self.stoch_bins[1] else self.num_bins-1
            cci_bin_num = 0 if cci_val <= self.cci_bins[1] else self.num_bins-1

        # Encode multi-dimensional state into a single integer
        # Using a base-n encoding: state = dim1 * (n^2) + dim2 * n + dim3
        state_index = int(pb_bin_num * (self.num_bins**2) + stoch_bin_num * self.num_bins + cci_bin_num)

        return state_index

    def _compute_bins(self, pb_train: pd.Series, stoch_train: pd.Series, cci_train: pd.Series) -> None:
        """
        Determine optimal bin edges for discretizing continuous indicator values.

        :param pb_train: Percent B training data
        :param stoch_train: Stochastic oscillator training data
        :param cci_train: CCI training data
        """
        try:
            # Attempt to create equal-frequency bins using quantile-based discretization
            _, self.pb_bins = pd.qcut(pb_train, self.num_bins, labels=False, retbins=True, duplicates='drop')
            _, self.stoch_bins = pd.qcut(stoch_train, self.num_bins, labels=False, retbins=True, duplicates='drop')
            _, self.cci_bins = pd.qcut(cci_train, self.num_bins, labels=False, retbins=True, duplicates='drop')

            # Ensure bin arrays have proper bounds for out-of-sample values
            self.pb_bins[0], self.pb_bins[-1] = -np.inf, np.inf
            self.stoch_bins[0], self.stoch_bins[-1] = -np.inf, np.inf
            self.cci_bins[0], self.cci_bins[-1] = -np.inf, np.inf

        except Exception as e:
            if self.verbose:
                print(f"Error during bin calculation: {e}")
                print("Falling back to uniform discretization")

            # Fall back to uniform binning if quantile-based approach fails
            min_pb, max_pb = pb_train.min(), pb_train.max()
            min_stoch, max_stoch = stoch_train.min(), stoch_train.max()
            min_cci, max_cci = cci_train.min(), cci_train.max()

            # Create uniform bins with infinite bounds at edges
            self.pb_bins = np.linspace(-np.inf, np.inf, self.num_bins + 1)
            self.pb_bins[1:-1] = np.linspace(min_pb, max_pb, self.num_bins - 1)

            self.stoch_bins = np.linspace(-np.inf, np.inf, self.num_bins + 1)
            self.stoch_bins[1:-1] = np.linspace(min_stoch, max_stoch, self.num_bins - 1)

            self.cci_bins = np.linspace(-np.inf, np.inf, self.num_bins + 1)
            self.cci_bins[1:-1] = np.linspace(min_cci, max_cci, self.num_bins - 1)

    def add_evidence(
        self,
        symbol: str = "IBM",
        sd: dt.datetime = dt.datetime(2008, 1, 1),
        ed: dt.datetime = dt.datetime(2009, 1, 1),
        sv: float = 10000,
    ) -> None:
        """
        Train the StrategyLearner on historical data to develop an optimal trading policy.

        This method implements the core Q-learning algorithm to train the agent:
        1. Preprocess market data and calculate technical indicators
        2. Establish discretization bins for continuous indicator values
        3. Perform iterative Q-learning to converge on an optimal policy
        4. Store the resulting deterministic policy for future use

        :param symbol: The stock symbol to train on
        :param sd: Start date for training period
        :param ed: End date for training period
        :param sv: Starting portfolio value (not directly used in training)
        """
        # Calculate start date with adequate lookback period
        lookback_start = sd - dt.timedelta(days=self.lookback * 2)

        # Fetch and prepare market data
        prices, data_df, _, _ = self._fetch_market_data(symbol, lookback_start, ed)

        # Calculate technical indicators
        percent_b, stoch, cci = self._compute_indicators(data_df)

        # Filter to relevant training period and handle missing values
        pb_train = percent_b.loc[lookback_start:ed].ffill().bfill()
        stoch_train = stoch.loc[lookback_start:ed].ffill().bfill()
        cci_train = cci.loc[lookback_start:ed].ffill().bfill()

        # Ensure indicators are aligned on common dates
        common_index = pb_train.index.intersection(stoch_train.index).intersection(cci_train.index)
        pb_train = pb_train.loc[common_index]
        stoch_train = stoch_train.loc[common_index]
        cci_train = cci_train.loc[common_index]

        # Get aligned price data for reward calculation
        prices_train = prices.loc[common_index]

        # Compute discretization bins for indicators
        self._compute_bins(pb_train, stoch_train, cci_train)

        # Initialize for training loop
        holdings = 0  # No initial position

        # Get first day's state
        first_date = common_index[0]
        s = self._discretize_state(
            pb_train.loc[first_date],
            stoch_train.loc[first_date],
            cci_train.loc[first_date]
        )

        # Initialize action
        a = self.learner.querysetstate(s)

        # Multiple training iterations for better convergence
        num_training_iterations = 2

        for iteration in range(num_training_iterations):
            if self.verbose:
                print(f"Training iteration {iteration+1}/{num_training_iterations}")

            # Reset for subsequent iterations
            if iteration > 0:
                a = self.learner.querysetstate(s)
                holdings = 0

            # Temporal difference learning loop
            for i in range(1, len(common_index)):
                date = common_index[i]
                prev_date = common_index[i-1]

                # Get next state
                s_prime = self._discretize_state(
                    pb_train.loc[date],
                    stoch_train.loc[date],
                    cci_train.loc[date]
                )

                # Calculate reward based on price movement and action taken
                daily_return = (prices_train.loc[date] / prices_train.loc[prev_date] - 1.0).values[0]
                impact_multiplier = 2.0  # Emphasize transaction costs

                # Apply a sophisticated reward function that penalizes ineffective actions
                if a == self.BUY and holdings <= 0:  # Enter long position
                    reward = daily_return - (self.impact * impact_multiplier) - self.commission
                elif a == self.SELL and holdings >= 0:  # Enter short position
                    reward = -daily_return - (self.impact * impact_multiplier) - self.commission
                else:  # HOLD or no change in position
                    reward = holdings * daily_return / 1000.0  # Scale by position size

                # Update portfolio holdings
                if a == self.BUY:
                    holdings = 1000
                elif a == self.SELL:
                    holdings = -1000

                # Update Q-values and get next action
                a = self.learner.query(s_prime, reward)

                # Update state
                s = s_prime

        # Extract deterministic policy from learned Q-values
        self.policy = {}
        for state in range(self.num_states):
            # Use querysetstate to get the greedy action for each state
            self.policy[state] = self.learner.querysetstate(state)

        # Disable exploration for future testing
        self.learner.rar = 0.0

        if self.verbose:
            print("Training complete: Policy successfully learned")

    def testPolicy(
        self,
        symbol: str = "IBM",
        sd: dt.datetime = dt.datetime(2009, 1, 1),
        ed: dt.datetime = dt.datetime(2010, 1, 1),
        sv: float = 10000,
    ) -> pd.DataFrame:
        """
        Apply the learned policy to generate trading decisions on out-of-sample data.

        This method:
        1. Computes the same indicators used in training
        2. Maps each market state to the corresponding learned action
        3. Generates a time series of trades based on the policy

        :param symbol: The stock symbol to test on
        :param sd: Start date for testing period
        :param ed: End date for testing period
        :param sv: Starting portfolio value (not directly used in testing)
        :return: DataFrame with trades for each day (+/-1000 shares or 0)
        :rtype: pandas.DataFrame
        """
        # Ensure model has been trained
        if self.pb_bins is None or self.stoch_bins is None or self.cci_bins is None:
            raise ValueError("Model not trained. Call add_evidence() first.")

        if not self.policy:
            raise ValueError("Policy not found. Call add_evidence() first.")

        # Calculate start date with lookback
        lookback_start = sd - dt.timedelta(days=self.lookback * 2)

        # Fetch and prepare market data
        _, data_df, _, _ = self._fetch_market_data(symbol, lookback_start, ed)

        # Calculate technical indicators
        percent_b, stoch, cci = self._compute_indicators(data_df)

        # Filter to test period
        test_dates = pd.date_range(sd, ed)
        pb_test = percent_b.loc[sd:ed].ffill().bfill()
        stoch_test = stoch.loc[sd:ed].ffill().bfill()
        cci_test = cci.loc[sd:ed].ffill().bfill()

        # Find common dates
        common_index = pb_test.index.intersection(stoch_test.index).intersection(cci_test.index)

        # Initialize trades DataFrame
        trades = pd.DataFrame(0, index=test_dates, columns=['Trades'])

        # Initialize holdings state
        holdings = 0

        # Deterministic action mapping for reproducibility
        date_action_map = {}

        # First pass - map each date to a state and corresponding policy action
        for date in common_index:
            # Get state at current date
            s = self._discretize_state(
                pb_test.loc[date],
                stoch_test.loc[date],
                cci_test.loc[date]
            )

            # Look up action from policy
            date_action_map[date] = self.policy.get(s, self.HOLD)  # Default to HOLD for unseen states

        # Second pass - apply actions to generate trades
        for date in common_index:
            action = date_action_map[date]

            # Generate trades based on action and current holdings
            if action == self.BUY:  # BUY signal
                if holdings == -1000:  # Currently short, need to go long
                    trades.loc[date, 'Trades'] = 2000  # Close short (1000) + open long (1000)
                    holdings = 1000
                elif holdings == 0:  # Currently flat
                    trades.loc[date, 'Trades'] = 1000
                    holdings = 1000
                # If already long, no action needed

            elif action == self.SELL:  # SELL signal
                if holdings == 1000:  # Currently long, need to go short
                    trades.loc[date, 'Trades'] = -2000  # Close long (1000) + open short (1000)
                    holdings = -1000
                elif holdings == 0:  # Currently flat
                    trades.loc[date, 'Trades'] = -1000
                    holdings = -1000
                # If already short, no action needed

        # Close any open position on the last day
        if holdings != 0 and common_index.size > 0:
            last_date = common_index[-1]
            trades.loc[last_date, 'Trades'] += -holdings

        if self.verbose:
            num_trades = (trades != 0).sum().values[0]
            print(f"Testing complete: Generated {num_trades} trades")

        return trades

if __name__ == "__main__":
    print("One does not simply think up a strategy")