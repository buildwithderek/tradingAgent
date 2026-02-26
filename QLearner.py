""""""
"""  		  	   		 	 	 			  		 			     			  	 
Template for implementing QLearner  (c) 2015 Tucker Balch  		  	   		 	 	 			  		 			     			  	 

Copyright 2018, Georgia Institute of Technology (Georgia Tech)  		  	   		 	 	 			  		 			     			  	 
Atlanta, Georgia 30332  		  	   		 	 	 			  		 			     			  	 
All Rights Reserved  		  	   		 	 	 			  		 			     			  	 

Template code for CS 4646/7646  		  	   		 	 	 			  		 			     			  	 

Georgia Tech asserts copyright ownership of this template and all derivative  		  	   		 	 	 			  		 			     			  	 
works, including solutions to the projects assigned in this course. Students  		  	   		 	 	 			  		 			     			  	 
and other users of this template code are advised not to share it with others  		  	   		 	 	 			  		 			     			  	 
or to make it available on publicly viewable websites including repositories  		  	   		 	 	 			  		 			     			  	 
such as github and gitlab.  This copyright statement should not be removed  		  	   		 	 	 			  		 			     			  	 
or edited.  		  	   		 	 	 			  		 			     			  	 

We do grant permission to share solutions privately with non-students such  		  	   		 	 	 			  		 			     			  	 
as potential employers. However, sharing with other current or future  		  	   		 	 	 			  		 			     			  	 
students of CS 7646 is prohibited and subject to being investigated as a  		  	   		 	 	 			  		 			     			  	 
GT honor code violation.  		  	   		 	 	 			  		 			     			  	 

-----do not edit anything above this line---  		  	   		 	 	 			  		 			     			  	 

Student Name: Tucker Balch (replace with your name)  		  	   		 	 	 			  		 			     			  	 
GT User ID: tb34 (replace with your User ID)  		  	   		 	 	 			  		 			     			  	 
GT ID: 900897987 (replace with your GT ID)  		  	   		 	 	 			  		 			     			  	 
"""

import random as rand

import numpy as np


class QLearner(object):
    """
    This is a Q learner object.

    :param num_states: The number of states to consider.
    :type num_states: int
    :param num_actions: The number of actions available.
    :type num_actions: int
    :param alpha: The learning rate used in the update rule. Should range between 0.0 and 1.0 with 0.2 as a typical value.
    :type alpha: float
    :param gamma: The discount rate used in the update rule. Should range between 0.0 and 1.0 with 0.9 as a typical value.
    :type gamma: float
    :param rar: Random action rate: the probability of selecting a random action at each step. Should range between 0.0 (no random actions) to 1.0 (always random action) with 0.5 as a typical value.
    :type rar: float
    :param radr: Random action decay rate, after each update, rar = rar * radr. Ranges between 0.0 (immediate decay to 0) and 1.0 (no decay). Typically 0.99.
    :type radr: float
    :param dyna: The number of dyna updates for each regular update. When Dyna is used, 200 is a typical value.
    :type dyna: int
    :param verbose: If “verbose” is True, your code can print out information for debugging.
    :type verbose: bool
    """

    def __init__(
            self,
            num_states=100,
            num_actions=4,
            alpha=0.2,
            gamma=0.9,
            rar=0.5,
            radr=0.99,
            dyna=0,
            verbose=False,
    ):
        """
        Constructor method
        """
        # define states, actions, rewards
        self.verbose = verbose
        self.num_states = num_states
        self.num_actions = num_actions
        self.gamma = gamma  # discounted rate
        self.alpha = alpha
        self.s = 0
        self.a = 0
        self.Q_table = np.zeros((num_states, num_actions))  # Think of it as a table that is two-dimensional
        self.rar = rar
        self.radr = radr
        self.dyna = dyna
        # Initialize the model components if Dyna is enabled
        if dyna > 0:
            self.Tc = np.ones((num_states, num_actions, num_states)) * 0.00001
            self.R_prime = np.zeros((num_states, num_actions))
            self.visited_sa = set()
            self.visited_sa_list = []

    def author(self):
        return 'dpunaro3'

    def querysetstate(self, s):
        """
        Update the state without updating the Q-table

        :param s: The new state
        :type s: int
        :return: The selected action
        :rtype: int
        """
        self.s = s
        # 1. Success depends on exploration
        # 2. Choose random actions with probability alpha
        # take this state go into the Q table and take this action that corresponds to the maximum Q value
        if rand.random() < self.rar:  # need to explore first, flip a coin based on self.rar probability (50%)
            # Choose random actions first then eventually we are not choosing random actions anymore
            action = rand.randint(0, self.num_actions - 1)
        else:
            action = np.argmax(self.Q_table[s, :])
        self.a = action
        # take this action, results in an s_prime and reward
        # handle it in query
        if self.verbose:
            print(f"s = {s}, a = {action}")
        return action

    def query(self, s_prime, r):
        """
        Update the Q table and return an action

        :param s_prime: The new state
        :type s_prime: int
        :param r: The immediate reward
        :type r: float
        :return: The selected action
        :rtype: int
        """
        # results in two new things
        # 1. s_ prime
        # 2. reward
        # Q_prime[s,a] = (1 - alpha) * Q[s,a] + alpha * (immediate reward + gamma * Q[s_prime, argmax_a_prime(Q[s_prime,a_prime]))
        # Needs to take all this information update Q-Table
        old_value = self.Q_table[self.s, self.a]  # old value
        Q_value_update_rule = (1 - self.alpha) * old_value + self.alpha * (
                    r + self.gamma * self.Q_table[s_prime, np.argmax(self.Q_table[s_prime, :])])
        self.Q_table[self.s, self.a] = Q_value_update_rule

        # 2. Dyna-Q components (if enabled)
        if self.dyna > 0:
            # Learn Model: Update T_prime[s,a,s_prime] and R_prime[s,a]
            self._update_model(self.s, self.a, s_prime, r)

            # Hallucinate experiences and update Q
            self._hallucinate_experiences_vectorized(self.dyna)

        if rand.random() < self.rar:
            action = rand.randint(0, self.num_actions - 1)
        else:
            action = np.argmax(self.Q_table[s_prime, :])
        self.s = s_prime
        self.a = action
        # after each iteration need to make the  random probability smaller and smaller
        self.rar = self.rar * self.radr

        if self.verbose:
            print(f"s = {s_prime}, a = {action}, r={r}")

        return action

    def _update_model(self, s, a, s_prime, r):
        """
        Learn the model by updating Tc[s,a,s_prime] and R_prime[s,a].

        :param s: Current state
        :param a: Action taken
        :param s_prime: Resulting next state
        :param r: Reward received
        """
        if (s, a) not in self.visited_sa:
            self.visited_sa.add((s, a))
            self.visited_sa_list.append((s, a))
        self.Tc[s, a, s_prime] += 1
        self.R_prime[s, a] = (1 - self.alpha) * self.R_prime[s, a] + self.alpha * r

    def _hallucinate_experiences_vectorized(self, num_iterations):
        """
        This creates a hallucinations that the Q learner model will later use. This function took a lot of refactoring
        and rethinking of each piece.

        """
        if not self.visited_sa_list:
            return

        # Convert visited (s,a) pairs to a NumPy array of shape (N,2)
        candidates = np.array(self.visited_sa_list, dtype=np.int64)
        N = candidates.shape[0]

        # Sample num_iterations indices
        indices = np.random.randint(0, N, size=num_iterations)
        sampled_pairs = candidates[indices]  # shape: (num_iterations, 2)
        s_array = sampled_pairs[:, 0]
        a_array = sampled_pairs[:, 1]

        counts = self.Tc[s_array, a_array, :]
        total_counts = np.sum(counts, axis=1)
        probabilities = counts / total_counts[:, None]
        # office hours
        cum_probs = np.cumsum(probabilities, axis=1)
        rand_vals = np.random.rand(num_iterations)
        s_primes = np.argmax(cum_probs >= rand_vals[:, None], axis=1)  # This was one of the most important lines

        # Update: (needed to vectorize for a batch of state action pairs instead of one single state)
        r_array = self.R_prime[s_array, a_array]
        best_future_values = np.max(self.Q_table[s_primes, :], axis=1)
        current_q = self.Q_table[s_array, a_array]  # had to consider current q
        updated_q = current_q + self.alpha * (r_array + self.gamma * best_future_values - current_q)
        self.Q_table[s_array, a_array] = updated_q


if __name__ == "__main__":
    print("Remember Q from Star Trek? Well, this isn't him")
