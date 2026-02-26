"""
Entry point for Project 8: Strategy Evaluation.
Runs all necessary components to generate charts and data for the report.
"""

import ManualStrategy
import experiment1
import experiment2
import numpy as np
import random

def author():
    """
    :return: The GT username of the student
    :rtype: str
    """
    return 'dpunaro3'

def main():
    # 1. Set random seed using my GT ID, I wanted to make sure my graphs were correct.
    np.random.seed(904077030)
    random.seed(904077030)

    ManualStrategy.main()
    experiment1.experiment1()
    experiment2.experiment2()

# 2. Main execution block
if __name__ == "__main__":
    main()