"""Compatibility entry point for Milestone 1 Monte Carlo training."""

import sys

from src.monte_carlo import train_monte_carlo_m1

if __name__ == "__main__":
    train_monte_carlo_m1.main()
else:
    sys.modules[__name__] = train_monte_carlo_m1
