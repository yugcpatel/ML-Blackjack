"""Compatibility entry point for Milestone 1 Monte Carlo plots."""

import sys

from src.monte_carlo import plot_monte_carlo_m1

if __name__ == "__main__":
    plot_monte_carlo_m1.main()
else:
    sys.modules[__name__] = plot_monte_carlo_m1
