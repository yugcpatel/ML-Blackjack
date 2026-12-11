import numpy as np

from src.monte_carlo import MonteCarloAgent
from src.monte_carlo.plot_monte_carlo_m1 import DEALER_CARDS, STAND, UNVISITED, policy_grids


def test_heatmap_shows_visited_states_even_when_returns_average_to_zero():
    agent = MonteCarloAgent()
    state = (16, 10, 0)
    agent.update([(state, 0, 1.0)])
    agent.update([(state, 0, -1.0)])
    assert not agent.q_table[state].any()

    grid, basic = policy_grids(agent, 0, [16])
    dealer_column = DEALER_CARDS.index(10)
    assert grid[0, dealer_column] == STAND
    assert basic[0, dealer_column] != UNVISITED
    assert np.count_nonzero(grid) == 1
