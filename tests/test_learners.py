"""My Lab 07 functions must still pass the checks of lab08_core."""

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_core_check():
    core.check_bellman_backup(bellman_backup)


def test_q_learning_passes_core_check():
    core.check_q_learning(epsilon_greedy, q_update)


def test_bellman_backup_with_fee():
    core.check_bellman_backup(bellman_backup, core.ShopParams(order_fixed_cost=200))


def test_epsilon_greedy_never_picks_illegal_order():
    params = core.ShopParams()
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    rng = np.random.default_rng(1)
    for _ in range(300):
        assert mask[10, epsilon_greedy(q, 10, 1.0, mask, rng)]
