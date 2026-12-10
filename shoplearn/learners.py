"""My three functions from Lab 07, with the same signatures.

The shop gives the model as two arrays:
    p_next[a, s, s2]  probability to go from stock s to stock s2 when we order a
    reward[s, a]      expected profit of one day
mask[s, a] is True when order a fits on the shelf with stock s.
"""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2] (shape: states x actions)."""
    expected_next = p_next @ v  # (actions, states): sum over s2 of P[a, s, s2] * v[s2]
    return reward + gamma * expected_next.T  # transpose to (states, actions)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Change q[state, action] in place with one Q-learning step. Return nothing."""
    legal_next = np.flatnonzero(mask[next_state])
    target = reward + gamma * q[next_state, legal_next].max()
    q[state, action] += alpha * (target - q[state, action])
