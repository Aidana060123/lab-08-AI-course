"""The Q-learning loop of ``lab08_core.run_q_learning``, cut into pieces that can stop and go on.

``run_q_learning`` keeps everything in local variables. Here the same things live in one
``TrainingState`` object, so we can save it to a file after N days and load it later.
The order of the operations is exactly the same, so the table is the same bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass
class Settings:
    """What the user chose. These must not change between sessions."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def params(self) -> core.ShopParams:
        """The shop with this delivery fee."""
        return core.ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything the loop needs to continue as if it never stopped."""

    settings: Settings
    days_trained: int
    q: np.ndarray        # (11, 11), -inf for orders that do not fit
    visits: np.ndarray   # (11, 11), how many times each pair was updated
    env: core.InventoryEnv
    agent_rng: np.random.Generator

    @property
    def mask(self) -> np.ndarray:
        """True where the order fits on the shelf."""
        return core.legal_mask(self.env.params)


def new_training(settings: Settings) -> TrainingState:
    """Day 0: the same start as ``run_q_learning`` (same seeds, same empty table)."""
    params = settings.params()
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = core.InventoryEnv(params)
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    env.reset(seed=env_seed)
    return TrainingState(settings, 0, q, visits, env, agent_rng)


def train(state: TrainingState, days: int) -> None:
    """Live ``days`` more days in the shop and learn from them (changes ``state`` in place)."""
    s = state.settings
    mask = state.mask
    q, visits, env = state.q, state.visits, state.env
    stock = env.get_state()["stock"]  # the stock the manager sees this morning
    for _ in range(days):
        action = int(epsilon_greedy(q, stock, s.epsilon, mask, state.agent_rng))
        next_stock, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[stock, action] / s.half_life)
        visits[stock, action] += 1
        q_update(q, stock, action, reward, next_stock, step, GAMMA, mask)
        stock = next_stock
        if terminated or truncated:
            stock, _ = env.reset()  # seed=None keeps the demand stream going
    state.days_trained += days
