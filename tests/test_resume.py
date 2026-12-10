"""The part that remembers: training in several sessions must equal training once."""

import json

import numpy as np
import pytest

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, new_training, train


def fresh(days, **kw):
    state = new_training(Settings(fee=kw.pop("fee", 200), seed=kw.pop("seed", 3), **kw))
    train(state, days)
    return state


def reference_q(days, fee=200, seed=3, alpha=0.5, half_life=50.0, epsilon=0.2):
    """The Q table that the supplied ``run_q_learning`` builds.

    The function returns only the policy, not the table, so we catch the table when it calls
    ``greedy_policy`` at the end."""
    captured = {}
    original = core.greedy_policy

    def spy(q, mask, name="greedy"):
        captured["q"] = q.copy()
        return original(q, mask, name)

    core.greedy_policy = spy
    try:
        core.run_q_learning(core.ShopParams(order_fixed_cost=fee), GAMMA, days, seed,
                            epsilon_greedy, q_update, alpha, half_life, epsilon)
    finally:
        core.greedy_policy = original
    return captured["q"]


@pytest.mark.parametrize("days", [1, 99, 100, 101, 750])
def test_same_table_as_run_q_learning(days):
    assert np.array_equal(fresh(days).q, reference_q(days))


def test_same_table_with_other_settings():
    got = fresh(333, fee=0, seed=11, alpha=0.3, half_life=float("inf"), epsilon=0.05).q
    want = reference_q(333, fee=0, seed=11, alpha=0.3, half_life=float("inf"), epsilon=0.05)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("a,b", [(1, 1), (100, 100), (37, 263), (250, 1)])
def test_resume_is_bit_for_bit(tmp_path, a, b):
    path = tmp_path / "ck.json"
    first = fresh(a)
    checkpoint.save(first, path)
    second = checkpoint.load(path)
    train(second, b)
    once = fresh(a + b)
    assert second.days_trained == a + b
    assert np.array_equal(second.q, once.q)
    assert np.array_equal(second.visits, once.visits)


def test_three_sessions(tmp_path):
    path = tmp_path / "ck.json"
    state = fresh(120)
    for days in (80, 300):
        checkpoint.save(state, path)
        state = checkpoint.load(path)
        train(state, days)
    assert np.array_equal(state.q, fresh(500).q)


def test_round_trip_keeps_everything(tmp_path):
    path = tmp_path / "ck.json"
    state = fresh(150)
    checkpoint.save(state, path)
    back = checkpoint.load(path)
    assert np.array_equal(back.q, state.q)  # -inf entries too
    assert back.env.get_state() == json.loads(json.dumps(state.env.get_state()))
    assert back.agent_rng.random() == state.agent_rng.random()


def test_resume_does_not_replay(tmp_path, monkeypatch):
    """Resuming for 5 days must call the learner 5 times, not 5 + the old days."""
    path = tmp_path / "ck.json"
    checkpoint.save(fresh(400), path)
    state = checkpoint.load(path)
    calls = []
    import shoplearn.training as training
    real = training.q_update
    monkeypatch.setattr(training, "q_update", lambda *a: (calls.append(1), real(*a)))
    train(state, 5)
    assert len(calls) == 5


@pytest.mark.parametrize("damage", [
    lambda t: t[: len(t) // 2],                       # cut off
    lambda t: "",                                     # empty
    lambda t: t.replace('"fee": 200', '"fee": 201'),  # changed by hand
    lambda t: "[1, 2, 3]",                            # not our format
    lambda t: t.replace('"version": 1', '"version": 99'),
])
def test_damaged_checkpoint_raises(tmp_path, damage):
    path = tmp_path / "ck.json"
    checkpoint.save(fresh(10), path)
    path.write_text(damage(path.read_text()))
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.load(path)


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(checkpoint.CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nope.json")
