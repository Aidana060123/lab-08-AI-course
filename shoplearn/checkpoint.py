"""Save a ``TrainingState`` to a JSON file and load it back.

File layout (format version 1)::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "...", "data": {...}}

``sha256`` is the hash of ``data`` written in a fixed way, so a changed or broken file is found.
Python's ``json`` writes every float with enough digits to read back the same number, and it
writes ``-inf`` as ``-Infinity``; so the table comes back bit for bit.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

import lab08_core as core
from shoplearn.training import Settings, TrainingState

FORMAT_NAME = "shoplearn-checkpoint"
FORMAT_VERSION = 1


class CheckpointError(Exception):
    """The checkpoint file is missing, broken or of a version we cannot read."""


def _canonical(data: dict) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def _digest(data: dict) -> str:
    return hashlib.sha256(_canonical(data).encode("utf-8")).hexdigest()


def to_dict(state: TrainingState) -> dict:
    """The training state as plain values for JSON."""
    s = state.settings
    return {
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": s.half_life,
        "epsilon": s.epsilon,
        "days_trained": state.days_trained,
        "q": state.q.tolist(),
        "visits": state.visits.tolist(),
        "env": state.env.get_state(),
        "agent_rng": state.agent_rng.bit_generator.state,
    }


def save(state: TrainingState, path: str | os.PathLike) -> None:
    """Write the checkpoint. We write a temporary file first and then rename it,
    so a crash never leaves half a file at ``path``."""
    data = to_dict(state)
    doc = {"format": FORMAT_NAME, "version": FORMAT_VERSION, "sha256": _digest(data), "data": data}
    path = Path(path)
    folder = path.parent if str(path.parent) else Path(".")
    try:
        fd, tmp = tempfile.mkstemp(prefix=".shoplearn-", suffix=".tmp", dir=folder)
    except OSError as exc:
        raise CheckpointError(f"cannot write {path}: {exc.strerror}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        os.replace(tmp, path)
    except OSError as exc:
        Path(tmp).unlink(missing_ok=True)
        raise CheckpointError(f"cannot write {path}: {exc.strerror}") from exc


def _number(data: dict, key: str, kind: type) -> float | int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float) if kind is float else int):
        raise CheckpointError(f"field '{key}' has the wrong type")
    return kind(value)


def _table(data: dict, key: str, mask: np.ndarray) -> np.ndarray:
    try:
        table = np.array(data[key], dtype=float)
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"field '{key}' is not a table of numbers") from exc
    if table.shape != mask.shape:
        raise CheckpointError(f"field '{key}' has shape {table.shape}, expected {mask.shape}")
    return table


def from_dict(data: dict) -> TrainingState:
    """Rebuild a ``TrainingState``; raise ``CheckpointError`` if something does not fit."""
    if not isinstance(data, dict):
        raise CheckpointError("the 'data' part is not an object")
    try:
        settings = Settings(
            fee=_number(data, "fee", int),
            seed=_number(data, "seed", int),
            alpha=_number(data, "alpha", float),
            half_life=_number(data, "half_life", float),
            epsilon=_number(data, "epsilon", float),
        )
        days = _number(data, "days_trained", int)
        if settings.fee < 0 or settings.seed < 0 or days < 0:
            raise CheckpointError("fee, seed and days_trained must not be negative")
        params = settings.params()
        mask = core.legal_mask(params)
        q = _table(data, "q", mask)
        visits = _table(data, "visits", mask)
        if not (np.isfinite(q[mask]).all() and np.isneginf(q[~mask]).all()):
            raise CheckpointError("the Q table has wrong values (legal orders must be finite)")
        env = core.InventoryEnv(params)
        env.set_state(data["env"])
        if env.get_state()["stock"] is None:
            raise CheckpointError("the saved shop was never started")
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = data["agent_rng"]
    except KeyError as exc:
        raise CheckpointError(f"field {exc} is missing") from exc
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"a saved value is not valid ({exc})") from exc
    if not math.isfinite(settings.alpha) or not math.isfinite(settings.epsilon):
        raise CheckpointError("alpha and epsilon must be finite")
    return TrainingState(settings, days, q, visits, env, agent_rng)


def load(path: str | os.PathLike) -> TrainingState:
    """Read a checkpoint written by ``save``."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise CheckpointError(f"checkpoint {path} does not exist") from exc
    except IsADirectoryError as exc:
        raise CheckpointError(f"checkpoint {path} is a folder, not a file") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"checkpoint {path} is damaged (not valid JSON, maybe cut off)") from exc
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_NAME:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if doc.get("version") != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint {path} has format version {doc.get('version')!r}; "
            f"this program reads version {FORMAT_VERSION} only")
    data = doc.get("data")
    if not isinstance(data, dict) or doc.get("sha256") != _digest(data):
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    try:
        return from_dict(data)
    except CheckpointError as exc:
        raise CheckpointError(f"checkpoint {path} is damaged: {exc}") from exc
