"""The program as a user runs it: ``python -m shoplearn ...`` in a new process."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, check=False):
    result = subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                            cwd=ROOT, capture_output=True, text=True, timeout=300)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def train(out, days, *extra, fee=200, seed=1):
    return run("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)


def evaluate(path):
    result = run("evaluate", path, check=True)
    return json.loads(result.stdout)  # exactly one JSON object


def assert_clean_error(result):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert result.stderr.strip()
    assert len(result.stderr.strip().splitlines()) <= 3


def test_train_then_evaluate(tmp_path):
    out = tmp_path / "ck.json"
    assert train(out, 500).returncode == 0
    report = evaluate(out)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"):
        assert key in report
    assert report["days_trained"] == 500 and report["fee"] == 200 and report["seed"] == 1
    assert len(report["policy"]) == 11
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6


def test_two_sessions_equal_one(tmp_path):
    once, twice = tmp_path / "once.json", tmp_path / "twice.json"
    train(once, 700)
    train(twice, 250)
    assert train(twice, 450, "--resume", twice).returncode == 0  # same file in and out
    assert evaluate(once)["q_sha256"] == evaluate(twice)["q_sha256"]
    assert evaluate(twice)["days_trained"] == 700


def test_same_command_same_table(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    train(a, 300, "--half-life", "inf", "--epsilon", "0.1")
    train(b, 300, "--half-life", "inf", "--epsilon", "0.1")
    assert evaluate(a)["q_sha256"] == evaluate(b)["q_sha256"]


def test_compare_prints_three_routes():
    report = json.loads(run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2, check=True).stdout)
    assert report["n_seeds"] == 2 and report["days"] == 300
    names = [r["route"] for r in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for r in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= set(r)


@pytest.mark.parametrize("args", [
    ["train", "--days", 5, "--seed", 1, "--out", "X"],                        # --fee missing
    ["train", "--fee", -1, "--days", 5, "--seed", 1, "--out", "X"],
    ["train", "--fee", 0, "--days", 0, "--seed", 1, "--out", "X"],
    ["train", "--fee", 0, "--days", 5, "--seed", -3, "--out", "X"],
    ["train", "--fee", 0, "--days", "ten", "--seed", 1, "--out", "X"],
    ["train", "--fee", 0, "--days", 5, "--seed", 1, "--out", "X", "--alpha", 0],
    ["train", "--fee", 0, "--days", 5, "--seed", 1, "--out", "X", "--alpha", 1.5],
    ["train", "--fee", 0, "--days", 5, "--seed", 1, "--out", "X", "--half-life", 0],
    ["train", "--fee", 0, "--days", 5, "--seed", 1, "--out", "X", "--epsilon", 1.1],
    ["train", "--fee", 0, "--days", 5, "--seed", 1, "--out", "X", "--epsilon", "nan"],
    ["compare", "--fee", 0, "--days", 5, "--n-seeds", 1],
    ["evaluate"],
    ["fly"],
    [],
])
def test_bad_arguments(tmp_path, args):
    args = [tmp_path / "out.json" if a == "X" else a for a in args]
    result = run(*args)
    assert_clean_error(result)
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("extra", [
    ["--fee", 100, "--seed", 1],
    ["--fee", 200, "--seed", 2],
    ["--fee", 200, "--seed", 1, "--alpha", 0.3],
    ["--fee", 200, "--seed", 1, "--half-life", "inf"],
    ["--fee", 200, "--seed", 1, "--epsilon", 0.5],
])
def test_resume_mismatch_is_an_error(tmp_path, extra):
    ck, out = tmp_path / "ck.json", tmp_path / "out.json"
    train(ck, 50)
    before = ck.read_bytes()
    result = run("train", "--days", 10, "--out", out, "--resume", ck, *extra)
    assert_clean_error(result)
    assert "does not match" in result.stderr
    assert not out.exists()
    assert ck.read_bytes() == before


def test_resume_with_matching_settings_is_fine(tmp_path):
    ck = tmp_path / "ck.json"
    train(ck, 50, "--alpha", "0.3")
    result = train(ck, 10, "--resume", ck, "--alpha", "0.3", "--half-life", "50", "--epsilon", "0.2")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("damage", ["cut", "empty", "edit", "version", "garbage"])
def test_damaged_checkpoint(tmp_path, damage):
    ck, out = tmp_path / "ck.json", tmp_path / "out.json"
    train(ck, 50)
    text = ck.read_text()
    ck.write_text({"cut": text[:-40], "empty": "", "edit": text.replace('"days_trained": 50', '"days_trained": 5'),
                   "version": text.replace('"version": 1', '"version": 2'),
                   "garbage": "\x00\x01 hello"}[damage])
    for result in (run("evaluate", ck), train(out, 5, "--resume", ck)):
        assert_clean_error(result)
    assert not out.exists()


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "out.json"
    for result in (run("evaluate", tmp_path / "nope.json"),
                   train(out, 5, "--resume", tmp_path / "nope.json")):
        assert_clean_error(result)
        assert "does not exist" in result.stderr
    assert not out.exists()


def test_out_in_missing_folder(tmp_path):
    assert_clean_error(train(tmp_path / "no" / "such" / "dir.json", 5))
