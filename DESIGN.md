# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11, `-inf` for orders that do not fit) | Saved | This is what the agent learned. It is the main result. |
| Visit counts of every (stock, order) pair | Saved | The step size is `alpha / (1 + visits / half_life)`. Without the counts the next step sizes are wrong, and the table is not the same. |
| Shop state: stock now, day of the 100-day episode, state of the demand generator | Saved (`InventoryEnv.get_state()`) | Tomorrow's demand and the end of the episode depend on them. |
| State of the agent's own random generator (exploration) | Saved (`bit_generator.state`) | The epsilon-greedy choices must go on with the same random numbers. |
| Fee, seed, alpha, half-life, epsilon | Saved | To rebuild the shop and to check that a resume uses the same settings. |
| Total days trained | Saved | `evaluate` prints it. |
| Format name, version, SHA-256 checksum | Saved | To find a wrong, old or broken file. |
| Legal-order mask, shop model (P, R) | Recomputed | They follow from the fee in a few milliseconds. |
| Greedy policy, score, optimum (value iteration), regret, `q_sha256` | Recomputed by `evaluate` | They follow from the table and the fee. Saving them would only make a second copy that could disagree. |

**Why I do not save only fee, seed and days and replay them.** Replaying is possible, because the
program is deterministic. But:

- **Cost.** Replay time grows with all the old days. On my machine 100 000 days take about 3.1 s
  (`train --days 100000`), but a resume of 1 day from that checkpoint takes about 0.2 s (mostly
  Python start). With replay, every new session pays for all the old ones again. The checkpoint
  has a fixed size (about 3.3 KB), however long we train.
- **What would break it.** Replay gives the same table only if *everything* is the same: my three
  functions, `lab08_core.py`, numpy's random generator and even floating-point order. If I fix a
  line in `q_update`, or numpy changes a generator, an old "checkpoint" silently gives a different
  table. A saved table stays what it was.
- The task also says it directly: the program must remember, not replay.

## 2. Tools and storage

- **Checkpoint format: JSON** (with a version number and a SHA-256 checksum of the data).
  *Alternative:* `numpy.savez` (`.npz`) or `pickle`. *Why JSON:* the shop's own
  `get_state()` is made for JSON; a person can open and read the file; Python's `json` writes
  every float so that it reads back exactly the same (bit for bit), and it writes `-inf` as
  `-Infinity`. `pickle` can run code when it loads a file, so it is not safe for files from
  other people. `.npz` cannot hold the random-generator state (a dict) in a clean way.
- **Command line library: `argparse`** (standard library). *Alternative:* `click` or `typer`.
  *Why:* no extra dependency, sub-commands and type checks are built in. I give each argument a
  type function that checks the allowed range, and I changed `error()` so the message is short.
- **Test tool: `pytest`.** *Alternative:* `unittest`. *Why:* short tests with plain `assert`,
  `tmp_path` for temporary files, `parametrize` for many bad inputs with one test, `monkeypatch`
  to count calls of `q_update` (to prove that resume does not replay).
- **Dependency pinning: `requirements.txt` with `==` versions** and `-e .` (the package is
  described in `pyproject.toml`). *Alternative:* `uv sync` with `uv.lock`. *Why:* it needs only
  `pip`, which comes with Python; the project has one real dependency (numpy), so a lock tool
  gives little extra. I tested the install in a fresh Python 3.12 virtual environment.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`, on every push and pull request).
  *Alternative:* GitLab CI or running tests by hand. *Why:* the code is on GitHub, so it needs no
  extra account. The job installs the pinned versions on Python 3.12, runs `pytest`, and then runs
  the README commands (train, resume, evaluate, compare) as a smoke test.

## 3. Failure behaviour

All of these end with a short message on standard error, a non-zero exit code, no traceback, and
`--out` is not written. `--out` is written to a temporary file first and then renamed, so even a
crash in the middle never leaves half a file.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file does not exist | `checkpoint ... does not exist`, exit 1 | `test_cli.py::test_missing_checkpoint`, `test_resume.py::test_missing_checkpoint_raises` |
| Checkpoint cut off / empty / not JSON / random bytes | `... is damaged (not valid JSON, maybe cut off)`, exit 1 | `test_cli.py::test_damaged_checkpoint[cut,empty,garbage]`, `test_resume.py::test_damaged_checkpoint_raises` |
| Checkpoint changed by hand (still valid JSON) | `... is damaged (checksum does not match)`, exit 1 | `test_cli.py::test_damaged_checkpoint[edit]` |
| Other format version | `... has format version 2; this program reads version 1 only`, exit 1 | `test_cli.py::test_damaged_checkpoint[version]` |
| Missing argument, unknown command, number out of range, not a number, `nan` | argparse message of one line + hint, exit 2 | `test_cli.py::test_bad_arguments` (14 cases) |
| Resume with other fee, seed, alpha, half-life or epsilon | `--fee 100 does not match the checkpoint (200)`, exit 1; old file unchanged | `test_cli.py::test_resume_mismatch_is_an_error` (5 cases) |
| `--out` in a folder that does not exist | `cannot write ...`, exit 1 | `test_cli.py::test_out_in_missing_folder` |
| Ctrl+C during training | `stopped by the user, nothing was saved`, exit 130 | not tested automatically |

**One failure I do not handle:** two programs that write the **same** `--out` file at the same
time. Each one renames its own temporary file, so the file is never broken, but the last one wins
and the other session's days are lost without a message. To handle it I would need a lock file
(for example with `fcntl.flock`, or a `.lock` file created with `O_EXCL`) and a check that the
file did not change since it was loaded.

## 4. AI-use declaration

- **Tool:** Claude Code (Anthropic), a coding assistant.
- **What I wrote myself:** the code of the program and the design. This includes the three
  functions in `shoplearn/learners.py` (`bellman_backup`, `epsilon_greedy`, `q_update`) from
  Lab 07, the training loop in `shoplearn/training.py`, the checkpoint code in
  `shoplearn/checkpoint.py`, the command line in `shoplearn/cli.py`, the tests, the CI
  workflow, the README and these design notes. `lab08_core.py` is supplied by the course and
  I did not change it.
- **What the AI helped with:** it was a helper, not the author. I used it to explain ideas
  (for example how to save and restore the state of a random generator, and how to write a file
  safely through a temporary file), to suggest test cases and to point out mistakes and unclear
  wording. I decided what to keep, and I wrote the final text and code myself.
- **What I checked:** I ran the tests and the README commands myself, and every number in this
  file and in the README was printed by my program. I read every file and I can explain every
  line.
