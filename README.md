# shoplearn — a shop manager that learns, stops and continues

![tests](https://github.com/Aidana060123/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)

Lab 08, Reinforcement Learning, Narxoz University.

In Lab 07 my Q-learning agent lived in a notebook. When the notebook closed, it forgot everything.
Now it is a program. It learns how many units to order in a small shop, it **saves what it learned
in a file** (a *checkpoint*), and later it **continues from that file**. Training in two sessions
gives the same table as training in one session, bit for bit.

The assignment is in the
[template repository](https://github.com/unreal-kz/lab-08-AI-course). My design notes are in
[DESIGN.md](DESIGN.md).

## What you need

- Python **3.12**
- git

No GPU, no API key.

## Install (from a fresh clone)

macOS / Linux:

```bash
git clone https://github.com/Aidana060123/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell): use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`.

`requirements.txt` has exact versions (`==`) and the line `-e .`, which installs this package.

## Run the tests

```bash
python -m pytest
```

The tests also run on GitHub Actions after every push
(see the *Actions* tab, file `.github/workflows/tests.yml`).

## Use the program

The discount factor is γ = 0.95. The checkpoint is a JSON file; I use the ending `.ckpt`
(git ignores these files).

### 1. Train

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 1 --out shop.ckpt
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee in tenge | integer ≥ 0 |
| `--days` | days to train **in this run** | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--out` | file to write | a path |
| `--resume` | file to continue from | a path (optional) |
| `--alpha` | first step size, default 0.5 | in (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, `inf` allowed |
| `--epsilon` | exploration, default 0.2 | in [0, 1] |

### 2. Continue training later

```bash
python -m shoplearn train --fee 200 --days 2000 --seed 1 --resume shop.ckpt --out shop.ckpt
```

`--fee` and `--seed` must be the same as in the file. You can leave out `--alpha`, `--half-life`
and `--epsilon`; then the saved values are used. If you give them, they must be the same.

The program does **not** replay the old days. It loads the table, the shop and both random
generators and goes on.

### 3. Evaluate

```bash
python -m shoplearn evaluate shop.ckpt
```

It prints one JSON object. Example: the file after step 1 only (3000 days), on my machine:

```json
{"days_trained": 3000, "fee": 200, "seed": 1, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "score": 5317.837876702041, "optimum": 6065.478214693591, "regret": 747.64033799155,
 "policy": [3, 4, 0, 0, 0, 0, 1, 0, 0, 0, 0], "policy_in_words": "irregular",
 "q_sha256": "7ba4d3f10e3250808d26b1323c509b17a1c73004ff97d697396378ea142c11fb"}
```

(On the screen it is one line.) Training 1000 days and then resuming for 2000 days gives the same
`q_sha256`; I checked it.

- `score`: expected discounted profit of the greedy policy of the table
- `optimum`: the score of value iteration (the best possible)
- `regret`: `optimum - score` (smaller is better)
- `policy`: the order for stock 0, 1, …, 10

### 4. Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

It runs the order-up-to sweep, value iteration and Q-learning (seeds 0, 1, 2) and prints one
JSON object with `regret_mean` and `score_sd` for every route.

### When something is wrong

A missing or damaged checkpoint, a wrong argument, or a resume with other settings gives a short
message on standard error and a non-zero exit code. There is no Python traceback, and `--out` is
not written. Examples:

```text
$ python -m shoplearn evaluate nothing.ckpt
shoplearn: error: checkpoint nothing.ckpt does not exist

$ python -m shoplearn train --fee 100 --days 10 --seed 1 --resume shop.ckpt --out shop.ckpt
shoplearn: error: --fee 100 does not match the checkpoint (200)
```

Exit code 2 means a wrong argument, exit code 1 means a problem with a checkpoint or a mismatch.

## Files

```
shoplearn/
  learners.py     my three functions from Lab 07
  training.py     the Q-learning loop, cut so it can stop and continue
  checkpoint.py   save / load the JSON checkpoint (version, checksum)
  cli.py          the command line (argparse)
  __main__.py     makes "python -m shoplearn" work
lab08_core.py     the shop and the harness (supplied, not changed)
tests/            pytest tests
.github/workflows/tests.yml   CI
requirements.txt  pinned versions
pyproject.toml    package settings and pytest settings
DESIGN.md         design notes
```
