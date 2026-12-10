# Battleship: Three Q-learning Methods

A local check-in demo comparing **Raw-board Q-learning**, **Belief-state Q-learning** and **Opponent Belief Q-learning** on the same 4×4 Battleship layout. Each unshot cell displays its actual Q value, and the next selected shot is highlighted.

Three trained checkpoints are included. Starting the demo loads these models; it does not retrain them.

## Quick start

Requires **Python 3.12 or newer** and a web browser. No additional Python packages are needed for this standalone demo.

From the repository root on branch `qlearning-checkin-demo`:

```bash
cd qlearning-demo
python3 demo.py
```

Open **http://127.0.0.1:8765/**. Wait until the page shows **3 frozen models loaded**. Keep the terminal open while presenting.

### Run in VS Code

1. Open the repository folder in VS Code.
2. Choose **Terminal → New Terminal**.
3. Run the quick-start commands above.
4. Open the printed address in a browser.

On the Mac used to prepare this demo, the default system Python is too old. Use the installed interpreter instead:

```bash
/opt/miniconda3/bin/python3.14 demo.py
```

Run that command from `qlearning-demo`. On other computers, choose an installed Python 3.12+ interpreter, such as `python3.12` or `python3.14`. On Windows, `py -3.12 demo.py` works if Python 3.12 is installed.

On macOS, you can also double-click `start_demo.command` in Finder. It searches for a suitable Python interpreter.

### Stop or change the port

Press **Control+C** in the terminal running the server. Closing the browser alone does not stop it.

If you see `Address already in use`, another service is using the port. Stop the previous demo in its terminal, or use:

```bash
python3 demo.py --port 8766
```

Then open **http://127.0.0.1:8766/**.

## The three methods

| Method | Q-table state | Layout prior | Main idea |
|---|---|---|---|
| Raw-board Q | Public cells + remaining ship lengths | Uniform | Learn a separate row for each encoded board. |
| Belief-state Q | Consistent layout set + fired hits, using the planner's belief key | Uniform | Different observations with the same belief can share learned values. |
| Opponent Belief Q | Belief key, with a table trained for one frozen opponent prior | Learned from past games | Adapt training to the opponent's placement habits. |

All three use the same environment: a **4×4 board**, ships of lengths **3 and 2**, revealed sunk cells, reward **−1 per shot**, and discount **γ = 1**. Maximizing return therefore minimizes shots.

Opponent Q first learns a placement prior from completed historical games, freezes it, and then trains its Q-table using layouts drawn from that prior. The shooting policy receives only public feedback. Changing the demo layout does not change the saved prior or retrain the table.

The three columns compare these tabular methods. DQN is a separate method in the wider project.

## Demo controls

Use a wide browser window to display all three boards side by side.

| Control | Behavior |
|---|---|
| Layout | Choose one of the 264 legal layouts, indexed 0–263 in the source enumeration order. |
| Policy seed | Set the random seed used for policy tie-breaking. |
| New game | Start all three agents on the same hidden fleet. |
| Next shot / Space | Advance each unfinished agent by one shot. |
| Back | Return to the previous recorded step. |
| Auto play / Pause | Play or pause the replay. |
| Reveal fleet | Show small dots on ship cells for the audience only. |

Each agent acts on its own observation. Once they choose different shots, their public boards and Q values can differ. A finished agent stays on its completed board while the others continue.

### Reading the numbers

- **Q value:** shown before the next shot, rounded to two decimals.
- **Higher / less negative is better:** the learned estimate predicts a smaller remaining shot cost.
- **Bright outline:** the action selected by the original agent implementation.
- **`*`:** an initialization value for an action without a learned table entry.
- **`—`:** a certain miss excluded from the belief agent's action set.
- **○ / × / ◆:** miss / hit / sunk; feedback replaces the number on fired cells.

Policy decisions use full-precision values. Two numbers may look tied after rounding even when their actual values differ. Learned Q values are estimates and need not equal the measured remaining shots.

## Included models and results

Each model was trained locally for **1,000,000 episodes with seed 0**. Opponent Q additionally uses **1,000 history games** from an edge-preferring opponent, placement-count smoothing 3 and edge strength 1.0.

| Model | Uniform mean shots ↓ | Edge-opponent mean shots ↓ | Q-table states |
|---|---:|---:|---:|
| Raw-board Q | 10.5909 | 10.2403 | 2,220,971 |
| Belief-state Q | 8.9318 | 9.4927 | 320,269 |
| Opponent Belief Q | 9.5227 | 8.4674 | 295,600 |

The table enumerates all 264 layouts with policy seed 0, then weights outcomes by the uniform or true edge-opponent distribution. Random ties are represented by this one policy seed; the table is not generally an exact expectation over tie-breaking. Separate exact values are recorded in `verification.json` for uniform Belief Q and edge-opponent Q.

These are **single-training-seed demo results**, separate from the repository's historical multi-seed experiments. Training distributions and exploration schedules differ, and opponent history is additional data. The comparison does not isolate state representation as the sole cause of performance differences. Training and evaluation cover the same finite layout space; this is not held-out-layout generalization.

### Saved checkpoints

```text
models/checkin_seed0_1m/
├── raw/seed_0.json.gz
├── belief/seed_0.json.gz
├── opponent/seed_0.json.gz
├── manifest.json
├── verification.json
├── example_replay.json
└── README.md
```

The completed manifest enables automatic loading. To use another run:

```bash
python3 demo.py \
  --raw /path/to/raw/seed_0.json.gz \
  --belief /path/to/belief/seed_0.json.gz \
  --opponent /path/to/opponent/seed_0.json.gz
```

You can also expand **Load trained models** on the page and enter the three absolute paths.

The included Raw Q checkpoint uses the recorded main implementation: pessimistic defaults and lowest-cell greedy tie-breaking. **Historical raw checkpoint** / `--historical-raw` explicitly selects the opponent branch's older checkpoint reader, with saved defaults and random ties. Leave that option off for the included models.

## Verification

All **792 model-layout combinations** (3 models × 264 layouts) were checked. Demo trajectories match the original GitHub runner shot for shot; every game completes legally, table state counts remain unchanged, and checkpoint hashes remain unchanged.

Run the small replay tests from this directory:

```bash
python3 -m unittest -v test_demo.py
```

To repeat verification using the saved models:

```bash
python3 verify_models.py
```

This evaluates the saved policies and rewrites the verification report and example replay; it does not train models.

## Source and file layout

```text
qlearning-demo/
├── demo.py                 # Local server, model loading and replay adapter
├── index.html              # Three boards, numeric Q values and playback controls
├── start_demo.command      # macOS launcher
├── models/                 # Saved checkpoints, curves and training records
├── vendor/                 # Original GitHub algorithms and environment
├── SOURCES.json            # Source references and Git blob hashes
├── TRAINING_SOURCES.json   # Original training-script references
├── train_models.py         # Sequential training orchestration
├── verify_models.py        # Saved-model verification
└── test_demo.py            # Replay integration tests
```

The environment, Raw Q and Belief Q come from the recorded main snapshot. Opponent Q comes from commit `c652b611c40e88f519c58a9515f5c3cb39341a35` on `opponent-belief-q`. Source identities are pinned in the two source manifests; vendored source files match their recorded GitHub blob hashes.

The demo calls each original agent's `select_shot` exactly once per move, preserving belief synchronization and tie-breaking. All policies run with `training=False`. **New game** prepares a complete replay; playback does not rerun decisions.

The server listens on `127.0.0.1` and makes no outbound requests. Open the server URL to run the demo; opening `index.html` directly only previews the unloaded interface.

Training commands, durations and model SHA-256 hashes are in [the run manifest](models/checkin_seed0_1m/manifest.json). See [model documentation](models/README.md) for the training protocol. `train_models.py` intentionally refuses to overwrite the included completed run; presenting the demo never requires running it.
