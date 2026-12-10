# Three Q-learning methods — local check-in demo

This standalone demo uses source files downloaded from GitHub.
`vendor/` contains unmodified source snapshots. Exact source references are in
`SOURCES.json`: current `main` for the environment, Raw Q and Belief Q; commit
`c652b611c40e88f519c58a9515f5c3cb39341a35` from `opponent-belief-q` for Opponent Q.
Running the demo does not train models or modify GitHub.

The local training run requested afterwards is now complete. Three real
checkpoints are saved under `models/checkin_seed0_1m/` (one seed, one million
episodes each). `demo.py` auto-loads this completed run on startup. The separate
`train_models.py` script produced the models; the demo itself never trains.
See `models/README.md` and `models/checkin_seed0_1m/verification.json` for details.

## Start

Requires Python 3.12+ and a browser. No packages need installing.

```sh
cd qlearning-demo
python3 demo.py
```

Open http://127.0.0.1:8765 and expand **Load trained models**. Paste absolute
paths to three `.json.gz` checkpoints if using a different run: Raw-board Q,
Belief-state Q, Opponent Belief Q. All three must load before a game starts.
The original GitHub source snapshot did not contain them; this local package
includes newly trained checkpoints. No fake trained values are substituted.
Run the commands from your repository checkout. `python3` must be Python 3.12+;
if necessary use `python3.12`, `python3.13`, or `python3.14` instead. On the original
Mac, `/opt/miniconda3/bin/python3.14 demo.py` selects its installed Python 3.14.
On macOS, `start_demo.command` also searches for a suitable installed interpreter.
Leave the terminal open while presenting; Ctrl+C stops the server. If port 8765
is already in use, run `python3 demo.py --port 8766` and open that port instead.

Alternatively:

```sh
python3 demo.py --raw /path/to/raw/seed_0.json.gz --belief /path/to/belief/seed_0.json.gz --opponent /path/to/opponent/seed_0.json.gz
```

Current main Raw Q uses its own `QLearningAgent.load`, default values and
deterministic tie rule. For older raw checkpoints evaluated by the opponent
branch, explicitly select **Historical raw checkpoint** or `--historical-raw`.
That uses the branch's unmodified `RawQCheckpointAgent` with random tie-breaking
and saved `initial`. Do not mix these two policies when presenting results.

## Present

- Select a layout index (0–263, GitHub `all_layouts` order) and a policy seed.
- **New game** puts exactly the same fleet in all three environments.
- Q values are shown **before** the highlighted next shot. Two decimal places
  are presentation rounding; policy selection uses the original full precision.
- **Next shot** / Space advances each unfinished agent once. **Back** revisits
  a recorded step. **Auto play** advances about once per second.
- `*` marks an action whose Q value is the initialization value, not a learned
  entry. `—` marks a certain miss excluded by the belief agents. Fired cells
  show their feedback instead of a Q value.
- **Reveal fleet** adds small dots to fleet cells for the audience. The policy
  receives only the public observation from `BattleshipEnv`.
- The opponent model's learned prior comes from its saved checkpoint and stays
  fixed. Changing the demo layout does not train a new opponent model.

All three models are frozen (`training=False`). Selection calls the actual
GitHub `select_shot`; the demo does not compute an alternative action from the
rounded display. It calls each selector once per move so belief updates and
random tie-breaking follow the original implementation. A full single-game
replay is prepared at New game; playback itself does not retrain or reselect.

This is a single-layout explanation of decisions, not a performance benchmark.
Separate training budgets, historical protocols and extra opponent-history
data collection still matter when interpreting aggregate result tables.

The server listens only on 127.0.0.1 and reads the included or explicitly supplied local model
paths. It makes no outbound requests. Ctrl+C stops it. Opening `index.html`
directly previews the unloaded interface; real checkpoints require the server.
