# Local check-in checkpoints

The `checkin_seed0_1m/` run trains three models using the GitHub implementations.
These are newly trained local models, not the repository's historical checkpoints.

| Directory | Policy | Training |
|---|---|---|
| `raw` | Current main raw-board Q | 1,000,000 episodes, seed 0, uniform over 264 layouts |
| `belief` | Belief-state Q | 1,000,000 episodes, seed 0, uniform over 264 layouts |
| `opponent` | Frozen opponent-prior belief Q | 1,000 history games from an edge-preferring opponent; then 1,000,000 Q episodes, seed 0 |

All models use reward −1 and γ=1. Raw Q uses ε 1→0.05 and a 1/visits
step size; both belief tables use ε 1→0, initial Q −20 and 1/visits.
Opponent history uses placement counts with smoothing 3, edge strength 1.0,
and the GitHub script's `history:0` RNG seed. Its learned prior is frozen and
stored in the opponent checkpoint. No hidden layout is passed to the policy.

The canonical files needed by the demo are:

```
checkin_seed0_1m/raw/seed_0.json.gz
checkin_seed0_1m/belief/seed_0.json.gz
checkin_seed0_1m/opponent/seed_0.json.gz
```

`manifest.json` records status, exact training commands, timing, checkpoint sizes
and SHA-256 hashes. Only `status: complete` means all three stages succeeded.
Per-method curves, configurations and logs remain beside the checkpoints.
`verification.json` and `example_replay.json` are written after completion and
verification; the example preserves actual unrounded Q values and selected moves.
`../SOURCES.json` and `../TRAINING_SOURCES.json` identify original GitHub sources.

These models are for a single-seed demonstration. Their training distributions
and exploration schedules differ. Uniform training and evaluation cover the
same finite layout distribution; these are not unseen-layout generalization
results. Do not present this run as the original three-seed research experiment
or an ablation isolating the effect of state representation.

To show the completed run, execute `../start_demo.command` or run `demo.py` with
Python 3.12+. The demo detects this completed run and loads the three canonical
checkpoints automatically. No retraining is needed for later presentations.

For a future GitHub upload, preserve this description, the checkpoints and their
metadata together. The raw script additionally saves `seed_0_final.json.gz`;
under protocol `all` it duplicates `seed_0.json.gz`, so the demo needs only the
canonical file. Nothing is uploaded automatically.
