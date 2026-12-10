# Trained 4×4 Q-tables kept in git

The game client plays these without any training (`battleship/models.py`). Both come
from Ziyang's Q-learning check-in demo (branch `qlearning-checkin-demo`, commit
`368ffdd`, folder `qlearning-demo/models/checkin_seed0_1m/`), copied unchanged.

| Folder | Agent | Training | Shots, random placements | Shots, edge-loving opponent | States |
|---|---|---|---:|---:|---:|
| `belief_q/` | `BeliefQAgent` | 1,000,000 episodes, seed 0 | 8.932 (exact) | 9.493 | 320,269 |
| `opponent_belief_q/` | `OpponentBeliefQAgent` | 1,000,000 episodes, seed 0, prior learned from 1,000 games of an edge-preferring opponent | 9.523 (exact) | 8.467 (exact) | 295,600 |

"Exact" means the expected shots over all 264 layouts, with ties averaged
(`exact_value` in the agents). The edge-opponent numbers are from the demo's
`verification.json`. Opponent belief Q is better against the player it was trained on and worse
against random placements, which is what the game's AI Lab and AI vs AI hide ships with.

SHA-256 of the saved tables, as listed in the demo's `verification.json`:

```
belief_q/seed_0.json.gz           17e6c1c776964450fa73e465289cbc881c6c6b2c69ac7cbca5037d3c1377db33
opponent_belief_q/seed_0.json.gz  8c4e292b8386300f04570101f78c9c86a515e5733e0e8214b7ef62a08cc83618
```

`curve.csv` in each folder is the training curve; `belief_q/summary.txt` is the
training summary. A belief Q-table you train yourself
(`uv run scripts/train_belief_q.py --seeds 0`, saved in `results/belief_q/`) takes
precedence over the one here. To train opponent belief Q again, see
`battleship/opponent_belief_q/README.md`.
