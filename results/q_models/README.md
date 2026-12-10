# Trained 4×4 Q-tables kept in git

The game client plays these without any training (`battleship/models.py`). The two
belief tables below come from Ziyang's Q-learning check-in demo (branch `qlearning-checkin-demo`, commit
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

## Raw-board Q-tables (`q_table/`)

The four Q-tables the game lists as Q-TABLE 1K, 10K, 100K and 1M: `QLearningAgent`
(`battleship/q_learning/Q_learning.py`) trained on the raw board for 1k, 10k, 100k and
1M episodes, seed 0, copied unchanged from `battleship/q_learning/artifacts/rerun_*/`
(the training run's own `config.json` records the settings and source hashes). The
game shows the last `validation_mean` of each `seed_0_curve.csv`: the mean shots over
all 264 layouts.

| Folder | Training | Shots, all 264 layouts | Size |
|---|---|---:|---:|
| `q_table/rerun_1k/` | 1,000 episodes | 13.14 | 100 kB |
| `q_table/rerun_10k/` | 10,000 episodes | 12.85 | 794 kB |
| `q_table/rerun_100k/` | 100,000 episodes | 11.94 | 5.7 MB |
| `q_table/rerun_1m/` | 1,000,000 episodes | 10.59 | 36 MB |

```
q_table/rerun_1k/seed_0.json.gz    6c955b30c9512cb6404d4159d6cebb624e11ee27f291ea9f9cb7717def238237
q_table/rerun_10k/seed_0.json.gz   118bf181074abc45804c439e49d1e779b2db9291c1a887eef43d5640258669ed
q_table/rerun_100k/seed_0.json.gz  87b4570745f856999147793f83b6101fa893ecfa15f0896cc9b549a32b7f3871
q_table/rerun_1m/seed_0.json.gz    4c23777652abe961d2fa9dc432b107aee69e1b4966e86cfaff4779093a703858
```

Tables you train yourself (`python -m battleship.q_learning train`, saved in
`battleship/q_learning/artifacts/`) take precedence over these.

## Notes

`curve.csv` in each belief folder is the training curve; `belief_q/summary.txt` is the
training summary. A belief Q-table you train yourself
(`uv run scripts/train_belief_q.py --seeds 0`, saved in `results/belief_q/`) takes
precedence over the one here. To train opponent belief Q again, see
`battleship/opponent_belief_q/README.md`.
