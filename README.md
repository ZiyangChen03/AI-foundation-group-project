# AI-foundation-group-project
Battleship AI

## How to run

This project uses [uv](https://docs.astral.sh/uv/) so everyone shares the same environment (Python 3.12 + pinned dependencies in `uv.lock`).

1. Install uv (once):
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows: `winget install astral-sh.uv` (or `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`)
2. Clone the repo and run the game:
   ```bash
   uv run battleship
   ```
   uv will download Python 3.12, create `.venv/`, and install the locked dependencies
   automatically, PyTorch included (a download of about 120 MB, the first time only), so every player
   is ready, DQNs too. If you pulled an older version, run `uv sync` once after `git pull`.
   For the 10×10 board offered first: `uv run battleship --board classic`.
   The old command, `uv run battleship_4x4.py`, still works and takes the same options.

   The game opens on a title screen with four modes:

   - **You vs AI**: choose the waters (Harbor 4×4 or Open Sea 10×10), pick an
     opponent on the player-select screen, deploy your fleet, then trade shots
     until one fleet is sunk. Rematches alternate who fires first and keep a series score.
   - **AI vs AI**: pick player 1 and player 2 and watch them race (Space pauses,
     Tab changes the speed, H shows both fleets).
   - **Solo hunt**: sink a hidden fleet yourself; the side panel ranks your shot
     count against every AI's average on that board.
   - **AI Lab**: watch one AI play while you see what it believes (keys 1-4): its heat
     map; for DQNs and Q-tables, what training taught it (−Q, its own guess of the
     shots left); the exact Q*; and the information gain. On 4×4 each shot also gets
     a verdict: optimal, or how many expected shots it cost.

   The player grid lists every agent and every trained model found on disk, with
   its average shots and rank on that board, all taken from the project's results.
   Learned agents load their saved model while the VS screen plays; one that has not
   been trained, or cannot play on this board, is shown locked with the reason.
   The trained 4×4 Q-tables come with the repo in `results/q_models/`, so they play
   without any training: the raw-board Q-tables (1k to 1M training games),
   belief-state Q and opponent belief Q (trained against a player who hides ships
   near the edges).
   Esc pauses any game. F11, Alt+Enter or the window's maximize button switches to
   fullscreen, and the picture stays sharp at any window size. THEME (on the main menu
   and in the pause menu) switches between three looks, each with its own frame, fonts
   and sound: STANDARD (a ship's chart room), CYBER (a neon hacker terminal) and ARCADE
   (a pixel-art cabinet). Settings (sound, AI speed) and the look are saved in
   `.cache/`. The sound effects are synthesized when the game starts,
   so there are no audio files; the bundled fonts in `battleship/game/fonts/` are under
   the SIL Open Font License. `--hand` goes straight to Solo hunt, `--agent NAME`
   straight to the AI Lab, and `--mute` turns the sound off. The code is in
   `battleship/game/`.

### Evaluate agents and run tests

```bash
uv run scripts/evaluate_all.py                                   # 4×4, every possible layout
uv run scripts/evaluate_all.py --board classic --games 2000      # 10×10
uv run scripts/evaluate_all.py --board classic --tournament 200  # plus a round robin
uv run pytest
```

Baseline results on 10×10 (2000 games, same layouts for every agent):

| Agent | Mean shots | Std | Worst |
|---|---|---|---|
| random | 95.3 | 5.0 | 100 |
| hunt-target | 59.9 | 15.0 | 100 |
| hunt-target + parity | 50.8 | 8.9 | 75 |
| probability density | 44.7 | 9.1 | 73 |

Baseline results on 4×4 (2000 games, same layouts for every agent):

| Agent | Mean shots | Std | Worst |
|---|---|---|---|
| random | 14.1 | 1.9 | 16 |
| hunt-target | 10.3 | 2.6 | 16 |
| hunt-target + parity | 9.7 | 2.0 | 15 |
| probability density | 8.9 | 1.6 | 13 |

### Belief-based POMDP agent

`BeliefAgent` keeps the set of layouts consistent with every shot (the POMDP belief)
and fires at the most likely cell; on 4×4 it can also solve the belief-state MDP
exactly (`planner="optimal"`). 4×4, sunk cells revealed, ships placed uniformly at
random (as the runner does), exact expected shots:

| Agent | Shots |
|---|---|
| belief, optimal planner | 8.746 |
| belief, rollout planner | 8.765 |
| belief, greedy (default) | 8.913 |
| probability density | 8.909 |

Without revealed sunk cells, probability density drops to 10.13 while the belief agent
stays at 8.91. Design, verification and 10×10 results:
[docs/design_belief_pomdp.md](docs/design_belief_pomdp.md).

Open the AI Lab on an agent, with its belief shown on the board:

```bash
uv run battleship --agent belief                  # or optimal, rollout, density, hunt, random
uv run battleship --agent optimal --show q        # Q* (expected shots left) on each square,
                                                  # one shot per Space (--auto: play on)
uv run battleship --agent infogain --show i       # information gain (bits) on each square
uv run battleship --board classic --agent belief  # the same on 10×10
uv run scripts/show_q_values.py --play 12         # the same numbers in the terminal, move by move
uv run scripts/verify_belief.py                   # checks for the POMDP agent (~5 min)
```

Keys in the AI Lab: `Space` one shot, `A` auto play / stop, `1`–`4` the view (heat
map, learned values, exact Q* = expected shots left, information gain in bits),
`H` show the hidden ships, `N` new board, `Esc` pause.

For a DQN (pick one in the AI Lab of `uv run battleship`, including the
2×2 window models), `2` shows the network's own live estimate on every square:
−Q(s, a), the shots it expects to still need if it fires there. `S` opens the inside
of the network on the current board: the input planes, the feature maps of every
hidden layer, and the A and V heads, with Q = V + A − mean A for the next shot.
Hover or click a map to read its numbers; `Space` keeps firing and every layer
updates; `S` goes back to the board. `scripts/show_dqn_q.py` prints several DQNs'
Q grids side by side in the terminal.

The optimal and rollout agents solve the 4×4 belief-state MDP on their first move
(about 10 s). The game client saves that solved table in `.cache/planner/` (ignored
by git) and reads it back on the next launch in under a second.

`evaluate_all.py` includes `BeliefAgent` on 4×4 (fast). On 10×10 it takes ~60 ms per
shot, so it is left out unless you pass `--belief`.

### Opponent belief: learning placement habits

`OpponentBeliefAgent` is the POMDP agent with a **learned prior**. After each game it
counts where the opponent put its ships, and it weights the layouts it keeps by those
counts. Against opponents with habits on 4×4 (exact expected shots, after 1000 games):

| Opponent | belief (uniform prior) | opponent belief | optimum against the habit |
|---|---|---|---|
| random (control) | 8.905 | 8.922 | 8.746 |
| hugs the edges | 9.532 | 8.281 | 8.209 |
| ships along rows | 8.874 | 8.416 | 8.312 |
| reuses 3 boards (`model="layouts"`) | 7.889 | 5.667 | 5.667 |

```bash
uv run scripts/verify_opponent_belief.py     # checks + benchmark (~1-2 min)
```

**Not effective on 10×10 as implemented.** The agent runs there with weighted
particles, but after 1000 boards the learned prior is still within noise of the
uniform one. There are two reasons:
- Mild habits are worth only 1–2 of ~45 shots, even to an agent told the true habit.
- Counting 600 placements separately learns too slowly.

Design, the two habit models, verification and full learning curves:
[docs/design_opponent_belief.md](docs/design_opponent_belief.md).

### DQN: deep Q-learning

`battleship.dqn.DQNAgent` is Q-learning with a convolutional network, trained on 256
vectorized games at once (Double DQN, dueling head, replay buffer, target network).
It is a separate package, so the other agents do not load PyTorch. Results on the
2,000 test boards (seeds 0–1999, paired against probability density):

| Agent | 10×10 shots | Std | Worst | Paired vs density | ms / shot | Training |
|---|---|---|---|---|---|---|
| probability density | 44.65 | 9.10 | 73 | – | 0.27 | – |
| DQN-B (board + density input) | 45.85 | 7.32 | 64 | +1.20 ± 0.46 | 2.6 | 14 min |
| DQN-D (board + density + parity input) | 45.93 | 7.62 | 65 | +1.28 ± 0.47 | 2.7 | 137 min (CPU) |
| DQN-C (residual on density) | 46.05 | 7.33 | 62 | +1.41 ± 0.46 | 2.7 | 14 min |
| DQN-A (board only) | 53.00 | 10.17 | 97 | +8.35 ± 0.54 | 1.4 | 12 min |

On 4×4, over three training seeds each (exact, `final.pt`), the board-only DQN
(A) averages 8.871 shots (8.833–8.924) and the density + parity DQN (D) 8.817
(8.788–8.848); D also learns faster (9.25 against 9.78 after 10k games). Exact
random-tie probability density is 8.909; the Bellman optimum is 8.746. On 10×10, D is level
with B (+0.08 ± 0.33 shots, paired). These historical runs use different training budgets from the
matched comparison below. See [docs/design_dqn.md](docs/design_dqn.md).

```bash
uv sync --extra dqn
uv run --extra dqn scripts/train_dqn.py --board classic --variant density --games 100000 --eps-fraction 0.1
uv run --extra dqn scripts/benchmark_dqn.py classic results/dqn/classic_density_s0/best.pt
uv run --extra dqn pytest tests/test_dqn.py
```

Design and results: [docs/design_dqn.md](docs/design_dqn.md). Beginner tutorial:
[tutorial/dqn_tutorial.html](tutorial/dqn_tutorial.html). Two-page report:
[report/dqn_report.pdf](report/dqn_report.pdf).

The existing PDF predates the corrections in #20 and has not been rebuilt here.
Use the design document for the corrected 4×4 numbers. PyTorch installs with the
project (the `--extra dqn` in the commands here is no longer needed, but still works).

#### Smaller windows on 4×4

On 4×4 the longest ship has 3 squares, so each square needs only a 5×5 view, not
the 9×9 the 10×10 network sees. Following a suggestion by our TA, we compared four
networks, five seeds each, by exact mean shots over all 264 layouts:

| Network | Weights | Shots (mean ± sd) |
|---|---|---|
| A: four 3×3 layers (current) | 34,626 | 8.914 ± 0.055 |
| B: two 3×3 layers | 16,130 | 8.886 ± 0.043 |
| C: four 2×2 layers, alternating direction | 17,826 | 8.880 ± 0.078 |
| D: 2×2 blocks, no overlap | 7,842 | 12.607 ± 0.162 |

Overlapping 2×2 windows play as well as the current network with half the weights;
B shows the gain comes from the smaller view, not the window's shape; and D shows
the windows must overlap so that each square keeps its own score.

```bash
uv run --extra dqn scripts/train_windows_4x4.py            # all 20 runs, ~30 min on a laptop
uv run --extra dqn scripts/train_dqn.py --board mini --layers 4 --kernel 2   # one run of C
```

Proposal: [report/dqn_proposal.pdf](report/dqn_proposal.pdf). Results:
[report/dqn_report_2.pdf](report/dqn_report_2.pdf) and
[results/windows_4x4/summary.md](results/windows_4x4/summary.md).

### Complete 4×4 comparison

Completed experiment and analysis: [docs/comparison_results_README.md](docs/comparison_results_README.md).
The run covers 126,720 solo evaluation games and 80,400 tournament matches.
Final data: [results/compare_4x4_recovered/results.md](results/compare_4x4_recovered/results.md).

The integrated comparison includes raw-board Q-learning, belief-state Q-learning,
all three DQN variants, four heuristic baselines and five POMDP planners. It
supports uniform placement, opponent placement habits and head-to-head matches.
**The manual experiment is complete.** Both training and recovered-comparison manifests
report `complete`; all 15 model hashes and the game/match coverage were validated.
The commands below reproduce a fresh experiment and require new/empty output directories.

From the root of this checkout:

```powershell
uv sync --extra dqn
uv run --extra dqn scripts/train_comparison_4x4.py --shots 1000000 --every 100000 --seeds 0 1 2 --output results/comparison_training
uv run --extra dqn scripts/compare_4x4.py --trained results/comparison_training --require-complete --samples 20 --games 400 --output results/compare_4x4_complete
```

Observed final means across three training seeds: raw-board Q-learning **12.0379**,
belief-state Q-learning **9.6768**, DQN board **8.9369**, DQN density **8.8763**,
and DQN residual **8.8460** shots. Probability density scores **8.9000**.
The exact Bellman optimum is **8.746212**; its sampled policy score is **8.713636**,
which reflects finite random-choice sampling and does not beat the exact optimum.
See the completed analysis for learning curves, timings, habit results and limitations.

This run reused validated solo results after fixing the oracle's zero-probability
layout handling. Its completed report is in `results/compare_4x4_recovered/`;
`results/compare_4x4_complete/` preserves the original interrupted run.

Each learning method receives the same number of **training shots**, including
shots in unfinished games. This is not an episode budget. Models are trained
sequentially and final checkpoints are evaluated with learning disabled. All 264
layouts are covered; random choices are sampled and are not described as exact
expectations. `--require-complete` verifies all five learners, at least three
matched training seeds, equal budgets and all evaluation stages.

The generated `results/compare_4x4_complete/results.md` includes means, game and
training-seed spread, observed worst cases, training/decision times, placement
habits, learning curves and tournament results. CSV data, source/model hashes and
example game sequences are exported alongside it. The full default tournament
contains 80,400 games across model-seed pairings.

To compare saved checkpoints without retraining, or run a small functional check,
see [docs/comparison_4x4.md](docs/comparison_4x4.md). That guide also explains
resuming training, algorithm assumptions and which integrated files to upload.
Local training models are ignored by Git; generated comparison reports can be
committed after you run the experiment.

```powershell
uv run --extra dqn pytest -q
```

### Belief-state Q-learning (4×4)

`BeliefQAgent` is tabular Q-learning whose state is the exact POMDP belief (the
set of layouts consistent with every shot) rather than the raw board. Evaluated
exactly over all 264 layouts, three seeds average **8.972 shots** after
1,000,000 episodes: better than hunt-target + parity (9.697), close to but still
slightly worse than the non-learning POMDP greedy agent (8.913), and 0.23 above the
optimum (8.746). It has not settled at 1,000,000 episodes. Many boards share one
belief (366,307 reachable belief states on 4×4, against about 2.2 million boards in a
raw-board table after 1,000,000 episodes), so each state gets far more updates.

```bash
uv run scripts/train_belief_q.py --jobs 3
```

Design and results: [docs/design_belief_q_learning.md](docs/design_belief_q_learning.md).

### Adding a dependency

```bash
uv add <package>
```

Then commit the updated `pyproject.toml` and `uv.lock`. Never commit `.venv/`.

## Code layout

The `battleship/` package holds the environment, the agents, evaluation, and the
tournament. See [docs/API_DESIGN.md](docs/API_DESIGN.md) for the APIs and how to
add a new agent. The baselines and how they were verified are described in
[docs/design_hunt_and_target.md](docs/design_hunt_and_target.md) and
[docs/design_probability_density.md](docs/design_probability_density.md).
