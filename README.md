# Battleship AI: Planning versus Learning under Hidden Information

CS 5100 Foundations of AI, final project.
Le Cheng, Trung Pham, Ziyang Chen, Harshavardhan Maddi.

Battleship is a small, exact version of a common problem: searching for something
hidden when every probe is costly. The fleet is hidden, each shot returns only
**miss**, **hit** or **sunk**, and the goal is to sink the fleet in as few shots as
possible. Formally, it is a POMDP.

**Our question:** on the same games, how close do agents that *plan* over the
hidden layout and agents that *learn* from play come to the exact optimum, and what
does each need to get there?

On a 4×4 board (ships of 3 and 2, 264 possible layouts) we compute perfect play
exactly: **8.746 shots**. That gives every agent an absolute reference. The classic
10×10 board (ships of 5, 4, 3, 3, 2) tests which ideas scale.

## Contents

- [Quick start](#quick-start)
- [The game](#the-game)
- [Key results](#key-results)
- [The agents](#the-agents)
  - [Heuristic baselines](#heuristic-baselines)
  - [POMDP planners](#pomdp-planners)
  - [Opponent belief: learning placement habits](#opponent-belief-learning-placement-habits)
  - [Tabular Q-learning: raw board and belief state](#tabular-q-learning-raw-board-and-belief-state)
  - [DQN: deep Q-learning](#dqn-deep-q-learning)
- [The complete 4×4 comparison](#the-complete-44-comparison)
- [Evaluate agents and run tests](#evaluate-agents-and-run-tests)
- [Code layout and documentation](#code-layout-and-documentation)
- [Team](#team)
- [References](#references)

## Quick start

This project uses [uv](https://docs.astral.sh/uv/), so everyone shares the same
environment: Python 3.12 and the pinned dependencies in `uv.lock`.

1. Install uv (once):
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows: `winget install astral-sh.uv` (or `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`)
2. Clone the repository and start the game:

   ```bash
   git clone https://github.com/ZiyangChen03/AI-foundation-group-project.git
   cd AI-foundation-group-project
   uv run battleship
   ```

The first run downloads Python 3.12, creates `.venv/` and installs everything,
PyTorch included (about 120 MB, first time only), so every player is ready,
including the DQNs. If you cloned an older version, run `uv sync` once after
`git pull`.

To open on the 10×10 board: `uv run battleship --board classic`.
The old command, `uv run battleship_4x4.py`, still works and takes the same options.

## The game

The game opens on a title screen with four modes:

| Mode | What it does |
|---|---|
| **You vs AI** | Choose the waters (Harbor 4×4 or Open Sea 10×10), pick an opponent, deploy your fleet, then trade shots until one fleet is sunk. Rematches alternate who fires first and keep a series score. |
| **AI vs AI** | Pick player 1 and player 2 and watch them race. `Space` pauses, `Tab` changes the speed, `H` shows both fleets. |
| **Solo hunt** | Sink a hidden fleet yourself; the side panel ranks your shot count against every AI's average on that board. |
| **AI Lab** | Watch one AI play while you see what it believes (keys `1`–`4`). On 4×4, each shot also gets a verdict: optimal, or how many expected shots it cost. |

The player grid lists all 18 players (4 heuristics, 4 planners, 6 Q-tables and
4 neural networks), each with its average shots and rank on that board, taken from
the project's results. A player that cannot play on the chosen board is shown
locked, with the reason.

Trained 4×4 Q-tables come with the repository in `results/q_models/`, so they play
without any training: the raw-board Q-tables (1k to 1M training games),
belief-state Q, and opponent belief Q (trained against a player who hides ships near
the edges). Tables you train yourself take precedence.

**AI Lab keys:** `Space` one shot, `A` auto play / stop, `1`–`4` the view (heat map,
learned values, exact Q* = expected shots left, information gain in bits), `H` show
the hidden ships, `N` new board, `Esc` pause.

For a DQN, `2` shows the network's own estimate on every square: −Q(s, a), the
shots it expects to still need if it fires there. `S` opens the inside of the
network on the current board: the input planes, the feature maps of every hidden
layer, and the A and V heads, with Q = V + A − mean A for the next shot. Hover or
click a map to read its numbers; `S` goes back to the board.

**Other options:** `Esc` pauses any game. `F11`, `Alt+Enter` or the window's
maximize button switches to fullscreen. THEME (on the main menu and in the pause
menu) switches between three looks, each with its own frame, fonts and sound
effects: STANDARD (a ship's chart room), CYBER (a neon hacker terminal) and ARCADE
(a pixel-art cabinet). Settings and the look are saved in `.cache/`. Sound effects
are synthesized when the game starts, so there are no audio files; the bundled
fonts in `battleship/game/fonts/` are under the SIL Open Font License.

```bash
uv run battleship --hand                          # straight to Solo hunt
uv run battleship --mute                          # no sound effects
uv run battleship --agent belief                  # AI Lab; or optimal, rollout, infogain, density, hunt, random
uv run battleship --agent optimal --show q        # Q* (expected shots left) on each square
uv run battleship --agent infogain --show i       # information gain (bits) on each square
uv run battleship --board classic --agent belief  # the same on 10×10
```

The optimal and rollout agents solve the 4×4 belief-state MDP on their first move
(about 10 s). The game saves the solved table in `.cache/planner/` (ignored by git)
and reads it back on the next launch in under a second. The game code is in
`battleship/game/`.

## Key results

From the complete 4×4 comparison (every agent on all 264 layouts; every learner
given the same 1,000,000 training shots over three seeds) and the 10×10 benchmark
(the same 2,000 held-out boards for every agent):

| Agent | Family | 4×4 shots | 10×10 shots |
|---|---|---:|---:|
| POMDP optimal | Planner | **8.746** (exact) | – |
| POMDP rollout | Planner | 8.75 (8.765 exact) | ≈ greedy |
| DQN, residual on density | Deep RL | 8.85 | 46.05 |
| POMDP greedy + information tie-break | Planner | 8.87 | – |
| DQN, + density input | Deep RL | 8.88 | 45.85 |
| POMDP greedy | Planner | 8.88 | **44.50** (particles) |
| Probability density | Heuristic | 8.90 | 44.65 |
| POMDP information gain | Planner | 8.93 | – |
| DQN, board only | Deep RL | 8.94 | 53.00 |
| Hunt-target + parity | Heuristic | 9.65 | 50.76 |
| Belief-state Q-learning | Tabular RL | 9.68 | – |
| Hunt-target | Heuristic | 10.26 | 59.90 |
| Raw-board Q-learning | Tabular RL | 12.04 | – |
| Random | Heuristic | 14.17 | 95.27 |

A dash means the method cannot run at that size: it needs every layout listed, or a
table too large to fill. On 4×4, differences of a few hundredths are within
sampling noise.

What we found:

- **Planning with an exact belief is near-optimal.** Rollout is within 0.02 shots
  of the optimum, and the optimal planner wins the most head-to-head games (61.6%
  macro win rate over 80,400 matches).
- **What a learner sees decides how well it learns.** With equal budgets, raw-board
  Q-learning stays near random (12.04): it met about 2.2 million distinct boards.
  Keying the table on the belief state (366,307 reachable states) brings it to 9.68,
  and the DQN, which shares convolution filters across squares, reaches 8.85–8.94.
- **Probability density is surprisingly strong.** It is under 2% above the optimum
  on 4×4, and on 10×10 no agent beats it significantly (POMDP greedy −0.15 ± 0.51
  shots, paired).
- **Knowing the opponent beats better search.** Against an opponent who hugs the
  edges, the opponent-belief agent drops from 9.53 to 8.28 shots on 4×4, near the
  8.21 possible when told the habit.

## The agents

Every agent uses one shared interface, plays the same games through the same runner
and sees only public information: what a human player would see. Rules throughout:
random ship placement, and sunk ships are revealed unless stated otherwise.

### Heuristic baselines

| Agent | How it picks a shot |
|---|---|
| Random | Any untried square. The worst-case reference. |
| Hunt-target | Hunt at random; after a hit, fire at its neighbours and follow a line of hits. |
| Hunt-target + parity | Hunt only on a grid spaced by the shortest ship still afloat, since every ship covers one of those squares. |
| Probability density | Tries every remaining ship in every legal position and fires where the most positions overlap (Berry, 2011). |

Baseline results (2,000 games, the same layouts for every agent):

| Agent | 4×4 mean | 4×4 worst | 10×10 mean | 10×10 std | 10×10 worst |
|---|---:|---:|---:|---:|---:|
| Random | 14.1 | 16 | 95.3 | 5.0 | 100 |
| Hunt-target | 10.3 | 16 | 59.9 | 15.0 | 100 |
| Hunt-target + parity | 9.7 | 15 | 50.8 | 8.9 | 75 |
| Probability density | 8.9 | 13 | 44.7 | 9.1 | 73 |

Design and verification: [docs/design_hunt_and_target.md](docs/design_hunt_and_target.md)
and [docs/design_probability_density.md](docs/design_probability_density.md).

### POMDP planners

`BeliefAgent` keeps the **belief**: the set of layouts consistent with every shot so
far. After each shot, the Bayes update keeps only the layouts that would have given
the same answer. The belief is exact on 4×4 and is kept as 1,000 weighted particles
on 10×10, where there are about 3 × 10¹⁰ layouts. Five planners choose the shot:

| Planner | Fires at | 4×4, exact |
|---|---|---:|
| `"optimal"` | The shot minimizing expected shots to finish, by solving the belief-state MDP exactly (Bellman equation, memoized). 4×4 only. | **8.746** |
| `"rollout"` | One step of lookahead: 1 + expected shots the greedy policy needs afterwards. Exact on 4×4, Monte Carlo on 10×10. | 8.765 |
| `"greedy-info"` | Greedy, with ties between equally likely squares broken by information gain. 4×4 only. | 8.899 |
| `"greedy"` (default) | The square most likely to hold a ship. | 8.913 |
| `"infogain"` | The square whose answer is expected to shrink the belief most, in bits. 4×4 only. | 8.958 |

For comparison, exact probability density on 4×4 is 8.909.

- Greedy is 1.9% above the optimum; 95% of that loss happens while a ship is hit but
  not sunk, and rollout recovers about 90% of it.
- Without revealed sunk cells, probability density drops to 10.13 on 4×4 while the
  belief agent stays at 8.91. On 10×10 the belief agent is then 17% better
  (44.67 against 53.87).
- Exact planning stops at small boards: two ships on 5×5 already need 8.2 million
  belief states.

```bash
uv run scripts/show_q_values.py --play 12   # Q* in the terminal, move by move
uv run scripts/verify_belief.py             # checks for the POMDP agent (~5 min)
```

`evaluate_all.py` includes `BeliefAgent` on 4×4. On 10×10 it takes about 60 ms per
shot, so it is left out unless you pass `--belief`.
Design, verification and 10×10 results: [docs/design_belief_pomdp.md](docs/design_belief_pomdp.md).

### Opponent belief: learning placement habits

`OpponentBeliefAgent` is the POMDP agent with a **learned prior**. After each game it
counts where the opponent put its ships, and it weights the layouts it keeps by
those counts. Against opponents with habits on 4×4 (exact expected shots, after
1,000 games):

| Opponent | Belief (uniform prior) | Opponent belief | Optimum against the habit |
|---|---:|---:|---:|
| Random (control) | 8.905 | 8.922 | 8.746 |
| Hugs the edges | 9.532 | 8.281 | 8.209 |
| Ships along rows | 8.874 | 8.416 | 8.312 |
| Reuses 3 boards (`model="layouts"`) | 7.889 | 5.667 | 5.667 |

**Not effective on 10×10 as implemented.** The agent runs there with weighted
particles, but after 1,000 boards the learned prior is still within noise of the
uniform one: mild habits are worth only 1–2 of about 45 shots, and counting 600
placements separately learns too slowly.

`OpponentBeliefQAgent` (in `battleship/opponent_belief_q/`) applies the same idea to
belief-state Q-learning: trained against the edge-hugger, it scores 8.467 against
that opponent.

```bash
uv run scripts/verify_opponent_belief.py   # checks + benchmark (~1–2 min)
```

Design, the two habit models and learning curves:
[docs/design_opponent_belief.md](docs/design_opponent_belief.md).

### Tabular Q-learning: raw board and belief state

Both agents learn a Q-table from a reward of −1 per shot (no discount, so −Q is the
expected number of shots left), with a pessimistic start value of −20 and a step size
of 1/visits. They differ in the state:

| Agent | State | States | Shots, 4×4 |
|---|---|---:|---:|
| `QLearningAgent` | The visible board (each square unknown, miss, hit or sunk) and the ships left | ≈ 2.2 million | 10.77 after 1M episodes |
| `BeliefQAgent` | The exact POMDP belief: boards that say the same thing about the hidden ships share one entry | 366,307 | 8.972 after 1M episodes |

Both are evaluated exactly over all 264 layouts, mean of three seeds. These runs
count **episodes** (whole games); the complete comparison below gives every learner
the same number of **training shots** instead, which is why its numbers (12.04 and
9.68) are higher. Neither table has settled at 1,000,000 episodes.

```bash
uv run python -m battleship.q_learning train --episodes 20000 --seeds 0 1 2   # raw board
uv run scripts/train_belief_q.py --jobs 3                                     # belief state
```

Details: [battleship/q_learning/README.md](battleship/q_learning/README.md) and
[docs/design_belief_q_learning.md](docs/design_belief_q_learning.md).

### DQN: deep Q-learning

`battleship.dqn.DQNAgent` is Q-learning with a fully convolutional network, trained
on 256 vectorized games at once, with Double DQN targets, a dueling head, a replay
buffer and a target network. It outputs Q(s, a) for every square. Results on the
2,000 10×10 test boards (seeds 0–1999, paired against probability density):

| Agent | 10×10 shots | Std | Worst | Paired vs density | ms / shot | Training |
|---|---:|---:|---:|---:|---:|---:|
| Probability density | 44.65 | 9.10 | 73 | – | 0.27 | – |
| DQN-B (board + density input) | 45.85 | 7.32 | 64 | +1.20 ± 0.46 | 2.6 | 14 min |
| DQN-D (board + density + parity input) | 45.93 | 7.62 | 65 | +1.28 ± 0.47 | 2.7 | 137 min (CPU) |
| DQN-C (residual on density) | 46.05 | 7.33 | 62 | +1.41 ± 0.46 | 2.7 | 14 min |
| DQN-A (board only) | 53.00 | 10.17 | 97 | +8.35 ± 0.54 | 1.4 | 12 min |

On 4×4, over three training seeds each (exact, `final.pt`), the board-only DQN (A)
averages 8.871 shots (8.833–8.924) and the density + parity DQN (D) 8.817
(8.788–8.848); D also learns faster (9.25 against 9.78 after 10k games). These
historical runs use different training budgets from the complete comparison below.

```bash
uv run scripts/train_dqn.py --board classic --variant density --games 100000 --eps-fraction 0.1
uv run scripts/benchmark_dqn.py classic results/dqn/classic_density_s0/best.pt
uv run pytest tests/test_dqn.py
```

PyTorch installs with the project, so `--extra dqn` is no longer needed (it still
works). `scripts/show_dqn_q.py` prints several DQNs' Q grids side by side in the
terminal. Design and results: [docs/design_dqn.md](docs/design_dqn.md). Beginner
tutorial: [tutorial/dqn_tutorial.html](tutorial/dqn_tutorial.html). Two-page report:
[report/dqn_report.pdf](report/dqn_report.pdf); it predates the corrections in #20,
so use the design document for the corrected 4×4 numbers.

#### Smaller windows on 4×4

On 4×4 the longest ship has 3 squares, so each square needs only a 5×5 view, not the
9×9 view the 10×10 network has. Following a suggestion by our TA, we compared four
networks, five seeds each, by exact mean shots over all 264 layouts:

| Network | Weights | Shots (mean ± sd) |
|---|---:|---:|
| A: four 3×3 layers (current) | 34,626 | 8.914 ± 0.055 |
| B: two 3×3 layers | 16,130 | 8.886 ± 0.043 |
| C: four 2×2 layers, alternating direction | 17,826 | 8.880 ± 0.078 |
| D: 2×2 blocks, no overlap | 7,842 | 12.607 ± 0.162 |

Overlapping 2×2 windows play as well as the current network with half the weights.
B shows the gain comes from the smaller view, not the window's shape, and D shows the
windows must overlap so that each square keeps its own score.

```bash
uv run scripts/train_windows_4x4.py                                 # all 20 runs, ~30 min on a laptop
uv run scripts/train_dqn.py --board mini --layers 4 --kernel 2      # one run of C
```

Proposal: [report/dqn_proposal.pdf](report/dqn_proposal.pdf). Results:
[report/dqn_report_2.pdf](report/dqn_report_2.pdf) and
[results/windows_4x4/summary.md](results/windows_4x4/summary.md).

## The complete 4×4 comparison

This is the experiment behind the [key results](#key-results): raw-board
Q-learning, belief-state Q-learning, three DQN variants, four heuristic baselines
and five POMDP planners, under uniform placement, opponent placement habits and
head-to-head matches. It covers 126,720 solo evaluation games and 80,400 tournament
matches, and it is complete: both manifests report `complete`, and all 15 model
hashes and the game and match coverage were validated.

How it is kept fair:

- Every learner receives the same number of **training shots** (1,000,000, including
  shots in unfinished games), over three seeds. This is not an episode budget.
- Final checkpoints are evaluated with learning turned off, on all 264 layouts,
  20 sampled runs each. Random choices are sampled, not described as exact
  expectations: the optimal policy's sampled score (8.714) is below its exact value
  (8.746) only by sampling noise.
- `--require-complete` checks all five learners, at least three matched training
  seeds, equal budgets and every evaluation stage.

Observed final means across three training seeds: raw-board Q-learning **12.0379**,
belief-state Q-learning **9.6768**, DQN board **8.9369**, DQN density **8.8763** and
DQN residual **8.8460** shots. Probability density scores **8.9000**; the exact
Bellman optimum is **8.746212**.

- Analysis: [docs/comparison_results_README.md](docs/comparison_results_README.md)
- Final data: [results/compare_4x4_recovered/results.md](results/compare_4x4_recovered/results.md)
  (means, spreads, worst cases, timings, habits, learning curves and the tournament,
  with CSV data, source and model hashes, and example games)
- How to compare saved checkpoints without retraining, resume training, or run a
  small functional check: [docs/comparison_4x4.md](docs/comparison_4x4.md)

The recovered run reused validated solo results after a fix to the oracle's handling
of zero-probability layouts; `results/compare_4x4_complete/` keeps the original
interrupted run. To reproduce a fresh experiment (into new, empty output folders):

```bash
uv run scripts/train_comparison_4x4.py --shots 1000000 --every 100000 --seeds 0 1 2 --output results/comparison_training
uv run scripts/compare_4x4.py --trained results/comparison_training --require-complete --samples 20 --games 400 --output results/compare_4x4_complete
```

Locally trained models are ignored by Git; generated comparison reports can be
committed after you run the experiment.

## Evaluate agents and run tests

```bash
uv run scripts/evaluate_all.py                                   # 4×4, every possible layout
uv run scripts/evaluate_all.py --board classic --games 2000      # 10×10
uv run scripts/evaluate_all.py --board classic --tournament 200  # plus a round robin
uv run pytest                                                    # all tests
```

To add a dependency, run `uv add <package>`, then commit the updated
`pyproject.toml` and `uv.lock`. Never commit `.venv/`.

## Code layout and documentation

| Path | Contents |
|---|---|
| `battleship/` | The environment, runner, tournament and evaluation |
| `battleship/agents/` | Heuristics, `BeliefAgent` (POMDP planners), `OpponentBeliefAgent`, `BeliefQAgent` |
| `battleship/q_learning/` | Raw-board tabular Q-learning |
| `battleship/opponent_belief_q/` | Opponent-belief Q-learning |
| `battleship/dqn/` | The DQN: network, vectorized training, agent |
| `battleship/game/` | The game client and AI Lab |
| `scripts/` | Training, evaluation, comparison and verification scripts |
| `results/` | Committed results and the trained models the game ships with |
| `docs/` | Design documents, one per agent family |
| `report/`, `tutorial/` | DQN proposal, reports and a beginner tutorial |

To add a new agent, see [docs/API_DESIGN.md](docs/API_DESIGN.md), which describes the
APIs.

## Team

Each member contributed about 25%. Every change went through a pull request reviewed
by a teammate, and work was tracked on the
[project board](https://github.com/users/ZiyangChen03/projects/1).

| Member | GitHub | Main contributions |
|---|---|---|
| Le Cheng | Lance | Environment, agent API and baselines; opponent-belief agent; DQN with vectorized training, 10×10 benchmark; 2×2 window study |
| Trung Pham | trungvpham / trungpham25 | POMDP belief agent: greedy, rollout and exact optimal planners, 10×10 particles; fixes to all three learners; parity-map DQN; game client and AI Lab |
| Ziyang Chen | ZiyangChen03 | Tabular Q-learning agent; opponent-belief Q-learning; matched-budget 4×4 comparison (training, evaluation, tournament); repository owner |
| Harshavardhan Maddi | HarshaM30 | Belief-state Q-learning agent; information-gain planners; first 4×4 comparison with opponent habits and head-to-head matches |

## References

1. L. P. Kaelbling, M. L. Littman, A. R. Cassandra, "Planning and acting in
   partially observable stochastic domains," *Artificial Intelligence*, 1998. The
   POMDP framework of our planners.
2. N. Berry, "Battleship," DataGenetics blog, 2011. The probability-density strategy,
   our strongest baseline.
3. D. Silver, J. Veness, "Monte-Carlo planning in large POMDPs," NeurIPS, 2010.
   Particle beliefs and rollouts, with Battleship as a benchmark.
4. V. Mnih et al., "Human-level control through deep reinforcement learning,"
   *Nature*, 2015. The DQN method.
