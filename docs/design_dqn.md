# DQN for Battleship: design and results

Code: `battleship/dqn/` (`DQNAgent`, training loop, vectorized games), scripts
`scripts/train_dqn.py`, `scripts/benchmark_dqn.py` and `scripts/dqn_seeds.py`
(learning curves across seeds), tests `tests/test_dqn.py`,
results `results/dqn/`. A beginner tutorial is in `tutorial/dqn_tutorial.html`,
and a two-page report in `report/dqn_report.pdf`.

## Takeaway

- **On 4×4,** a DQN that sees only the raw board learns in 75 s to play at the level
  of probability density: 8.924 expected shots, against 8.909 for density and 8.913
  for belief greedy (all three exact). That is 2.0% above the exact optimum, 8.746.
  The board Q-table of PR #14 as submitted stayed at random level (13.9 on 40
  held-out layouts); PR #18's fixes bring it to 10.77 after 1M games, trained and
  scored on all 264 layouts. There are no held-out boards on 4×4: the DQN trains on
  the same 264 layouts it is scored on.
- **Across three training seeds on 4×4,** A averages 8.871 (8.833–8.924) and D,
  the board plus the density and parity maps, 8.817 (8.788–8.848), all exact. Every
  D seed beats probability density; two of the three A seeds do. D also learns
  faster: 9.25 against 9.78 after 10k games.
- **On 10×10,** on 2,000 test boards, the board-only DQN (A) reaches 53.0 shots.
  Adding the density map as an input plane (B) reaches **45.85**, 1.20 ± 0.46 shots
  behind probability density (44.65). Using the density as a fixed baseline under a
  learned correction (C) did not improve on it (46.05). Adding the parity map as
  well (D, the proposal's "ship-placement and parity maps" version) reaches 45.93,
  level with B (+0.08 ± 0.33 shots, paired on the same boards).
- **No learned agent beats probability density on 10×10.** Each variant was
  trained there with one seed and untuned settings; run A became unstable after 15k
  games.

## 1. Question

> Can a model-free learner, never told the placement rules, learn 10×10 Battleship,
> and does the probability-density map help it more as an input feature or as a
> starting policy?

The alternatives are limited on 10×10:
- **Exact belief and optimal planning:** need all 30,093,975,536 layouts listed.
- **Rollout planner:** no measurable gain over greedy (−0.08 ± 0.97 shots).
- **Tabular Q-learning:** fails. On the board it reaches 13.9 on 4×4 against 14.1 for
  random, with 3.5M states and about 4 updates each (PR #14 as submitted; after
  PR #18's fixes it reaches 10.77 after 1M games, trained and scored on all 264
  layouts, still behind density). On the exact belief it works on 4×4
  only (8.972, PR #15).

A network can generalize between similar boards, which the table cannot; whether that is
what it lacked was not tested.

## 2. Model

| Choice | Decision | Reason |
|---|---|---|
| Reward and discount | −1 per shot, γ = 1 | The return equals −(shots). Games always end, and every shot costs the same. γ = 0.9 would make 45- and 60-shot games look almost equal (−9.91 against −9.98) |
| State | Planes: hit, miss, sunk, on-board (all 1s), and ships afloat per length 1–5; B and C add the density map scaled to max 1; D adds the density and the parity map (below) | Observations are exact, so the board plus the remaining ships is a Markov state. The density is computed from the board, so it is a feature, not new information. The on-board plane separates the board edge (zero padding) from unknown cells |
| Network | 4 × (3×3 conv, 32 channels, ReLU), 34.6k weights | Weight sharing: the same local pattern applies at every cell. Four layers give a 9×9 view, enough to see a carrier through any cell. 32 channels were measured 1.7× cheaper than 64 |
| Head | Dueling: Q = V + A − mean A over legal cells; A from a 1×1 conv, V from global mean and max pooling | The shots still needed depend on the whole board, which a 9×9 window cannot see; the choice of cell is local. The argmax depends only on A |
| Residual (C) | Q = c·d̂ + network, c = 1, A's last layer starting at 0 | The untrained agent plays exactly like probability density |
| Parity map (D) | 1 on the untried cells where (row + column) is a multiple of the shortest ship afloat, or on every untried cell if none is | The proposal's "ship-placement and parity maps" version. Every ship afloat covers at least one of these cells, so they are the cells hunt-target + parity searches (`HuntTargetAgent._hunt_cells`; a test checks they match) |
| Targets | Double DQN, Huber loss, target network copied every 1,000 steps | The max over 100 noisy cells overestimates; Huber limits outlier errors; a frozen target stops the network chasing itself |
| Masking | Fired cells get −∞ when acting and inside the target max | No wasted shots; avoids PR #14's "untried looks best" problem |

## 3. Training

| Setting | Value | Reason |
|---|---|---|
| Parallel games | 256 tensor games (`VecBattleship`) | One forward pass picks 256 shots. Measured 1–3.5 µs per board, against ~430 µs for one game at a time |
| Replay | 200k transitions on the GPU, batch 256, each transition replayed 8× on average | Atari DQN's replay ratio; 4× cheaper than the first plan's 32× |
| Optimizer | Adam, lr 3e-4, gradient clip 10 | Slightly ahead of 1e-4 on the 4×4 pilot (8.924 against 8.962), one seed each; the gap is smaller than one run's own swing between checkpoints (8.83 to 8.92 from 50k games on), so it is not evidence that 3e-4 is better |
| Exploration | ε from 1.0 (C: 0.1) to 0.02 over the first 10% of games (4×4: 30%) | C already starts strong, so heavy random play would waste that |
| Devices | Games and density on the CPU, network on the Apple GPU (MPS) | The script now picks an NVIDIA GPU first, then MPS, then the CPU, and records the device in `summary.json`. On Windows the locked PyTorch is the CPU build |
| Speed | ~140 games/s on 10×10; 100k games in 12–14 min | – |

**Verification** (`tests/test_dqn.py`, 19 tests; tests that need no PyTorch are in
`tests/test_dqn_tools.py` and `tests/test_exact_4x4.py`):
- Random games through `VecBattleship` and `BattleshipEnv` give identical boards,
  remaining ships, shot counts and end of game at every step, on 4×4, 10×10 and a
  6×6 board that doesn't reveal sunk cells.
- The convolutional density equals `ProbabilityDensityAgent.density` exactly.
- The untrained residual agent always picks a highest-density cell.
- Decisions depend only on public results (`assert_public_only`).
- The fast greedy evaluation matches games played through `play_solo`.
- A short run learns, and save → load plays identically.

## 4. Results

**Protocol:**
- **Validation:** every 5k games the greedy policy plays 500 boards (seeds
  100000–100499), and the best checkpoint is kept. For C the best was the untrained
  network, so we report its final checkpoint.
- **Test:** 2,000 boards (seeds 0–1999), the same for every agent, played through
  `play_solo`, with paired differences against probability density.
- **4×4:** every agent plays all 264 layouts, 100 times each with different agent
  seeds, averaged layout by layout. Ships are placed uniformly at random, so this is
  the expected number of shots; the DQN is deterministic, so its number is exact,
  and the ± of the other agents is only the error left from their random
  tie-breaking.
  - There are **no held-out boards** on 4×4. Training draws its games from the same
    264 layouts, so the score says how well the agent plays this game, not how it
    generalizes to unseen boards.
  - During training the "validation" score on 4×4 is the same exact score, so
    `best.pt` is the checkpoint with the best test score (8.830 at 90k games for
    lr 3e-4). That number is its true expected shots, but it was picked by looking
    at the test score among 11 checkpoints (from 50k games on they swing between
    8.83 and 8.92), so we report `final.pt` (a fixed 100k games) instead.

### 10×10 (`results/dqn/benchmark_classic.md`)

| Agent | Shots | ± 95% | Std | Worst | Paired vs density | Hunting | Targeting | ms / shot | Training |
|---|---|---|---|---|---|---|---|---|---|
| random | 95.27 | 0.22 | 5.00 | 100 | +50.62 ± 0.45 | 5.94 | 89.33 | 0.01 | – |
| hunt-target + parity | 50.76 | 0.39 | 8.88 | 75 | +6.11 ± 0.55 | 32.93 | 17.83 | 0.04 | – |
| probability density | 44.65 | 0.40 | 9.10 | 73 | – | 27.46 | 17.19 | 0.27 | – |
| belief greedy (particles) | 44.50 | 0.41 | 9.30 | 73 | −0.15 ± 0.51 | 27.32 | 17.19 | 115 | – |
| DQN-A (board) | 53.00 | 0.45 | 10.17 | 97 | +8.35 ± 0.54 | 17.68 | 35.31 | 1.4 | 12.4 min |
| **DQN-B (+ density input)** | **45.85** | 0.32 | 7.32 | 64 | +1.20 ± 0.46 | 17.09 | 28.76 | 2.6 | 14.1 min |
| DQN-C (residual) | 46.05 | 0.32 | 7.33 | 62 | +1.41 ± 0.46 | 19.69 | 26.36 | 2.7 | 14.0 min |
| DQN-D (+ density and parity) | 45.93 | 0.33 | 7.62 | 65 | +1.28 ± 0.47 | 22.81 | 23.12 | 2.7 | 137 min (CPU) |

D was trained with B's settings, on a Windows CPU instead of the Apple GPU, so its
training time is not comparable. Paired with B on the same boards, D − B =
+0.08 ± 0.33 (D better on 954 boards, worse on 926, tied on 120). The benchmark
file was regenerated on the CPU for this row; A and C come out at 52.999 and
46.062 there, because nearly tied Q-values are ordered differently, and this table
keeps their original numbers.

"Hunting" counts shots fired while no unsunk hit is showing; "targeting" counts the
rest. Std and Worst are over the 2,000 games. "ms / shot" is each agent's own decision
time (`select_shot`) on a Windows laptop CPU, measured with 12 games running in
parallel: compare the rows with each other, not with other machines.

The density-input DQNs (B, C, D) are more consistent than probability density even
though their mean is about a shot higher: a spread of 7.3–7.6 shots against 9.1,
and a worst game of 62–65 shots against 73. They decide in about 2.7 ms a shot, ten
times slower than probability density (0.27 ms) and about 40 times faster than belief
greedy on 1,000 sampled layouts (115 ms).

### 4×4 (`results/dqn/benchmark_mini.md`)

Expected shots over all 264 layouts, each played 100 times. The DQN rows are exact
(deterministic); the ± on the others is from their random tie-breaking. The Exact
column comes from `scripts/exact_4x4.py` (every tie enumerated for density, the
belief-state planner for belief greedy and the optimum). Std and Worst are over the
26,400 games; ms / shot is measured with 12 games running in parallel.

| Agent | Shots | Std | Worst | Paired vs density | ms / shot | Exact |
|---|---|---|---|---|---|---|
| random | 14.165 ± 0.023 | 1.93 | 16 | +5.249 ± 0.027 | 0.004 | – |
| hunt-target + parity | 9.656 ± 0.024 | 2.02 | 15 | +0.740 ± 0.028 | 0.010 | – |
| probability density | 8.916 ± 0.015 | 1.60 | 13 | – | 0.027 | 8.909 |
| belief greedy | 8.920 ± 0.015 | 1.61 | 13 | +0.004 ± 0.011 | 0.108 | 8.913 |
| DQN-A, seed 0 (75 s, `final.pt`) | 8.924 | 1.59 | 12 | +0.008 ± 0.015 | 0.9 | 8.924 |
| DQN-A, seed 1 | 8.833 | 1.62 | 12 | −0.083 ± 0.015 | 1.1 | 8.833 |
| DQN-A, seed 2 | 8.856 | 1.70 | 13 | −0.060 ± 0.015 | 1.4 | 8.856 |
| DQN-A, lr 1e-4, seed 0 | 8.962 | 1.66 | 13 | +0.046 ± 0.015 | 1.7 | 8.962 |
| **DQN-D, seed 0** (density + parity) | 8.814 | 1.63 | 12 | −0.101 ± 0.015 | 3.6 | 8.814 |
| **DQN-D, seed 1** | **8.788** | 1.62 | 12 | −0.128 ± 0.015 | 3.8 | 8.788 |
| **DQN-D, seed 2** | 8.848 | 1.60 | 12 | −0.067 ± 0.015 | 3.6 | 8.848 |
| optimal V\* (from `planning.py`) | – | – | – | – | – | 8.746 |

Every DQN checkpoint is `final.pt` (100k games). The A and D seeds share all other
settings. D decides more slowly than A because it computes the density map for every
shot. The paired margins come from density's coin flips alone, since the DQN plays
each layout the same way every time.

An earlier version of this table played each tie-breaking agent once per layout,
so one coin flip per layout set their scores (density came out at 8.864 and belief
greedy at 8.879, against exact values of 8.909 and 8.913), and it gave the DQN's
difference to density as +0.06 ± 0.26. The exact difference is +0.015: the DQN is
better on 127 layouts and worse on 137.

DQN-D was trained with DQN-A's 4×4 settings (100k games, `final.pt`). Against
density's exact 8.909, seed 0 is −0.095 (better on 135 layouts, worse on 129).
There is no density-only 4×4 run with the same settings, so these runs do not
separate the parity map from the density map.

### 4×4 learning curves across seeds (`results/dqn/seeds_mini.md`, `seeds_mini.svg`)

Exact expected shots at each evaluation: the mean over seeds 0–2, with the lowest
and highest seed. Both variants had the same budget of 100k training games.

| Games | A (board) | D (+ density and parity) |
|---|---|---|
| 0 | 13.63 (13.56–13.66) | 13.67 (13.45–14.03) |
| 10k | 9.78 (9.61–10.07) | 9.25 (9.12–9.42) |
| 20k | 9.21 (9.04–9.44) | 8.95 (8.92–8.99) |
| 30k | 9.01 (8.91–9.13) | 8.93 (8.88–9.00) |
| 50k | 8.95 (8.87–9.05) | 8.86 (8.85–8.88) |
| 70k | 8.88 (8.84–8.91) | 8.91 (8.83–9.03) |
| 100k | **8.871** (8.833–8.924) | **8.817** (8.788–8.848) |

At the end, D is 0.054 shots ahead of A on average. The seeds of each variant
differ by up to 0.09 (std 0.047 for A and 0.030 for D), so three seeds do not settle
the final gap. The early gap is clearer: after 10k and 20k games every D seed is
ahead of every A seed. Training time was not measured cleanly: these runs shared the
laptop with other jobs, and D runs with identical settings took 8 to 35 minutes on its CPU.

### Learning curves (validation, 500 boards; density scores 44.13 on them)

| Games | A | B | C | D |
|---|---|---|---|---|
| 0 | 90.5 | 93.5 | 44.1 | 95.6 |
| 5k | 55.6 | 50.5 | 56.3 | 49.0 |
| 15k | **52.4** | 49.6 | 47.4 | 49.4 |
| 30k | 52.9 | 46.3 | 45.9 | 46.2 |
| 55k | 60.6 | 45.9 | 44.6 | 45.8 |
| 100k | 55.8 | **45.7** | 45.6 | 45.9 |

D's best was 45.6 at 80k games (`best.pt`).

## 5. Findings

1. **A network learns from the state that left the Q-table behind.** The same
   raw-board state that left PR #14 at random level reaches density level on 4×4.
   Sharing what it learns across similar boards is the likely reason, but we did not
   test it, and PR #18 shows that part of PR #14's gap came from its design choices
   (10.77 after its fixes).
2. **The density helps as a feature, not as a policy.**
   - As an input (B), it is worth 7.2 shots over board-only (A).
   - As a fixed baseline (C), early corrections are badly calibrated: the agent
     drops from 44 to 56 in the first 5k games and never recovers past its start.
3. **The DQN spends its shots differently.** It hunts in fewer shots than density
   (17.1 against 27.5), but fires many more while a damaged ship is still afloat
   (28.8 against 17.2). It tends to leave a hit ship and probe elsewhere, which costs
   more than it saves.
4. **A is unstable.** Its best was at 15k games; afterwards validation wandered
   between 53 and 62 while the training loss rose from 0.36 to 1.9. This is the
   usual DQN divergence.
5. **The parity map moves shots, not the total.** D hunts in more shots than B
   (22.8 against 17.1) and targets in fewer (23.1 against 28.8), closer to
   density's split, but its total is level with B. The density already marks
   where ships can fit, so the parity map adds little on top of it.
6. **There is little headroom.** On 4×4 greedy is within 2% of optimal, and belief
   greedy is level with density on 10×10, so beating density likely means gaining
   less than a shot.
7. **On 4×4, domain knowledge buys speed more than a final score.** With three
   seeds each, D ends 0.054 shots ahead of A, inside the seed-to-seed spread, but it
   gets there with fewer games (9.25 against 9.78 after 10k). All six seeds of A
   and D end below density's 8.909 except A's seed 0 (8.924), and D's best seed,
   8.788, is 0.042 shots from the exact optimum.

## 6. Limitations and next steps

- **Limitations:** one seed per variant on 10×10 (three for A and D on 4×4), no
  hyperparameter search, a single validation set. The parity-only variant (`--variant parity`, board + parity
  without the density) is implemented but not trained.
- **Stability:** a lower learning rate and less frequent target copies to fix A;
  then early stopping.
- **Fewer games:** n-step returns.
- **Throughput:** overlap the CPU game step with GPU training, and compute the
  density on the GPU.
- **Residual agent:** learn V first, before the correction may change the density's
  ranking.
- **Multiple seeds** for every variant on 10×10, and a 10×10 round-robin
  tournament: `scripts/round_robin.py` plays every pair on the same fleets with the
  first player alternating, but it has not been run for this report.

## Reproduce

```bash
uv run --extra dqn scripts/train_dqn.py --board mini --variant board --games 100000 --eval-every 10000 --learn-start 5000
uv run --extra dqn scripts/train_dqn.py --board classic --variant board    --games 100000 --eval-every 5000 --eps-fraction 0.1
uv run --extra dqn scripts/train_dqn.py --board classic --variant density  --games 100000 --eval-every 5000 --eps-fraction 0.1
uv run --extra dqn scripts/train_dqn.py --board classic --variant residual --games 100000 --eval-every 5000 --eps-start 0.1 --eps-fraction 0.1
uv run --extra dqn scripts/train_dqn.py --board classic --variant density-parity --games 100000 --eval-every 5000 --eps-fraction 0.1
uv run --extra dqn scripts/train_dqn.py --board mini --variant density-parity --games 100000 --eval-every 10000 --learn-start 5000
# seeds 1 and 2 of A and D on 4x4: the two mini commands above with --seed 1, then --seed 2
uv run scripts/dqn_seeds.py mini                                                    # seed curves, seconds
uv run --extra dqn scripts/benchmark_dqn.py classic results/dqn/classic_board_s0/best.pt \
    results/dqn/classic_density_s0/best.pt results/dqn/classic_residual_s0/final.pt \
    results/dqn/classic_density-parity_s0/best.pt                                      # ~5 min
uv run --extra dqn scripts/benchmark_dqn.py mini results/dqn/mini_board_s{0,1,2}/final.pt \
    results/dqn/mini_density-parity_s{0,1,2}/final.pt \
    results/dqn/mini_board_lr1e-4_s0/final.pt                                         # ~6 min
uv run --extra dqn scripts/exact_4x4.py results/dqn/mini_board_s0/final.pt \
    results/dqn/mini_density-parity_s0/final.pt                                       # ~1 min
```

Which checkpoint each table uses, and why: `results/dqn/README.md`.
The 4×4 runs in `results/dqn/` were trained with an output folder given explicitly;
`mini_board_lr1e-4_s0` adds `--lr 0.0001`.
