# 2x2 windows on 10x10

Can 2x2 windows, with about half the weights, play 10x10 as well as the 3x3 DQNs?
Each run is four 2x2 layers of 32 filters (a 5x5 view), seed 0, with DQN-A's and
DQN-B's 10x10 training settings. Checkpoints are picked on the 500 validation boards
(seeds 100,000+), so `best.pt` is the one to report; the test is the 2,000 test boards.

| Run | Input | Weights | Test shots (± 95%) | Paired vs density |
|---|---|---:|---:|---:|
| `A_2x2x4_s0` | board | 17,826 | 51.07 ± 0.51 | +6.42 ± 0.60 |
| `A_2x2x4_lr1e-4_t2000_s0` | board, lr 1e-4, target every 2,000 | 17,826 | **50.11** ± 0.47 | +5.46 ± 0.55 |
| `B_2x2x4_s0` | board + density | 17,954 | **45.20** ± 0.36 | +0.55 ± 0.48 |
| DQN-A, 3x3 (`results/dqn/classic_board_s0`) | board | 34,626 | 53.00 ± 0.45 | +8.35 ± 0.54 |
| DQN-B, 3x3 (`results/dqn/classic_density_s0`) | board + density | 34,914 | 45.85 ± 0.32 | +1.20 ± 0.46 |
| hunt-target + parity | | | 50.76 ± 0.39 | +6.11 ± 0.55 |
| probability density | | | 44.65 ± 0.40 | |

From the board alone, 2x2 windows beat the 3x3 DQN-A by about 2-3 shots, and with
the slower learning rate they edge past hunt-target + parity. The lr 1e-4 run peaked
at 35k games and then fell apart (66 shots at 100k), so the instability is not fixed.
Eight 2x2 layers (a 9x9 view) learned much more slowly and were stopped at 10k games.
One seed each.

    uv run --extra dqn scripts/train_dqn.py --board classic --variant board \
        --games 100000 --eval-every 5000 --eps-fraction 0.1 --learn-start 10000 \
        --channels 32 --layers 4 --kernel 2 --seed 0 --out results/windows_10x10/A_2x2x4_s0
    # A_2x2x4_lr1e-4_t2000_s0: add --lr 1e-4 --target-every 2000
    # B_2x2x4_s0: --variant density
    uv run --extra dqn scripts/benchmark_dqn.py classic \
        results/dqn/classic_board_s0/best.pt results/dqn/classic_density_s0/best.pt \
        results/windows_10x10/*/best.pt --baselines hunt-target+parity probability-density \
        --out results/windows_10x10/benchmark_classic
