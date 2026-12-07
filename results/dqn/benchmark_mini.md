# DQN benchmark: 4x4, all 264 layouts x 100 agent seeds (expected shots)

| Agent | Mean shots | ± 95% | Std | Median | Worst | Hunting | Targeting | ms / shot | Paired vs density (95%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 14.165 | 0.023 | 1.93 | 15.0 | 16 | 3.38 | 10.78 | 0.010 | +5.249 ± 0.027 |
| hunt-target+parity | 9.656 | 0.024 | 2.02 | 10.0 | 15 | 5.00 | 4.66 | 0.033 | +0.740 ± 0.028 |
| probability-density | 8.916 | 0.015 | 1.60 | 9.0 | 13 | 4.28 | 4.63 | 0.098 | - |
| belief-greedy | 8.920 | 0.015 | 1.61 | 9.0 | 13 | 4.23 | 4.69 | 0.378 | +0.004 ± 0.011 |
| mini_board_s0/final | 8.924 | 0.000 | 1.59 | 9.0 | 12 | 4.02 | 4.91 | 1.600 | +0.008 ± 0.015 |
| mini_board_s1/final | 8.833 | 0.000 | 1.62 | 9.0 | 12 | 3.85 | 4.98 | 1.537 | -0.083 ± 0.015 |
| mini_board_s2/final | 8.856 | 0.000 | 1.70 | 9.0 | 13 | 3.47 | 5.38 | 1.881 | -0.060 ± 0.015 |
| mini_density-parity_s0/final | 8.814 | 0.000 | 1.63 | 9.0 | 12 | 3.97 | 4.85 | 3.379 | -0.101 ± 0.015 |
| mini_density-parity_s1/final | 8.788 | 0.000 | 1.62 | 9.0 | 12 | 3.89 | 4.90 | 2.659 | -0.128 ± 0.015 |
| mini_density-parity_s2/final | 8.848 | 0.000 | 1.60 | 9.0 | 12 | 3.91 | 4.94 | 2.831 | -0.067 ± 0.015 |
| mini_board_lr1e-4_s0/final | 8.962 | 0.000 | 1.66 | 9.0 | 13 | 3.84 | 5.12 | 1.163 | +0.046 ± 0.015 |
| optimal V* (exact, planning.py) | 8.746 | 0.000 | - | - | - | - | - | - | - |

357 s, 12 games in parallel
