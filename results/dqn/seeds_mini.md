# DQN learning curves across seeds: 4x4, all 264 layouts (exact expected shots)

Mean over the seeds at each evaluation, with the lowest and highest seed.

| Games | DQN-A (board) | DQN-D (+ density and parity) |
|---:|---:|---:|
| 0k | 13.625 (13.561–13.659) | 13.667 (13.451–14.027) |
| 10k | 9.778 (9.610–10.072) | 9.245 (9.117–9.420) |
| 20k | 9.207 (9.042–9.439) | 8.949 (8.924–8.985) |
| 30k | 9.008 (8.905–9.125) | 8.928 (8.875–9.000) |
| 40k | 9.069 (8.973–9.223) | 8.932 (8.856–9.011) |
| 50k | 8.953 (8.871–9.045) | 8.861 (8.845–8.883) |
| 60k | 8.931 (8.845–9.015) | 8.852 (8.807–8.894) |
| 70k | 8.884 (8.837–8.913) | 8.910 (8.826–9.027) |
| 80k | 8.889 (8.852–8.958) | 8.848 (8.833–8.860) |
| 90k | 8.831 (8.830–8.833) | 8.830 (8.814–8.845) |
| 100k | 8.871 (8.833–8.924) | 8.817 (8.788–8.848) |

| Variant | Seeds | Final, each seed | Final, mean ± std | Best seen, mean | Training minutes, each seed |
|---|---:|---|---:|---:|---|
| DQN-A (board) | 3 | s0 8.924, s1 8.833, s2 8.856 | 8.871 ± 0.047 | 8.831 | 1.3, 16.8 (cpu), 77.4 (cpu) |
| DQN-D (+ density and parity) | 3 | s0 8.814, s1 8.788, s2 8.848 | 8.817 ± 0.030 | 8.803 | 7.9 (cpu), 35.3 (cpu), 7.9 (cpu) |

Training time depends on the machine: a run whose device is not named was trained before the device was recorded, on another computer.
