# Local trained check-in models

Each method: seed 0, 1,000,000 Q-learning episodes. Opponent Q additionally learns 1,000 history games from an edge-preferring opponent.

| Method | Uniform mean shots | Edge-opponent mean shots | States |
|---|---:|---:|---:|
| raw | 10.5909 | 10.2403 | 2,220,971 |
| belief | 8.9318 | 9.4927 | 320,269 |
| opponent | 9.5227 | 8.4674 | 295,600 |

The table uses one fixed policy seed per layout on all 264 layouts, weighted by each distribution. This is a single-training-seed demo, not a multi-seed benchmark. Belief Q and Opponent Q also have exact policy values in verification.json.

All 792 demo trajectories match the original runner shot for shot; legal completion; frozen table state counts and checkpoint hashes.

Files: raw/seed_0.json.gz, belief/seed_0.json.gz, opponent/seed_0.json.gz. SHA-256 hashes and original commands are recorded in manifest.json. See ../README.md for protocols and source provenance.
