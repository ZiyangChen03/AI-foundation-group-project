"""Window-size experiment on 4x4 (report/dqn_proposal.tex): four networks, five seeds each.

    uv run --extra dqn scripts/train_windows_4x4.py            # ~30 min, all 20 runs
    uv run --extra dqn scripts/train_windows_4x4.py --summary  # table only

    A  four 3x3 layers (the current network; sees 9x9)
    B  two 3x3 layers (sees 5x5)
    C  four 2x2 layers, alternating direction (sees a centred 5x5)
    D  non-overlapping 2x2 blocks: one stride-2 layer, then 1x1 layers

Training settings are the earlier 4x4 run's (docs/design_dqn.md, "Reproduce").
Each run's final greedy score over all 264 layouts is the exact expected number
of shots, so ``final.pt`` is what the table reports. Runs already finished are
skipped, so the script can be restarted.
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_dqn  # noqa: E402

VERSIONS = {
    "A": (["--layers", "4"], "four 3x3 layers"),
    "B": (["--layers", "2"], "two 3x3 layers"),
    "C": (["--layers", "4", "--kernel", "2"], "four 2x2 layers, alternating"),
    "D": (["--layers", "2", "--blocks"], "2x2 blocks, no overlap"),
}
COMMON = ["--board", "mini", "--variant", "board", "--games", "100000",
          "--eval-every", "10000", "--learn-start", "5000"]
OUT = Path("results/windows_4x4")


def run_dir(version: str, seed: int) -> Path:
    return OUT / f"{version}_s{seed}"


def summary(seeds) -> str:
    lines = ["| Version | Network | Weights | Mean shots (exact, per seed) | Mean ± sd over seeds |",
             "|---|---|---:|---|---:|"]
    for version, (_, text) in VERSIONS.items():
        scores, weights = [], None
        for seed in seeds:
            path = run_dir(version, seed) / "summary.json"
            if path.exists():
                data = json.loads(path.read_text())
                scores.append(data["final"]["eval_mean"])
                weights = data["parameters"]
        if not scores:
            continue
        sd = st.stdev(scores) if len(scores) > 1 else float("nan")
        lines.append(f"| {version} | {text} | {weights:,} | "
                     f"{', '.join(f'{s:.3f}' for s in scores)} | {st.mean(scores):.3f} ± {sd:.3f} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--versions", default="ABCD")
    p.add_argument("--summary", action="store_true", help="only print the table")
    args = p.parse_args(argv)
    seeds = range(args.seeds)
    if not args.summary:
        for seed in seeds:                      # seed-major: early stop still covers every version
            for version in args.versions:
                out = run_dir(version, seed)
                if (out / "summary.json").exists():
                    continue
                print(f"=== {version} seed {seed}", flush=True)
                train_dqn.main(COMMON + VERSIONS[version][0]
                               + ["--seed", str(seed), "--out", str(out)])
    table = summary(seeds)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("# 4x4 window experiment (all 264 layouts)\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
