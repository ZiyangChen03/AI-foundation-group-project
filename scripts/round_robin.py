"""Round-robin tournament on 10x10: both DQNs, belief greedy and the baselines.

    uv run --extra dqn scripts/round_robin.py
    uv run --extra dqn scripts/round_robin.py --seeds 20 --out results/tournament_test

Two players fire at each other's fleets, one shot each in turn, and the first to
sink the other's fleet wins (``battleship.tournament.play_match``). Every pair
plays the same ``--seeds`` match seeds, each seed twice with the seats swapped:

  - a seed fixes both fleets (placed uniformly at random) and both seats' random
    tie-breaking, so every pair meets the same fleets (controlled placements);
  - seat 0 always shoots first, so swapping seats alternates the first player,
    and across the two matches each player fires at both fleets of the seed.

Shooting first matters: when both players need the same number of shots, the
one who started wins. A player's shots do not change the other's board, so a
match is a race between two solo games.

Writes <out>/tournament.md (win rates with 95% margins), matches.csv (one row per
match) and summary.json.
"""

import argparse
import csv
import json
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battleship import CLASSIC  # noqa: E402
from battleship.agents import (BeliefAgent, HuntTargetAgent,  # noqa: E402
                               ProbabilityDensityAgent, RandomAgent)
from battleship.tournament import play_match  # noqa: E402

BASELINES = {"random": RandomAgent, "hunt-target+parity": lambda: HuntTargetAgent(True),
             "probability-density": ProbabilityDensityAgent, "belief-greedy": BeliefAgent}
DEFAULT = {"probability-density": "probability density",
           "belief-greedy": "belief greedy (particles)",
           "hunt-target+parity": "hunt-target + parity",
           "results/dqn/classic_board_s0/best.pt": "DQN-A (board)",
           "results/dqn/classic_density-parity_s0/best.pt": "DQN-D (density + parity)"}
SEED_BASE = 500_000          # match seeds start here, apart from the benchmark (0-1999)
                             # and validation (100000+) boards


def make_agent(spec):
    if spec in BASELINES:
        return BASELINES[spec]()
    import torch
    torch.set_num_threads(1)
    from battleship.dqn import DQNAgent
    return DQNAgent.load(spec)


def play(job):
    """Both seatings of each seed for one pair: rows of (seed, seat-0 player,
    winner, shots fired by each player)."""
    i, j, a_spec, b_spec, seeds = job
    agents = {i: make_agent(a_spec), j: make_agent(b_spec)}
    rows = []
    for seed in seeds:
        for first, second in ((i, j), (j, i)):
            match = play_match(agents[first], agents[second], CLASSIC, first=0, seed=SEED_BASE + seed)
            winner = (first, second)[match.winner]
            shots = {first: match.records[0].num_shots, second: match.records[1].num_shots}
            rows.append((seed, first, second, winner, shots[i], shots[j]))
    return i, j, rows


def margin(p, n):
    return 1.96 * (p * (1 - p) / n) ** .5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("players", nargs="*", help="baseline names or DQN checkpoints (default: the five in DEFAULT)")
    p.add_argument("--seeds", type=int, default=300, help="match seeds per pair; each is played twice")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("results/tournament_10x10"))
    args = p.parse_args(argv)
    if args.seeds < 1:
        p.error("--seeds must be positive")
    specs = args.players or list(DEFAULT)
    if len(specs) < 2 or len(set(specs)) != len(specs):
        p.error("a tournament needs at least two different players")
    names = [DEFAULT.get(s, s if s in BASELINES else f"{Path(s).parent.name}/{Path(s).stem}") for s in specs]

    seeds = list(range(args.seeds))
    chunks = [seeds[k::args.jobs] for k in range(args.jobs)]
    jobs = [(i, j, specs[i], specs[j], chunk)
            for i, j in combinations(range(len(specs)), 2) for chunk in chunks if chunk]
    started = time.time()
    n = len(specs)
    wins = [[0] * n for _ in range(n)]
    games = [[0] * n for _ in range(n)]
    first_wins = total = 0
    matches = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, j, rows in pool.map(play, jobs):
            for seed, first, second, winner, shots_i, shots_j in rows:
                loser = j if winner == i else i
                wins[winner][loser] += 1
                games[i][j] += 1
                games[j][i] += 1
                first_wins += winner == first
                total += 1
                matches.append(dict(seed=SEED_BASE + seed, first=names[first], second=names[second],
                                    winner=names[winner], player_a=names[i], shots_a=shots_i,
                                    player_b=names[j], shots_b=shots_j))
    seconds = time.time() - started

    rate = [[wins[a][b] / games[a][b] if games[a][b] else None for b in range(n)] for a in range(n)]
    overall = [st.mean(r for r in rate[a] if r is not None) for a in range(n)]
    order = sorted(range(n), key=lambda a: -overall[a])
    per_pair = 2 * args.seeds
    lines = ["# Round-robin tournament: 10x10", "",
             f"Every pair played {args.seeds} match seeds twice with the seats swapped "
             f"({per_pair} matches a pair), so each player shot first in half of them and both met "
             f"the same fleets. Cells: how often the row player beat the column player, "
             f"± the 95% margin (±{margin(.5, per_pair):.3f} at 50%).", "",
             "| Player | " + " | ".join(names[b] for b in order) + " | Average |",
             "|---|" + "---:|" * (n + 1)]
    for a in order:
        cells = ["–" if a == b else f"{rate[a][b]:.3f} ± {margin(rate[a][b], games[a][b]):.3f}" for b in order]
        lines.append(f"| {names[a]} | " + " | ".join(cells) + f" | {overall[a]:.3f} |")
    lines += ["", f"The player who shot first won {first_wins} of {total} matches "
                  f"({first_wins / total:.3f}).", "", f"{seconds:.0f} s, {args.jobs} processes"]
    text = "\n".join(lines)
    print(text)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tournament.md").write_text(text + "\n", encoding="utf-8")
    matches.sort(key=lambda m: (m["player_a"], m["player_b"], m["seed"], m["first"]))
    with (args.out / "matches.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(matches[0]))
        writer.writeheader()
        writer.writerows(matches)
    summary = dict(players=names, specs=specs, seeds=args.seeds, matches_per_pair=per_pair,
                   seed_base=SEED_BASE, wins=wins, games=games, win_rate=rate, average=overall,
                   first_player_wins=first_wins, matches=total, seconds=seconds)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
