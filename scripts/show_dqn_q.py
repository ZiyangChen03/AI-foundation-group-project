"""Print a trained DQN's Q-values on the board, shot by shot.

    uv run --extra dqn scripts/show_dqn_q.py results/windows_4x4/C_s0/final.pt
    uv run --extra dqn scripts/show_dqn_q.py results/windows_4x4/A_s0/final.pt \
        results/windows_4x4/C_s0/final.pt --layout 17

Each grid shows Q for every untried square, which is minus the expected number of
shots still needed, so the highest (least negative) square is fired next and is
marked with ``>``. Fired squares show ``.`` (miss), ``X`` (hit) or ``#`` (sunk).
With several models, all play the same hidden fleet; each sees only its own shots.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battleship import BattleshipEnv, all_layouts  # noqa: E402
from battleship.dqn import DQNAgent  # noqa: E402
from battleship.dqn.vec_env import HIT, MISS, SUNK, board_codes  # noqa: E402

MARK = {MISS: ".", HIT: "X", SUNK: "#"}


def describe(agent: DQNAgent) -> str:
    net = agent.model.net
    window = "2x2 blocks" if net.blocks else f"{net.kernel}x{net.kernel}"
    weights = sum(p.numel() for p in agent.model.parameters())
    return f"{net.layers} layers of {window} windows, {weights:,} weights"


def grid(agent: DQNAgent, obs) -> list[str]:
    q = agent.q_values(obs)
    codes = board_codes(obs)
    best = int(q.argmax())
    size = obs.config.size
    rows = []
    for r in range(size):
        cells = []
        for c in range(size):
            i = r * size + c
            if codes[i]:
                cells.append(f"{MARK[int(codes[i])]:>7}")
            else:
                cells.append(f"{'>' if i == best else ' '}{q[i]:6.2f}")
        rows.append(" ".join(cells))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", type=Path, help="checkpoints saved by train_dqn.py")
    p.add_argument("--layout", type=int, default=0, help="which of the board's layouts to play")
    args = p.parse_args(argv)
    agents = [DQNAgent.load(str(m)) for m in args.models]
    config = agents[0].board
    if any(a.board != config for a in agents):
        sys.exit("all models must be trained on the same board")
    layouts = list(all_layouts(config)) if config.size <= 6 else None
    if layouts is None:
        sys.exit("--layout needs an enumerable board (4x4)")
    layout = layouts[args.layout % len(layouts)]
    envs = [BattleshipEnv(config) for _ in agents]
    obs = [env.reset(layout=layout) for env in envs]
    for m, a in zip(args.models, agents):
        print(f"{m}: {describe(a)}")
    print(f"layout {args.layout}, ships at", sorted(sorted(s.cells) for s in layout), "\n")
    shot = 0
    while not all(env.done for env in envs):
        shot += 1
        print(f"--- before shot {shot}")
        blocks = [grid(a, o) if not env.done else ["(finished)"] * config.size
                  for a, o, env in zip(agents, obs, envs)]
        for row in zip(*blocks):
            print("     |     ".join(row))
        for i, (a, env) in enumerate(zip(agents, envs)):
            if not env.done:
                obs[i] = env.step(a.select_shot(obs[i])).observation
    for m, o in zip(args.models, obs):
        print(f"{m}: {o.num_shots} shots")


if __name__ == "__main__":
    main()
