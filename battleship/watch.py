"""Open the AI Lab on one agent: watch it play with its belief on the board.

    uv run python -m battleship.watch                          # POMDP agent on 4 x 4
    uv run python -m battleship.watch --agent optimal          # exact optimal policy
    uv run python -m battleship.watch --agent density --no-reveal
    uv run python -m battleship.watch --board classic --seed 7
    uv run python -m battleship.watch --agent optimal --show q   # Q* on every square
    uv run python -m battleship.watch --agent infogain --show i  # information gain (bits)

The lab shades each untried square by the view chosen with keys 1-4:

    heat map    P(ship at square) for the belief agents (probability density
                shows its scores relative to the best; other agents on 4 x 4
                show the exact odds)
    learned     -Q, a learned agent's own estimate of the shots left (DQN,
                Q-tables; not among the agents here, open those from the game)
    Q*          expected shots still needed if the agent fires there now and
                plays optimally afterwards (any agent on 4 x 4)
    info gain   bits of uncertainty about the layout the shot removes on
                average, log2(layouts now) - E[log2(layouts left)]

Space fires the next shot, A plays on by itself, H shows the hidden fleet, N
deals a new board. The numbers come from ``battleship/analysis.py``.

The optimal and rollout agents solve the belief-state MDP on their first move
(about 10 s on 4 x 4). The solved table is saved in .cache/planner/ and read
back on the next launch, so that wait happens only once per machine.
"""

import argparse

from .agents import BeliefAgent, HuntTargetAgent, ProbabilityDensityAgent, RandomAgent
from .config import CLASSIC, MINI, GameConfig

AGENTS = {
    "belief": lambda: BeliefAgent(),
    "rollout": lambda: BeliefAgent(planner="rollout"),
    "optimal": lambda: BeliefAgent(planner="optimal"),
    "infogain": lambda: BeliefAgent(planner="infogain"),
    "density": ProbabilityDensityAgent,
    "hunt": lambda: HuntTargetAgent(parity=True),
    "random": RandomAgent,
}
POMDP = ("belief", "rollout", "optimal", "infogain")


def parse(argv=None):
    parser = argparse.ArgumentParser(description="Watch an agent play Battleship in the AI Lab.")
    parser.add_argument("--agent", choices=sorted(AGENTS), default="belief")
    parser.add_argument("--board", choices=("mini", "classic"), default="mini")
    parser.add_argument("--no-reveal", action="store_true",
                        help="sinking a ship does not reveal its cells")
    parser.add_argument("--seed", type=int, default=0, help="which hidden board to start on")
    parser.add_argument("--delay", type=int, default=None,
                        help="ms per shot when playing on (sets the AI speed for this run)")
    parser.add_argument("--auto", action="store_true", help="play on by itself from the start")
    parser.add_argument("--step", "--manual", dest="step", action="store_true",
                        help="one shot per Space (the default; kept for old commands)")
    parser.add_argument("--show", choices=("p", "q", "i"), default="p",
                        help="p: P(ship) on each square; q: Q*, the expected shots left; "
                             "i: information gain in bits (4 x 4 only)")
    parser.add_argument("--mute", action="store_true", help="no sound effects")
    args = parser.parse_args(argv)
    if args.agent in ("optimal", "rollout", "infogain") and args.board == "classic":
        parser.error(f"--agent {args.agent} needs the exact belief; use --board mini")
    if args.show != "p" and args.board == "classic":
        parser.error(f"--show {args.show} needs the exact belief; use --board mini")
    return args


def main(argv=None):
    args = parse(argv)
    base = MINI if args.board == "mini" else CLASSIC
    config = GameConfig(base.size, base.fleet, reveal_sunk_cells=not args.no_reveal)
    speed = None
    if args.delay is not None:
        speed = "fast" if args.delay < 300 else "normal" if args.delay < 700 else "slow"
    from .game import play
    play(board=args.board, start="lab", agent=args.agent, view=args.show, seed=args.seed,
         sound=False if args.mute else None, config=config,
         agent_object=AGENTS[args.agent](), auto=args.auto and not args.step, speed=speed)


if __name__ == "__main__":
    main()
