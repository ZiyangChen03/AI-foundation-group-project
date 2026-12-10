"""Start the game from the command line.

    uv run battleship                                # title screen
    uv run battleship --board classic                # 10 x 10 offered first
    uv run battleship --hand                         # straight into Solo hunt
    uv run battleship --agent belief                 # straight into the AI Lab

``uv run battleship_4x4.py`` (the old name) still works and takes the same options.

The game itself lives in ``battleship/game/``. ``--agent`` takes the options of
``python -m battleship.watch`` (--show, --seed, --auto, ...).
"""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description="Play Battleship against the project's AIs.")
    parser.add_argument("--board", choices=("mini", "classic"), default=None,
                        help="board offered first (default: the last one played)")
    parser.add_argument("--agent", help="open the AI Lab with this agent, e.g. belief or optimal")
    parser.add_argument("--hand", action="store_true", help="go straight to Solo hunt")
    parser.add_argument("--mute", action="store_true", help="no sound effects")
    args, rest = parser.parse_known_args(argv)
    if args.agent:
        from . import watch
        watch.main(["--agent", args.agent, "--board", args.board or "mini",
                    *(["--mute"] if args.mute else []), *rest])
        return
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    from .game import play
    play(board=args.board, start="solo" if args.hand else "title",
         sound=False if args.mute else None)


if __name__ == "__main__":
    main()
