"""uv run python -m battleship.game [--board mini|classic] [--mute]"""

import argparse

from . import play


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Play Battleship against the project's AIs.")
    parser.add_argument("--board", choices=("mini", "classic"), help="board offered first")
    parser.add_argument("--mute", action="store_true", help="no sound effects")
    args = parser.parse_args(argv)
    play(board=args.board, sound=False if args.mute else None)


if __name__ == "__main__":
    main()
