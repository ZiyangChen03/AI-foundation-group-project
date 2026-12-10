"""The players on the select screen, built from the model registry.

``battleship/models.py`` knows every player, whether it can play on a board
and how many shots it averages. This module gives each one what a select
screen needs: a short name in capitals, a class ("Rules", "Planner", ...),
a badge, a rank among the AIs on that board and a lock reason a player can
read. Every number shown comes from the project's results; nothing is made up.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .. import models
from ..config import CLASSIC, MINI, GameConfig

# key -> (short name, badge mark, family, badge letter)
LOOKS = {
    "you": ("YOU", "anchor", "you", ""),
    "random": ("RANDOM", "dice", "rules", ""),
    "hunt-noparity": ("HUNTER", "crosshair", "rules", ""),
    "hunt": ("HUNTER+", "crosshair-parity", "rules", ""),
    "density": ("DENSITY", "contour", "rules", ""),
    "belief": ("BELIEF", "radar", "planner", ""),
    "optimal": ("OPTIMAL", "star", "planner", ""),
    "infogain": ("INFO GAIN", "sonar", "planner", ""),
    "rollout": ("ROLLOUT", "tree", "planner", ""),
    "q:belief": ("BELIEF-Q", "grid-belief", "table", ""),
    "q:opponent": ("OPPONENT-Q", "grid-belief", "table", "O"),
}
KIND = {"you": "Human", "rules": "Rules", "planner": "Planner", "table": "Q-table",
        "network": "Neural net"}


@dataclass(frozen=True)
class Player:
    choice: models.Choice
    name: str
    mark: str
    family: str
    letter: str = ""
    rank: int | None = None          # 1 = fewest shots among the AIs on this board
    of: int = 0                      # how many ranked AIs

    @property
    def key(self) -> str:
        return self.choice.key

    @property
    def kind(self) -> str:
        return KIND[self.family]

    @property
    def human(self) -> bool:
        return self.choice.human

    @property
    def available(self) -> bool:
        return self.choice.available

    @property
    def about(self) -> str:
        return self.choice.about

    @property
    def shots(self) -> float | None:
        return self.choice.shots

    @property
    def lock(self) -> str:
        """Why it cannot play here, in words for a player (the registry's
        reason is written for developers)."""
        problem = self.choice.problem
        if not problem:
            return ""
        if "PyTorch" in problem:
            return "Install PyTorch to play"
        if "not trained" in problem:
            return "Not trained yet"
        if "4 × 4 only" in problem or "works on 4 × 4" in problem:
            return "Harbor 4 × 4 only"
        if "PR #27" in problem:
            return "Coming soon"
        return "Unavailable"

    def make(self):
        return self.choice.make() if self.choice.make else None


def _looks(choice: models.Choice):
    if choice.key in LOOKS:
        return LOOKS[choice.key]
    key = choice.key
    if key.startswith("q:rerun_"):
        budget = key.removeprefix("q:rerun_").upper()
        return f"Q-TABLE {budget}", "grid", "table", ""
    if key.startswith("q:"):
        return "Q-TABLE", "grid", "table", ""
    if key.startswith("dqn"):
        letter = choice.name.split(":")[0].removeprefix("DQN-") if ":" in choice.name else ""
        extra = " 2X2" if "windows" in choice.name else \
            " ALT" if "(" in choice.name else ""        # another setting of the same variant
        return f"DQN-{letter}{extra}" if letter else "DQN", "network", "network", letter
    return choice.name.upper()[:10], "grid", "rules", ""


def board_config(board: str) -> GameConfig:
    return MINI if board == "mini" else CLASSIC


@lru_cache(maxsize=4)
def players(board: str) -> tuple[Player, ...]:
    """Everyone for ``board`` ("mini" or "classic"), You first, then by family."""
    config = board_config(board)
    raw = []
    for choice in models.choices(config):
        name, mark, family, letter = _looks(choice)
        raw.append((choice, name, mark, family, letter))
    ranked = sorted((c.shots, c.key) for c, *_ in raw
                    if c.available and not c.human and c.shots is not None)
    place = {key: i + 1 for i, (_, key) in enumerate(ranked)}
    return tuple(Player(c, name, mark, family, letter, place.get(c.key), len(ranked))
                 for c, name, mark, family, letter in raw)


def find(board: str, key: str) -> Player:
    for f in players(board):
        if f.key == key:
            return f
    raise KeyError(key)


def default_ai(board: str, avoid: str = "") -> Player:
    """A sensible opponent: Belief, else the first AI that can play."""
    pool = [f for f in players(board) if f.available and not f.human and f.key != avoid]
    for key in ("belief", "density", "hunt"):
        for f in pool:
            if f.key == key:
                return f
    return pool[0]
