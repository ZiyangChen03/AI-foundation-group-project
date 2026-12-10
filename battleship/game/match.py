"""One match between two players, without any drawing.

``envs[i]`` is the board player i fires at, so it holds the other player's
fleet. A person who placed their own ships has that layout on the board the
AI fires at. Turns alternate; the first to sink the whole fleet wins.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..config import GameConfig
from ..env import BattleshipEnv, Result
from ..runner import GameRecord


@dataclass
class Tally:
    shots: int = 0
    hits: int = 0
    sunk: int = 0
    streak: int = 0
    best_streak: int = 0

    @property
    def accuracy(self) -> float:
        return self.hits / self.shots if self.shots else 0.0


@dataclass
class Fired:
    seat: int
    cell: int
    result: Result
    sunk_length: int | None
    won: bool


@dataclass
class Series:
    """Wins across rematches, and whose turn it is to open."""
    wins: list = field(default_factory=lambda: [0, 0])
    played: int = 0


class Match:
    def __init__(self, config: GameConfig, agents, seed: int, first: int = 0,
                 layouts=(None, None)):
        """``agents[i]``: an agent, or None for a person. ``layouts[i]``: player
        i's own fleet (ships placed by a person), or None for a random one."""
        self.config, self.agents = config, list(agents)
        rng = random.Random(f"match:{seed}")
        self.envs = [BattleshipEnv(config), BattleshipEnv(config)]
        self.obs = []
        for i in (0, 1):
            own = layouts[1 - i]                 # board i holds the other player's fleet
            if own is not None:
                self.obs.append(self.envs[i].reset(layout=own))
                rng.getrandbits(64)
            else:
                self.obs.append(self.envs[i].reset(seed=rng.getrandbits(64)))
        for agent in self.agents:
            if agent is not None:
                agent.new_game(config, random.Random(rng.getrandbits(64)))
        self.first = self.turn = first
        self.winner: int | None = None
        self.tally = [Tally(), Tally()]
        self.last: list[int | None] = [None, None]

    @property
    def done(self) -> bool:
        return self.winner is not None

    def human(self, seat: int) -> bool:
        return self.agents[seat] is None

    def legal(self, seat: int, cell: int) -> bool:
        return cell in self.envs[seat].legal_actions()

    def choose(self, seat: int) -> int:
        """The agent's next target (it does not fire yet)."""
        return self.agents[seat].select_shot(self.obs[seat])

    def fire(self, seat: int, cell: int) -> Fired | None:
        if self.done or seat != self.turn or not self.legal(seat, cell):
            return None
        before = self.obs[seat]
        result = self.envs[seat].step(cell)
        if self.agents[seat] is not None:
            self.agents[seat].observe(before, cell, result)
        self.obs[seat] = result.observation
        self.last[seat] = cell
        shot, tally = result.shot, self.tally[seat]
        tally.shots += 1
        if shot.result is not Result.MISS:
            tally.hits += 1
            tally.streak += 1
            tally.best_streak = max(tally.best_streak, tally.streak)
        else:
            tally.streak = 0
        if shot.result is Result.SUNK:
            tally.sunk += 1
        if result.done:
            self.winner = seat
            for agent, env, obs in zip(self.agents, self.envs, self.obs):
                if agent is not None:
                    agent.end_game(GameRecord(self.config, env._layout, obs.history, ()))
        else:
            self.turn = 1 - seat
        return Fired(seat, cell, shot.result, shot.sunk_length, result.done)

    def afloat(self, seat: int) -> int:
        """Ships of player ``seat``'s own fleet still afloat."""
        return len(self.obs[1 - seat].remaining_ship_lengths)
