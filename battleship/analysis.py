"""What an agent believes before each shot, for the AI Lab screen.

No drawing here: ``Study`` plays one agent on one hidden board and, before
every shot, reads what the agent thinks:

    P(ship)     the belief agents' chance that each square holds a ship
                (probability density shows its scores relative to the best)
    Q*          expected shots still needed if it fires there now and plays
                optimally afterwards (POMDP agents on 4 x 4 only)
    info gain   bits of uncertainty about the layout that the shot removes on
                average: log2(layouts now) - E[log2(layouts left)]

The Q* and information-gain numbers come from the exact planner in
``battleship/planning.py``; reading them never changes what the agent does.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import log2

from . import planning
from .agents import BeliefAgent, ProbabilityDensityAgent
from .agents.belief import _exact_is_practical
from .belief import Belief
from .config import GameConfig
from .env import BattleshipEnv, CellState, Result

VIEWS = ("p", "q", "i")


@dataclass
class Shot:
    cell: int
    result: Result
    sunk_length: int | None
    number: int


class Study:
    def __init__(self, config: GameConfig, agent, seed: int = 0):
        self.config, self.agent = config, agent
        self.env = BattleshipEnv(config)
        self.exact = _exact_is_practical(config)
        if self.exact:                       # a table saved by an earlier launch skips the solve
            planning.load_solved(config)
        self.saved_size = planning.solved_size(config) if self.exact else 0
        self.view = "p"
        self.new_game(seed)

    # --- what it can show ------------------------------------------------------

    @property
    def can_plan(self) -> bool:
        """Q* and info gain need the exact belief, which the POMDP agents keep on 4 x 4."""
        return isinstance(self.agent, BeliefAgent) and isinstance(self.agent.belief, Belief)

    @property
    def needs_solve(self) -> bool:
        """True when the next read will solve the belief MDP (seconds, once)."""
        if not self.exact:
            return False
        solving = getattr(self.agent, "planner", "greedy") in ("optimal", "rollout") or self.view != "p"
        return solving and not planning.solved_size(self.config)

    def views(self) -> tuple[str, ...]:
        if self.can_plan:
            return VIEWS
        return ("p",) if self.kind else ()

    # --- game flow ---------------------------------------------------------------

    def new_game(self, seed: int) -> None:
        self.seed = seed
        self.observation = self.env.reset(seed=seed)
        self.agent.new_game(self.config, random.Random(f"agent:{seed}"))
        self.history: list[Shot] = []
        self.plan_next()

    @property
    def done(self) -> bool:
        return self.env.done

    @property
    def layout(self):
        return self.env._layout

    def plan_next(self) -> None:
        self.target = self.heat = self.kind = self.q = self.info = None
        if self.env.done:
            return
        self.target = self.agent.select_shot(self.observation)
        self.heat, self.kind = self.read_belief()
        if self.view in ("q", "i"):
            self.q = self.read_q()
        if self.view == "i":
            self.info = self.read_info()

    def step(self) -> Shot | None:
        if self.env.done:
            return None
        before = self.observation
        result = self.env.step(self.target)
        self.agent.observe(before, self.target, result)
        self.observation = result.observation
        shot = Shot(result.shot.cell, result.shot.result, result.shot.sunk_length,
                    self.observation.num_shots)
        self.history.append(shot)
        self.plan_next()
        return shot

    def set_view(self, view: str) -> None:
        if view not in self.views():
            return
        self.view = view
        self.q = self.read_q() if view in ("q", "i") and not self.done else None
        self.info = self.read_info() if view == "i" and not self.done else None

    # --- reading the agent ---------------------------------------------------------

    def read_belief(self):
        if isinstance(self.agent, BeliefAgent):
            return self.agent.belief.occupancy(), "P(ship)"
        if isinstance(self.agent, ProbabilityDensityAgent):
            scores = self.agent.density(self.observation)
            top = max(scores) or 1
            return [s / top for s in scores], "score / best"
        return None, None

    def read_q(self):
        if not self.can_plan:
            return None
        plan = planning.planner(self.config)
        layouts, fired = plan.state(self.agent.belief)
        q = {cell: plan._q(layouts, fired, cell, plan.optimal_value)
             for cell in self.observation.legal_actions}
        unhit = plan.total - (plan._ship_cells(layouts) & fired).bit_count()
        return {"q": q, "unhit": unhit, "best": min(q.values()), "worst": max(q.values())}

    def read_info(self):
        if not self.can_plan:
            return None
        plan = planning.planner(self.config)
        layouts, fired = plan.state(self.agent.belief)
        n = layouts.bit_count()
        candidates = plan.hit_counts(layouts, fired)
        bits = {cell: max(0.0, log2(n) - plan.expected_entropy(layouts, fired, cell))
                for cell in candidates}
        picks = plan.info_gain_shots(layouts, fired)
        return {"bits": bits, "n": n, "picks": picks,
                "best": max(bits.values()), "worst": min(bits.values())}

    # --- for the screen ------------------------------------------------------------

    def values(self) -> dict[int, float]:
        """The current view's number on every untried square it covers."""
        untried = [c for c in range(self.config.num_cells)
                   if self.observation.board[c] is CellState.UNKNOWN]
        if self.view == "i" and self.info is not None:
            return {c: self.info["bits"][c] for c in untried if c in self.info["bits"]}
        if self.view == "q" and self.q is not None:
            return {c: self.q["q"][c] for c in untried}
        if self.heat is not None:
            return {c: self.heat[c] for c in untried if self.heat[c] > 0}
        return {}

    def strengths(self) -> dict[int, float]:
        """0..1 per square: brighter is what the view prefers."""
        values = self.values()
        if not values:
            return {}
        if self.view == "p" or (self.view == "q" and self.q is None) or (
                self.view == "i" and self.info is None):
            return dict(values)
        lo, hi = min(values.values()), max(values.values())
        spread = hi - lo
        if self.view == "q":                 # lower Q* is better
            return {c: 1.0 if spread == 0 else (hi - v) / spread for c, v in values.items()}
        return {c: 1.0 if spread == 0 else (v - lo) / spread for c, v in values.items()}

    def ranked(self, most: int = 5) -> list[tuple[int, float]]:
        values = self.values()
        reverse = self.view != "q"
        return sorted(values.items(), key=lambda kv: (-kv[1] if reverse else kv[1], kv[0]))[:most]

    def others(self) -> dict[str, list[int]]:
        """Where the other exact rules would fire now, to compare with the agent."""
        out = {}
        if self.q is not None:
            out["optimal"] = [c for c, v in self.q["q"].items() if v <= self.q["best"] + 1e-9]
        if self.heat is not None and self.can_plan:
            legal = self.observation.legal_actions
            best = max(self.heat[c] for c in legal)
            out["greedy"] = [c for c in legal if self.heat[c] >= best - 1e-12]
        if self.info is not None:
            out["infogain"] = list(self.info["picks"])
        return out

    def finish(self) -> None:
        """Save a planner table this session solved, so the next launch skips the solve."""
        if self.exact and planning.solved_size(self.config) > self.saved_size:
            try:
                planning.save_solved(self.config)
                self.saved_size = planning.solved_size(self.config)
            except OSError:
                pass
