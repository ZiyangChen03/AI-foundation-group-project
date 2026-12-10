"""What an agent believes before each shot, for the AI Lab screen.

No drawing here: ``Study`` plays one agent on one hidden board and, before
every shot, reads four views of the position:

    p  heat map    the agent's own P(ship) per square if it keeps a belief
                   (probability density: its scores relative to the best);
                   for agents without one, on 4 x 4, the exact odds given the
                   shots so far, which the Study tracks itself
    v  learned     what a learned agent expects: -Q(s, a). Every learned agent
                   here gets reward -1 per shot with no discount, so -Q is its
                   own estimate of the shots still needed if it fires there
                   (DQN networks and both Q-tables)
    q  Q*          the exact expected shots still needed if it fires there now
                   and plays optimally afterwards (4 x 4, any agent)
    i  info gain   bits of uncertainty about the layout the shot removes on
                   average: log2(layouts now) - E[log2(layouts left)] (4 x 4)

Learned and Q* are in the same unit, so the screen can put what a network
learned next to the true value. The exact numbers come from the planner in
``battleship/planning.py``; reading any view never changes what the agent does.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import log2

from . import planning
from .agents import BeliefAgent, ProbabilityDensityAgent
from .agents.belief import _exact_is_practical
from .belief import Belief, observed_outcome
from .config import GameConfig
from .env import BattleshipEnv, CellState, Result

VIEWS = ("p", "v", "q", "i")
LOWER_IS_BETTER = ("v", "q")


@dataclass
class Shot:
    cell: int
    result: Result
    sunk_length: int | None
    number: int


def learned_kind(agent) -> str | None:
    """"network" or "table" for agents whose Q-values can be read, else None."""
    if hasattr(agent, "q_values") and hasattr(agent, "model"):
        return "network"
    if isinstance(getattr(agent, "q", None), dict) and (
            hasattr(agent, "state") or hasattr(agent, "best_actions")):
        return "table"
    return None


class Study:
    def __init__(self, config: GameConfig, agent, seed: int = 0):
        self.config, self.agent = config, agent
        self.env = BattleshipEnv(config)
        self.exact = _exact_is_practical(config)
        if self.exact:                       # a table saved by an earlier launch skips the solve
            planning.load_solved(config)
        self.saved_size = planning.solved_size(config) if self.exact else 0
        self.learned_kind = learned_kind(agent)
        self.view = "v" if self.learned_kind else "p"
        self.new_game(seed)

    # --- what it can show ------------------------------------------------------

    @property
    def can_plan(self) -> bool:
        """Q* and info gain need the exact belief, practical on 4 x 4 only."""
        return self.exact

    @property
    def own_belief(self) -> bool:
        """True when the heat map is the agent's own (not the Study's exact odds)."""
        return self.kind in ("P(ship)", "score / best")

    @property
    def needs_solve(self) -> bool:
        """True when the next read will solve the belief MDP (seconds, once)."""
        if not self.exact:
            return False
        solving = getattr(self.agent, "planner", "greedy") in ("optimal", "rollout") \
            or self.view in ("q", "i")
        return solving and not planning.solved_size(self.config)

    @property
    def solved(self) -> bool:
        return self.exact and planning.solved_size(self.config) > 0

    def views(self) -> tuple[str, ...]:
        out = []
        if self.kind:
            out.append("p")
        if self.learned_kind:
            out.append("v")
        if self.can_plan:
            out += ["q", "i"]
        return tuple(v for v in VIEWS if v in out)

    # --- game flow ---------------------------------------------------------------

    def new_game(self, seed: int) -> None:
        self.seed = seed
        self.observation = self.env.reset(seed=seed)
        self.agent.new_game(self.config, random.Random(f"agent:{seed}"))
        self.belief = Belief.prior(self.config) if self.exact else None
        self.history: list[Shot] = []
        self.plan_next()

    @property
    def done(self) -> bool:
        return self.env.done

    @property
    def layout(self):
        return self.env._layout

    def plan_next(self) -> None:
        self.target = self.heat = self.kind = self.q = self.info = self.learned = None
        if self.env.done:
            return
        self.target = self.agent.select_shot(self.observation)
        self.heat, self.kind = self.read_belief()
        self.learned = self.read_learned()
        # Q* is also read in the other views once the table is solved, for the verdict.
        if self.view in ("q", "i") or self.solved:
            self.q = self.read_q()
        if self.view == "i":
            self.info = self.read_info()

    def step(self) -> Shot | None:
        if self.env.done:
            return None
        before = self.observation
        result = self.env.step(self.target)
        self.agent.observe(before, self.target, result)
        if self.belief is not None:
            self.belief = self.belief.update(self.target, observed_outcome(before, result.observation))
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
        if not self.done:
            if view in ("q", "i") and self.q is None:
                self.q = self.read_q()
            self.info = self.read_info() if view == "i" else None

    # --- reading the agent ---------------------------------------------------------

    def read_belief(self):
        belief = getattr(self.agent, "belief", None)
        if isinstance(self.agent, BeliefAgent) or isinstance(belief, Belief):
            return belief.occupancy(), "P(ship)"
        if isinstance(self.agent, ProbabilityDensityAgent):
            scores = self.agent.density(self.observation)
            top = max(scores) or 1
            return [s / top for s in scores], "score / best"
        if self.belief is not None:
            return self.belief.occupancy(), "odds"
        return None, None

    def read_learned(self):
        """-Q per legal square: the agent's own estimate of shots still needed."""
        kind = self.learned_kind
        legal = self.observation.legal_actions
        if kind == "network":
            q = self.agent.q_values(self.observation)
            est = {c: -float(q[c]) for c in legal}
            return {"est": est, "seen": True, "known": set(est), "kind": kind}
        if kind == "table" and hasattr(self.agent, "state"):          # board-state Q-table
            row = self.agent.q.get(self.agent.state(self.observation))
            default = -self.agent.default(self.observation)
            est = {c: -row[c] if row and c in row else default for c in legal}
            return {"est": est, "seen": row is not None, "known": set(row or ()), "kind": kind}
        if kind == "table":                                           # belief-state Q-table
            key = self.agent.last[0] if getattr(self.agent, "last", None) else None
            row = self.agent.q.get(key)
            est = {c: -self.agent.value(key, c) for c in legal}
            return {"est": est, "seen": row is not None, "known": set(row or ()), "kind": kind}
        return None

    def _exact_state(self):
        plan = planning.planner(self.config)
        return plan, plan.state(self.belief)

    def read_q(self):
        if not self.can_plan:
            return None
        plan, (layouts, fired) = self._exact_state()
        q = {cell: plan._q(layouts, fired, cell, plan.optimal_value)
             for cell in self.observation.legal_actions}
        unhit = plan.total - (plan._ship_cells(layouts) & fired).bit_count()
        return {"q": q, "unhit": unhit, "best": min(q.values()), "worst": max(q.values())}

    def read_info(self):
        if not self.can_plan:
            return None
        plan, (layouts, fired) = self._exact_state()
        n = layouts.bit_count()
        candidates = plan.hit_counts(layouts, fired)
        bits = {cell: max(0.0, log2(n) - plan.expected_entropy(layouts, fired, cell))
                for cell in candidates}
        picks = plan.info_gain_shots(layouts, fired)
        return {"bits": bits, "n": n, "picks": picks,
                "best": max(bits.values()), "worst": min(bits.values())}

    # --- for the screen ------------------------------------------------------------

    def values(self, view: str | None = None) -> dict[int, float]:
        """A view's number (the current one by default) on every untried square it covers."""
        view = view or self.view
        untried = [c for c in range(self.config.num_cells)
                   if self.observation.board[c] is CellState.UNKNOWN]
        if view == "i":
            return {c: self.info["bits"][c] for c in untried if c in self.info["bits"]} \
                if self.info is not None else {}
        if view == "q":
            return {c: self.q["q"][c] for c in untried} if self.q is not None else {}
        if view == "v":
            return {c: self.learned["est"][c] for c in untried} if self.learned else {}
        if self.heat is not None:
            return {c: self.heat[c] for c in untried if self.heat[c] > 0}
        return {}

    def strengths(self) -> dict[int, float]:
        """0..1 per square: brighter is what the view prefers."""
        values = self.values()
        if not values:
            return {}
        if self.view == "p":
            return dict(values)
        lo, hi = min(values.values()), max(values.values())
        spread = hi - lo
        if self.view in LOWER_IS_BETTER:
            return {c: 1.0 if spread == 0 else (hi - v) / spread for c, v in values.items()}
        return {c: 1.0 if spread == 0 else (v - lo) / spread for c, v in values.items()}

    def ranked(self, most: int = 5) -> list[tuple[int, float]]:
        values = self.values()
        sign = 1 if self.view in LOWER_IS_BETTER else -1
        return sorted(values.items(), key=lambda kv: (sign * kv[1], kv[0]))[:most]

    def others(self) -> dict[str, list[int]]:
        """Where the exact rules would fire now, to compare with the agent."""
        out = {}
        if self.q is not None:
            out["optimal"] = [c for c, v in self.q["q"].items() if v <= self.q["best"] + 1e-9]
        if self.belief is not None:
            heat = self.belief.occupancy()
            legal = self.observation.legal_actions
            best = max(heat[c] for c in legal)
            out["greedy"] = [c for c in legal if heat[c] >= best - 1e-12]
        if self.info is not None:
            out["infogain"] = list(self.info["picks"])
        return out

    def verdict(self) -> tuple[str, float] | None:
        """("optimal", 0) if the agent's shot is among the best, else ("off", extra
        expected shots it costs). None when Q* is not known here."""
        if self.q is None or self.target is None:
            return None
        gap = self.q["q"][self.target] - self.q["best"]
        return ("optimal", 0.0) if gap <= 1e-9 else ("off", gap)

    def finish(self) -> None:
        """Save a planner table this session solved, so the next launch skips the solve."""
        if self.exact and planning.solved_size(self.config) > self.saved_size:
            try:
                planning.save_solved(self.config)
                self.saved_size = planning.solved_size(self.config)
            except OSError:
                pass
