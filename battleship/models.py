"""Every player the game client offers, and where each learned one is saved.

Nothing here trains. Learned agents load the file their training script saved,
so a model is offered only once it has been trained:

    DQN           results/dqn/<board>_<variant>_s<seed>/   scripts/train_dqn.py
    DQN, 2x2      results/windows_4x4/, results/windows_10x10/   see WINDOWS below
    Q-learning    battleship/q_learning/artifacts/rerun_*/  python -m battleship.q_learning train
    belief Q      results/belief_q/seed_<n>.json.gz         scripts/train_belief_q.py
    opponent Q    (only the saved model below)              python -m battleship.opponent_belief_q.train
    10 x 10 Q     results/q_10x10/*.json.gz                 scripts/train_q_10x10.py

Trained 4 x 4 Q-tables are kept in git, in results/q_models/, so everyone can play
them without training: the four raw-board Q-tables and belief Q (each used when you
have none of your own, in the folders above) and opponent belief Q. See
results/q_models/README.md for where they come from.

``choices(config)`` lists them for one board. A choice that cannot play there
says why in ``problem``; the menu shows it greyed out instead of hiding it.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Callable

from .agents import BeliefAgent, HuntTargetAgent, ProbabilityDensityAgent, RandomAgent
from .agents.belief import _exact_is_practical
from .config import MINI, GameConfig

ROOT = Path(__file__).resolve().parents[1]
DQN_DIR = ROOT / "results" / "dqn"
WINDOWS_DIR = ROOT / "results"                     # windows_4x4/ and windows_10x10/
Q_TABLE_DIR = ROOT / "battleship" / "q_learning" / "artifacts"
BELIEF_Q_DIR = ROOT / "results" / "belief_q"
Q_10X10_DIR = ROOT / "results" / "q_10x10"
Q_MODELS_DIR = ROOT / "results" / "q_models"      # trained tables kept in git

# Opponent belief Q against layouts placed uniformly at random, exact over all 264
# (results/q_models/README.md); its own training curve measures the edge opponent.
OPPONENT_Q_UNIFORM = 9.523


@dataclass(frozen=True)
class Choice:
    key: str                     # unique, e.g. "optimal" or "dqn:classic_density_s0"
    name: str                    # what the menu shows
    group: str                   # menu heading
    detail: str = ""             # short facts: size, score, training
    make: Callable[[], object] | None = None   # builds the agent; None = you play
    problem: str = ""            # why it cannot play on this board ("" if it can)
    slow: bool = False           # a large file: loading takes a few seconds
    about: str = ""              # one plain sentence on how it plays
    shots: float | None = None   # average shots to sink the fleet (lower is better)
    shots_note: str = ""         # where that number comes from

    @property
    def human(self) -> bool:
        return self.make is None and not self.problem

    @property
    def available(self) -> bool:
        return not self.problem


def _module(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except ModuleNotFoundError:
        return False


PLAY, HEURISTICS, PLANNERS, Q_LEARNING, DQN = (
    "Play yourself", "Heuristics", "POMDP planners", "Q-learning", "Deep Q-networks")


# Average shots of the fixed players, from the project's own results:
#   4x4: exact over all 264 layouts (scripts/exact_4x4.py, docs/design_belief_pomdp.md)
#        except random, hunt-target and hunt-target + parity (benchmark_mini, 100 games
#        per layout; hunt-target without parity: README, 2,000 games);
#   10x10: the 2,000 test boards of results/dqn/benchmark_classic.md (hunt-target without
#        parity: README baseline table; the particle planners: results/benchmark_10x10.md).
SHOTS = {
    "mini": {"random": (14.17, "100 games per layout"), "hunt-noparity": (10.3, "2,000 games"),
             "hunt": (9.66, "100 games per layout"), "density": (8.909, "exact"),
             "belief": (8.913, "exact"), "optimal": (8.746, "exact, the best possible"),
             "infogain": (8.958, "exact"), "rollout": (8.765, "exact")},
    "classic": {"random": (95.27, "2,000 test boards"), "hunt-noparity": (59.9, "2,000 boards"),
                "hunt": (50.76, "2,000 test boards"), "density": (44.65, "2,000 test boards"),
                "belief": (44.50, "2,000 test boards"), "optimal": (45.88, "200 test boards"),
                "infogain": (46.62, "200 test boards")},
}


def _board_name(config: GameConfig) -> str:
    return "mini" if config.size == MINI.size else "classic"


# --- heuristics and POMDP planners ----------------------------------------------

def _builtin(config: GameConfig) -> list[Choice]:
    exact = _exact_is_practical(config)
    large = _module("battleship.agents.belief_10x10")    # the particle planners
    out = [Choice("you", "You", PLAY, about="You pick every shot. Click a square to fire.")]
    h = HEURISTICS
    out += [Choice("random", "Random", h, make=RandomAgent,
                   about="Fires at any untried square. Every other player should beat it."),
            Choice("hunt-noparity", "Hunt-target", h, make=lambda: HuntTargetAgent(parity=False),
                   about="Fires at random until it hits, then works through the squares around "
                         "the hit."),
            Choice("hunt", "Hunt-target + parity", h, make=lambda: HuntTargetAgent(parity=True),
                   about="Hunt-target that searches only every other square: every ship "
                         "covers one of them."),
            Choice("density", "Probability density", h, make=ProbabilityDensityAgent,
                   about="Counts every way the remaining ships could fit and fires where the "
                         "most of them overlap.")]
    p = PLANNERS
    pool = "every layout" if exact else "1,000 sampled layouts"
    out.append(Choice("belief", "Belief greedy", p, make=BeliefAgent,
                      about=f"Keeps {pool} that matches the shots so far and fires at the "
                            "square most likely to hold a ship."))
    if exact:
        out += [Choice("optimal", "Optimal (Bellman)", p,
                       make=lambda: BeliefAgent(planner="optimal"),
                       about="Solves the game exactly and fires where the expected number of "
                             "shots left is lowest."),
                Choice("infogain", "Information gain", p,
                       make=lambda: BeliefAgent(planner="infogain"),
                       about="Fires where the answer (hit, miss or sunk) tells it the most about "
                             "where the ships are."),
                Choice("rollout", "Rollout", p, make=lambda: BeliefAgent(planner="rollout"),
                       about="Looks one shot ahead, assuming it plays belief greedy afterwards.")]
    else:
        need = "" if large else "needs PR #27, which is not merged yet"
        out += [Choice("optimal", "Optimal (approximate)", p, make=_large("optimal-approx"),
                       problem=need,
                       about="Estimates the shots left by playing out sampled layouts, since "
                             "the exact solve is too big for 10 × 10."),
                Choice("infogain", "Information gain", p, make=_large("infogain"), problem=need,
                       about="Fires where the answer tells it the most, estimated from sampled "
                             "layouts."),
                Choice("rollout", "Rollout", p, problem="works on 4 × 4 only",
                       about="Looks one shot ahead over every layout, which only fits on 4 × 4.")]
    return out


def _large(planner: str):
    def make():
        from .agents.belief_10x10 import LargeBoardBeliefAgent
        return LargeBoardBeliefAgent(planner)
    return make


# --- Q-learning -------------------------------------------------------------------

def _q_tables(config: GameConfig) -> list[Choice]:
    g = Q_LEARNING
    out = []
    if config == MINI:
        own = [f for f in Q_TABLE_DIR.glob("rerun_*") if (f / "seed_0.json.gz").exists()]
        folders = own or list((Q_MODELS_DIR / "q_table").glob("rerun_*"))   # your training first
        for folder in sorted(folders, key=_budget):
            path = folder / "seed_0.json.gz"
            if path.exists():
                budget = folder.name.removeprefix("rerun_").replace("m", "M")
                out.append(Choice(f"q:{folder.name}", f"Q-table, {budget} games", g,
                                  f"{budget} training games · {_size(path)}", _load_q_table(path),
                                  slow=path.stat().st_size > 10_000_000,
                                  about="Learned by trial and error from the raw board: one "
                                        "value per board and square it has seen.",
                                  shots=_last(folder / "seed_0_curve.csv", "validation_mean"),
                                  shots_note="all 264 layouts"))
        if not out:
            out.append(Choice("q:board", "Q-table", g, "", None,
                              "not trained yet: python -m battleship.q_learning train",
                              about="Learned by trial and error from the raw board."))
        seeds = sorted(BELIEF_Q_DIR.glob("seed_*.json.gz"))      # your own training first
        folder = BELIEF_Q_DIR if seeds else Q_MODELS_DIR / "belief_q"
        path = seeds[0] if seeds else folder / "seed_0.json.gz"
        if path.exists():
            out.append(Choice("q:belief", "Belief-state Q-table", g, _size(path),
                              _load_belief_q(path),
                              about="Q-learning on the set of layouts that still fit, instead "
                                    "of the raw board.",
                              shots=_last(folder / "curve.csv", "exact_shots",
                                          int(path.name.split("_")[1].split(".")[0])),
                              shots_note="exact"))
        else:
            out.append(Choice("q:belief", "Belief-state Q-table", g, "", None,
                              "not trained yet: uv run scripts/train_belief_q.py --seeds 0",
                              about="Q-learning on the set of layouts that still fit."))
        path = Q_MODELS_DIR / "opponent_belief_q" / "seed_0.json.gz"
        if path.exists() and _module("battleship.opponent_belief_q"):
            out.append(Choice("q:opponent", "Opponent belief Q-table", g, _size(path),
                              _load_opponent_q(path),
                              about="Belief Q trained against one player who hides ships "
                                    "near the edges.",
                              shots=OPPONENT_Q_UNIFORM, shots_note="exact, random placements"))
    elif _module("battleship.agents.q_10x10"):
        for key, name, file, cls in (("q:local", "Local Q-table", "local.json.gz", "LocalQAgent"),
                                     ("q:belief-10x10", "Belief Q-table (particles)",
                                      "belief.json.gz", "ParticleBeliefQAgent")):
            path = Q_10X10_DIR / file
            out.append(Choice(key, name, g, f"{_size(path)}" if path.exists() else "",
                              _load_q_10x10(cls, path) if path.exists() else None,
                              "" if path.exists() else
                              "not trained yet: uv run scripts/train_q_10x10.py",
                              about="A Q-table sized for 10 × 10: it looks at a small "
                                    "neighbourhood instead of the whole board."))
    else:
        out.append(Choice("q:10x10", "Q-tables", g, "", None,
                          "4 × 4 only until PR #27 is merged",
                          about="The 10 × 10 Q-tables come with PR #27."))
    return out


def _budget(folder: Path):
    text = folder.name.removeprefix("rerun_").lower()
    scale = {"k": 1_000, "m": 1_000_000}
    try:
        return float(text[:-1]) * scale[text[-1]] if text[-1] in scale else float(text)
    except ValueError:
        return float("inf")


def _last(path: Path, column: str, seed: int | None = None) -> float | None:
    """The value in the last row of a training curve (of one ``seed``, for a curve that
    holds several), or None if there is none."""
    try:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if seed is not None and rows and "seed" in rows[0]:
            rows = [r for r in rows if r["seed"] == str(seed)]
        return float(rows[-1][column]) if rows else None
    except (OSError, KeyError, ValueError):
        return None


def _size(path: Path) -> str:
    mb = path.stat().st_size / 1e6
    return f"{mb:.0f} MB" if mb >= 1 else f"{mb * 1000:.0f} kB"


def _load_q_table(path: Path):
    def make():
        from .q_learning.Q_learning import QLearningAgent
        agent = QLearningAgent.load(path)
        agent.training = False
        return agent
    return make


def _load_belief_q(path: Path):
    def make():
        from .agents.belief_q import BeliefQAgent
        agent = BeliefQAgent.load(str(path))
        agent.training = False                # greedy, no updates
        return agent
    return make


def _load_opponent_q(path: Path):
    def make():
        from .opponent_belief_q import OpponentBeliefQAgent
        agent = OpponentBeliefQAgent.load(str(path))
        agent.training = False                # greedy, no updates
        return agent
    return make


def _load_q_10x10(cls_name: str, path: Path):
    def make():
        from .agents import q_10x10
        return getattr(q_10x10, cls_name).load(path)
    return make


# --- DQN ----------------------------------------------------------------------------

VARIANTS = {"board": "A", "density": "B", "residual": "C", "density-parity": "D", "parity": "E"}
VARIANT_NAMES = {"board": "board only", "density": "density map",
                 "residual": "residual", "density-parity": "density + parity",
                 "parity": "parity map"}


def _dqn(config: GameConfig) -> list[Choice]:
    g = DQN
    board = _board_name(config)
    torch = _module("torch")
    tested = _benchmarked(board)
    out = []
    for folder in sorted(DQN_DIR.glob(f"{board}_*_s*"), key=_dqn_order):
        match = re.fullmatch(rf"{board}_(.+)_s(\d+)", folder.name)
        if not match or match.group(2) != "0":       # seed 0 is the model the reports use;
            continue                                  # other seeds only measure the spread
        rest = match.group(1)
        variant = max((v for v in VARIANTS if rest == v or rest.startswith(v + "_")),
                      key=len, default=None)
        if variant is None:
            continue
        extra = rest[len(variant):].lstrip("_")
        path = folder / _reported_checkpoint(board, variant)
        if not path.exists():
            continue
        name = f"DQN-{VARIANTS[variant]}: {VARIANT_NAMES[variant]}"
        if extra:
            name += f" ({extra.replace('lr', 'lr ')})"
        shots, note = _dqn_shots(board, folder, path, tested)
        out.append(Choice(f"dqn:{folder.name}", name, g, _dqn_detail(folder, path),
                          _load_dqn(path) if torch else None,
                          "" if torch else "needs PyTorch: uv sync --extra dqn",
                          about=VARIANT_ABOUT[variant], shots=shots, shots_note=note))
    out += _windows(board, torch)
    if not out:
        out.append(Choice("dqn", "DQN", g, "", None,
                          f"not trained for this board yet: scripts/train_dqn.py --board {board}",
                          about="A neural network that learns which square to fire at."))
    return out


# The 2x2 window experiments: DQNs with 2x2 windows instead of 3x3, about half the
# weights. Seed 0, like every other DQN in the menu. (folder under results/, checkpoint
# the experiment reports, menu name, one sentence on how it plays)
WINDOWS = {
    "mini": [("windows_4x4/C_s0", "final.pt", "DQN-A: board only (2x2 windows)",
              "DQN-A with four 2 × 2 layers instead of four 3 × 3: about half the weights, "
              "nearly the same play.")],
    "classic": [("windows_10x10/A_2x2x4_lr1e-4_t2000_s0", "best.pt",
                 "DQN-A: board only (2x2 windows, lr 1e-4)",
                 "DQN-A with four 2 × 2 layers and a slower learning rate: half the weights, "
                 "and it beats hunt-target + parity from the board alone."),
                ("windows_10x10/B_2x2x4_s0", "best.pt", "DQN-B: density map (2x2 windows)",
                 "DQN-B with four 2 × 2 layers: half the weights, within a shot of "
                 "probability density.")],
}


def _windows(board: str, torch: bool) -> list[Choice]:
    out = []
    for run, checkpoint, name, about in WINDOWS[board]:
        folder = WINDOWS_DIR / run
        path = folder / checkpoint
        if not path.exists():
            continue
        try:
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            weights = f"{summary['parameters']:,} weights · "
        except (OSError, KeyError, ValueError, TypeError):
            weights = ""
        tested = _tested(folder.parent / f"benchmark_{board}.json")
        shots, note = _dqn_shots(board, folder, path, tested)
        out.append(Choice(f"dqn:{run}", name, DQN, weights + _dqn_detail(folder, path),
                          _load_dqn(path) if torch else None,
                          "" if torch else "needs PyTorch: uv sync --extra dqn",
                          about=about, shots=shots, shots_note=note))
    return out


VARIANT_ABOUT = {
    "board": "A neural network that sees only the board and learned everything else from play.",
    "density": "The board network, also shown the probability-density map as a hint.",
    "residual": "Starts from probability density's choice and learns a correction to it.",
    "density-parity": "Shown both the probability-density map and the parity map as hints.",
    "parity": "The board network, also shown the parity map as a hint.",
}


def _benchmarked(board: str) -> dict[str, float]:
    """Mean shots per run on the test boards, from results/dqn/benchmark_<board>.json."""
    if board != "classic":           # the 4x4 file predates the exact numbers; use summaries
        return {}
    return _tested(DQN_DIR / f"benchmark_{board}.json")


def _tested(path: Path) -> dict[str, float]:
    """Mean shots per run in a benchmark_dqn.py result file, {} if there is none."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        return {row["agent"]: float(row["mean"]) for row in rows}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _dqn_shots(board: str, folder: Path, path: Path, tested: dict) -> tuple[float | None, str]:
    key = f"{folder.name}/{path.stem}"
    if key in tested:
        return tested[key], "2,000 test boards"
    try:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        value = summary["best" if path.stem == "best" else "final"]["eval_mean"]
        return float(value), "exact" if board == "mini" else "500 validation boards"
    except (OSError, KeyError, ValueError, TypeError):
        return None, ""


def _dqn_order(folder: Path):
    """A, B, C, D, E, then other settings of the same variant."""
    rest = folder.name.split("_", 1)[-1]
    for variant, letter in sorted(VARIANTS.items(), key=lambda kv: -len(kv[0])):
        if rest.startswith(variant):
            return letter, len(rest), rest
    return "Z", 0, rest


def _reported_checkpoint(board: str, variant: str) -> str:
    """The checkpoint the results tables use (results/dqn/README.md): on 4x4
    the final one; on 10x10 the best on the validation boards, except the
    residual run, whose best was the untrained network."""
    return "final.pt" if board == "mini" or variant == "residual" else "best.pt"


def _dqn_detail(folder: Path, path: Path) -> str:
    try:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        row = summary["best" if path.stem == "best" else "final"]
        return f"{row['games'] // 1000}k training games · {path.name}"
    except (OSError, KeyError, ValueError, TypeError):
        return path.name


def _load_dqn(path: Path):
    def make():
        from .dqn import DQNAgent
        return DQNAgent.load(str(path))
    return make


# --- all of them ------------------------------------------------------------------------

def choices(config: GameConfig) -> list[Choice]:
    table = SHOTS[_board_name(config)]
    out = []
    for choice in _builtin(config) + _q_tables(config) + _dqn(config):
        if choice.shots is None and choice.key in table and choice.available:
            choice = replace(choice, shots=table[choice.key][0], shots_note=table[choice.key][1])
        out.append(choice)
    return out


def find(config: GameConfig, key: str) -> Choice:
    for choice in choices(config):
        if choice.key == key:
            return choice
    raise KeyError(key)
