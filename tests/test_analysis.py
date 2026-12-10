"""What the AI Lab reads from an agent (battleship/analysis.py)."""

import pytest

from battleship import CLASSIC, MINI, GameConfig
from battleship.agents import BeliefAgent, HuntTargetAgent, ProbabilityDensityAgent, RandomAgent
from battleship.analysis import Study
from battleship.planning import planner


@pytest.mark.parametrize("make", [BeliefAgent, ProbabilityDensityAgent,
                                  lambda: HuntTargetAgent(parity=True), RandomAgent,
                                  lambda: BeliefAgent(planner="optimal")],
                         ids=["belief", "density", "hunt", "random", "optimal"])
def test_a_study_plays_a_full_game(make):
    study = Study(MINI, make(), seed=3)
    while not study.done:
        assert study.target in study.observation.legal_actions
        if study.heat is not None:
            assert all(0 <= p <= 1 + 1e-9 for p in study.heat)
        shot = study.step()
        assert shot.number == len(study.history)
    assert study.target is None and study.step() is None
    study.new_game(4)
    assert study.seed == 4 and study.observation.num_shots == 0 and study.target is not None


def test_heat_is_the_agents_belief():
    study = Study(GameConfig(4, (3, 2), reveal_sunk_cells=False), BeliefAgent(), seed=0)
    assert study.kind == "P(ship)"
    assert sum(study.heat) == pytest.approx(5)          # 5 ship cells on an empty board
    assert study.heat[study.target] == max(study.heat)
    ranked = study.ranked(3)
    assert ranked[0][1] == max(study.values().values())


def test_q_view_holds_the_planners_values_and_optimal_fires_at_the_smallest():
    study = Study(MINI, BeliefAgent(planner="optimal"), seed=12)
    study.set_view("q")
    plan = planner(MINI)
    while not study.done:
        q = study.q["q"]
        assert set(q) == set(study.observation.legal_actions)
        layouts, fired = plan.state(study.agent.belief)
        assert q[study.target] == pytest.approx(plan.optimal_value(layouts, fired))
        assert study.ranked(1)[0][1] == pytest.approx(min(q.values()))
        strengths = study.strengths()
        assert max(strengths.values()) == pytest.approx(1.0)      # brightest = lowest Q*
        study.step()


def test_info_view_holds_the_bits_and_infogain_fires_at_the_most():
    study = Study(MINI, BeliefAgent(planner="infogain"), seed=5)
    study.set_view("i")
    for _ in range(3):
        bits = study.info["bits"]
        assert study.target in study.info["picks"]
        assert bits[study.target] == pytest.approx(study.info["best"])
        assert study.info["n"] >= 1
        study.step()


def test_greedy_is_compared_with_optimal():
    study = Study(MINI, BeliefAgent(), seed=12)
    study.set_view("q")
    others = study.others()
    assert set(others) == {"optimal", "greedy"} and study.target in others["greedy"]


def test_q_and_info_views_work_for_any_agent_on_4x4_but_not_on_10x10():
    small = Study(MINI, ProbabilityDensityAgent(), seed=1)
    small.set_view("q")
    assert small.view == "q" and small.q is not None and small.verdict() is not None
    large = Study(CLASSIC, ProbabilityDensityAgent(), seed=1)
    large.set_view("q")
    assert large.view == "p" and large.q is None and "q" not in large.views()


def test_an_agent_without_a_belief_shows_the_exact_odds_on_4x4():
    study = Study(MINI, RandomAgent(), seed=1)
    assert study.kind == "odds" and not study.own_belief
    assert study.views() == ("p", "q", "i")
    assert sum(study.heat) == pytest.approx(5)
    study.step()
    exact = Study(MINI, BeliefAgent(), seed=1)              # same board, same first shot?
    assert study.belief.occupancy() != exact.belief.occupancy() or study.history


def test_the_verdict_is_optimal_for_the_optimal_planner_and_counts_the_cost_otherwise():
    best = Study(MINI, BeliefAgent(planner="optimal"), seed=3)
    best.set_view("q")
    while not best.done:
        assert best.verdict() == ("optimal", 0.0)
        best.step()
    rand = Study(MINI, RandomAgent(), seed=3)
    rand.set_view("q")
    costs = []
    while not rand.done:
        kind, cost = rand.verdict()
        assert cost >= 0 and (kind == "optimal") == (cost == 0)
        costs.append(cost)
        rand.step()
    assert max(costs) > 0


class _FakeTable:
    """The shape of the board-state Q-table agent, for reading its values."""
    def __init__(self, q):
        self.q, self.inner = q, RandomAgent()

    @staticmethod
    def state(obs):
        return "".join(cell.value for cell in obs.board)

    @staticmethod
    def default(obs):
        return -float(len(obs.legal_actions))

    def new_game(self, config, rng):
        self.inner.new_game(config, rng)

    def select_shot(self, obs):
        row = self.q.get(self.state(obs), {})
        return max(obs.legal_actions, key=lambda c: row.get(c, self.default(obs)))

    def observe(self, *args):
        pass


def test_learned_values_are_minus_q_and_unseen_boards_are_flagged():
    from battleship.env import BattleshipEnv
    start = _FakeTable.state(BattleshipEnv(MINI).reset(seed=0))
    study = Study(MINI, _FakeTable({start: {5: -7.5, 6: -9.0}}), seed=0)
    assert study.learned_kind == "table" and study.view == "v"
    assert study.learned["seen"] and study.learned["est"][5] == 7.5
    assert study.learned["est"][0] == 16                       # never tried: the default
    assert study.ranked(1) == [(5, 7.5)] and study.target == 5
    study.step()
    assert not study.learned["seen"]


def test_a_dqn_shows_its_learned_values():
    pytest.importorskip("torch")
    from battleship import models
    choice = next((c for c in models.choices(MINI) if c.key.startswith("dqn:") and c.available),
                  None)
    if choice is None:
        pytest.skip("no trained 4x4 network on disk")
    study = Study(MINI, choice.make(), seed=2)
    assert study.learned_kind == "network" and study.view == "v"
    est = study.learned["est"]
    assert set(est) == set(study.observation.legal_actions)
    assert study.target == min(est, key=lambda c: (est[c], c))   # it fires at its highest Q
    assert 1 <= est[study.target] <= 16
