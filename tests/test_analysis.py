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


@pytest.mark.parametrize("config, make", [(MINI, ProbabilityDensityAgent),
                                          (MINI, RandomAgent), (CLASSIC, ProbabilityDensityAgent)],
                         ids=["density 4x4", "random", "density 10x10"])
def test_q_and_info_views_are_only_for_pomdp_agents_on_the_small_board(config, make):
    study = Study(config, make(), seed=1)
    study.set_view("q")
    assert study.view == "p" and study.q is None
    assert "q" not in study.views()


def test_an_agent_without_a_belief_offers_no_views():
    study = Study(MINI, RandomAgent(), seed=1)
    assert study.views() == () and study.values() == {} and study.strengths() == {}
