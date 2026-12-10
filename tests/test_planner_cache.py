import gzip
import os
import pickle

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window needed

import pygame
import pytest

from battleship import MINI, planning
from battleship.analysis import Study
from battleship.agents import BeliefAgent


@pytest.fixture(autouse=True)
def _quit_pygame():
    yield
    pygame.quit()


def test_solved_planner_round_trips_through_the_cache(tmp_path):
    plan = planning.planner(MINI)
    value = plan.optimal_value(plan.everything, 0)
    saved = dict(plan._optimal)
    path = planning.save_solved(MINI, tmp_path)
    plan._optimal.clear()
    try:
        assert planning.load_solved(MINI, tmp_path)
        assert plan._optimal == saved and plan.optimal_value(plan.everything, 0) == value
    finally:
        plan._optimal.update(saved)
    assert path.exists() and not path.with_suffix(".tmp").exists()


def test_an_unusable_cache_file_is_ignored(tmp_path):
    assert not planning.load_solved(MINI, tmp_path)                 # missing
    path = planning._cache_path(MINI, tmp_path)
    path.write_bytes(b"not gzip")
    assert not planning.load_solved(MINI, tmp_path)                 # corrupt
    with gzip.open(path, "wb") as f:
        pickle.dump({"version": planning._CACHE_VERSION, "fingerprint": "other layouts",
                     "optimal": {(0, 0): -1.0}, "greedy": {}}, f)
    assert not planning.load_solved(MINI, tmp_path)                 # other layouts
    assert (0, 0) not in planning.planner(MINI)._optimal


def test_the_lab_saves_the_solve_and_the_next_launch_reads_it(tmp_path, monkeypatch):
    monkeypatch.setattr(planning, "CACHE_DIR", tmp_path)
    plan = planning.planner(MINI)
    plan.optimal_value(plan.everything, 0)                 # solved (in memory) already
    saved = (dict(plan._optimal), dict(plan._greedy))
    try:
        first = Study(MINI, BeliefAgent(planner="optimal"), seed=17)
        target = first.target
        first.saved_size = 0                               # as if this session solved it
        first.finish()
        assert planning._cache_path(MINI).exists()
        plan._optimal.clear()
        plan._greedy.clear()
        second = Study(MINI, BeliefAgent(planner="optimal"), seed=17)   # reads the file
        assert second.saved_size == len(saved[0]) + len(saved[1])
        assert second.target == target
    finally:
        plan._optimal.update(saved[0])
        plan._greedy.update(saved[1])
