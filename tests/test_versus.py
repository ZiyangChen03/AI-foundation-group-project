import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window needed

import pygame
import pytest

from battleship import CLASSIC, MINI
from battleship.agents import HuntTargetAgent, ProbabilityDensityAgent, RandomAgent
from battleship.versus import VersusApp


@pytest.fixture(autouse=True)
def _quit_pygame():
    yield
    pygame.quit()


def finish(app):
    while not app.done:
        app.step()
        app.render()


def test_two_agents_alternate_until_one_sinks_the_fleet():
    app = VersusApp(MINI, ["density", "random"], [ProbabilityDensityAgent(), RandomAgent()])
    shots = []
    while not app.done:
        turn = app.turn
        app.step()
        shots.append(turn)
    assert shots[0] == app.first == 0
    assert all(a != b for a, b in zip(shots, shots[1:]))           # strictly alternating
    w = app.winner
    assert not app.obs[w].remaining_ship_lengths and app.obs[1 - w].remaining_ship_lengths
    assert app.wins[w] == 1 and sum(app.wins) == 1
    app.step()                                                      # nothing after the end
    assert len(shots) == sum(o.num_shots for o in app.obs)


def test_next_match_alternates_the_first_player_and_keeps_the_score():
    app = VersusApp(MINI, ["a", "b"], [HuntTargetAgent(), HuntTargetAgent()])
    firsts = []
    for _ in range(4):
        firsts.append(app.first)
        finish(app)
        app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
    assert firsts == [0, 1, 0, 1] and sum(app.wins) == 4
    assert app.obs[0].num_shots == 0 and app.match == 4


def test_a_person_fires_by_clicking_only_their_own_board_on_their_turn():
    app = VersusApp(MINI, ["You", "density"], [None, ProbabilityDensityAgent()])
    assert app.turn == 0
    app.step()                                                      # agents never move for you
    assert app.obs[0].num_shots == 0
    cell = 5
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                        pos=app.cells[1][cell].center))  # the other board
    assert app.obs[0].num_shots == 0 and app.obs[1].num_shots == 0
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                        pos=app.cells[0][cell].center))
    assert app.obs[0].num_shots == 1 and app.turn == 1
    app.step()                                                      # the agent answers
    assert app.obs[1].num_shots == 1 and app.turn == 0
    app.render()


def test_one_agent_cannot_sit_in_both_seats():
    agent = RandomAgent()
    with pytest.raises(ValueError):
        VersusApp(MINI, ["a", "b"], [agent, agent])


def test_menu_key_leaves_for_the_menu_and_10x10_plays():
    app = VersusApp(CLASSIC, ["density", "hunt"], [ProbabilityDensityAgent(), HuntTargetAgent()])
    finish(app)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m))
    assert app.run() is True
