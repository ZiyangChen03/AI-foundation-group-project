"""Inside the network (battleship/dqn/netview.py, battleship/game/network.py)."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window needed

import pygame
import pytest

from battleship import MINI
from battleship import theme as t
from battleship.agents import BeliefAgent
from battleship.analysis import Study
from battleship.game import roster
from battleship.game.app import GameApp, Settings
from battleship.game.lab import LabScene
from battleship.game.session import LAB, Session
from battleship.game.title import TitleScene

torch = pytest.importorskip("torch")
from battleship.dqn import DQNAgent, NetConfig, QNet  # noqa: E402
from battleship.dqn.netview import trace  # noqa: E402


@pytest.fixture(autouse=True)
def _quit_pygame():
    yield
    pygame.quit()


def _dqn(**options):
    torch.manual_seed(0)
    return DQNAgent(QNet(NetConfig(**{"channels": 8, "layers": 4, **options})), MINI)


@pytest.mark.parametrize("net_options", [{}, {"use_density": True}, {"kernel": 2},
                                         {"kernel": 2, "blocks": True}],
                         ids=["3x3", "density", "2x2", "blocks"])
def test_network_trace_rebuilds_q_from_every_layer(net_options):
    agent = _dqn(**net_options)
    study = Study(MINI, agent, seed=4)
    study.step(); study.step()
    tr = trace(agent.model, study.observation)
    assert tr.stages[0].title == "Input" and tr.stages[-1].title == "A"
    assert tr.stages[0].maps.shape[0] == agent.model.net.in_planes
    hidden = tr.stages[1:-1]
    assert all(s.maps.shape[0] == 8 and (s.maps >= 0).all() for s in hidden)   # after ReLU
    assert torch.equal(tr.q.flatten(), agent.q_values(study.observation))     # same as the agent
    legal = torch.isfinite(tr.q)
    expected = tr.value + tr.advantage - tr.a_mean
    if tr.residual == 0:
        assert torch.allclose(tr.q[legal], expected[legal], atol=1e-5)         # Q = V + A - mean A


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")


def until(app, condition, limit=4000, dt=.05):
    for _ in range(limit):
        if condition():
            return
        app.frame([], dt)
    raise AssertionError("the game never got there")


def _lab(agent):
    app = GameApp(Settings(sound=False, speed="fast"), sound=False)
    app.running = True
    session = Session(mode=LAB, board="mini", picks=[roster.find("mini", "random"), None])
    lab = LabScene(app, session, seed=6, agent=agent)
    app.stack = [TitleScene(app, skip_intro=True), lab]
    until(app, lambda: lab.study is not None and lab.busy is None)
    return app, lab


def test_s_opens_the_network_which_follows_every_shot_and_s_closes_it():
    from battleship.game.network import NetworkScene
    app, lab = _lab(_dqn())
    app.frame([key(pygame.K_s)], .05)
    until(app, lambda: app.fade is None)
    scene = app.top
    assert isinstance(scene, NetworkScene) and scene.view is not None
    first = scene.view.trace.stages[0].maps.clone()
    rect, stage, channel = scene.view.tiles[12]
    app.frame([pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=rect.center, button=1)], .05)
    assert scene.pick == (stage, channel)
    assert lab.study.observation.num_shots == 0            # a click picks a map; it does not fire
    app.frame([key(pygame.K_SPACE)], .05)
    until(app, lambda: lab.busy is None and lab.study.observation.num_shots == 1)
    app.frame([], .05)
    assert not scene.view.trace.stages[0].maps.equal(first)   # the input planes changed
    while not lab.study.done:
        app.frame([key(pygame.K_SPACE)], .05)
        until(app, lambda: lab.busy is None)
    app.frame([], .05)
    assert scene.view.trace.stages[0].maps.shape[0] == lab.study.agent.model.net.in_planes
    app.frame([key(pygame.K_s)], .05)
    until(app, lambda: app.fade is None)
    assert app.top is lab


def test_s_does_nothing_for_agents_without_a_network():
    app, lab = _lab(BeliefAgent())
    app.frame([key(pygame.K_s)], .05)
    until(app, lambda: app.fade is None)
    assert app.top is lab


def test_the_network_draws_on_a_high_resolution_canvas():
    """On a 1.5x screen the game draws on a gfx.Surface, not a pygame.Surface."""
    from battleship.game import gfx
    from battleship.game.network import NetworkScene
    app, lab = _lab(_dqn(kernel=2))
    scene = NetworkScene(app, lab)
    gfx.use(1.5)
    try:
        canvas = gfx.wrap(pygame.Surface((1440, 1080)), 1.5)
        scene.hover = scene.view.tiles[12][1:]
        scene.draw(canvas)
        rect = scene.view.tiles[12][0]                             # hovered: ringed in accent
        ring = canvas.raw.get_at((gfx.px(rect.x - 2, 1.5), gfx.px(rect.centery, 1.5)))
        assert ring[:3] == pygame.Color(t.ACCENT)[:3]
    finally:
        gfx.use(1.0)
