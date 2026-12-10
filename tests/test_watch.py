import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window needed

import pygame
import pytest

from battleship import MINI, GameConfig
from battleship.watch import AGENTS, WatchApp, main


def press(app, key):
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=key))
    app.render()


@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_watching_plays_a_full_game(agent):
    app = WatchApp(MINI, agent, seed=3)
    try:
        app.render()
        press(app, pygame.K_h)                       # show hidden ships
        while not app.game.done:
            assert app.target in app.observation.legal_actions
            if app.heat is not None:
                assert all(0 <= p <= 1 + 1e-9 for p in app.heat)
            press(app, pygame.K_SPACE)
        assert app.target is None and "All ships sunk" in app.last
        press(app, pygame.K_SPACE)                   # ignored once the game is over
        press(app, pygame.K_n)                       # next board
        assert app.seed == 4 and app.observation.num_shots == 0
    finally:
        pygame.quit()


def test_heat_is_the_agents_belief():
    app = WatchApp(GameConfig(4, (3, 2), reveal_sunk_cells=False), "belief", seed=0)
    try:
        assert app.kind == "P(ship)"
        assert sum(app.heat) == pytest.approx(5)    # 5 ship cells on an empty board
        assert app.heat[app.target] == max(app.heat)
    finally:
        pygame.quit()


def test_planners_need_the_small_board():
    with pytest.raises(SystemExit):
        main(["--agent", "optimal", "--board", "classic"])


def test_q_view_shows_the_planners_values_and_the_agent_fires_at_the_smallest():
    from battleship.planning import planner
    app = WatchApp(MINI, "optimal", seed=12, show="q")
    try:
        plan = planner(MINI)
        while not app.game.done:
            app.render()
            q = app.q["q"]
            assert set(q) == set(app.observation.legal_actions)
            layouts, fired = plan.state(app.agent.belief)
            assert q[app.target] == pytest.approx(plan.optimal_value(layouts, fired))
            assert q[app.target] == pytest.approx(min(q.values()))
            # Q* = ship cells still unhit + P(miss now) + misses later, with misses later >= 0
            later = q[app.target] - app.q["unhit"] - (1 - app.heat[app.target])
            assert later >= -1e-9
            press(app, pygame.K_SPACE)
        assert app.q is None
    finally:
        pygame.quit()


def test_q_key_switches_views_for_the_greedy_agent():
    app = WatchApp(MINI, "belief", seed=12)
    try:
        assert app.q is None
        press(app, pygame.K_q)
        assert app.show == "q" and app.q is not None
        assert app.q["q"][app.target] >= app.q["best"] - 1e-9     # greedy need not be optimal
        press(app, pygame.K_SPACE)
        assert app.q is not None                                  # stays on for the next shot
        press(app, pygame.K_q)
        assert app.show == "p" and app.q is None
    finally:
        pygame.quit()


def test_q_view_is_only_for_pomdp_agents_on_the_small_board():
    for argv in (["--agent", "density", "--show", "q"],
                 ["--agent", "belief", "--board", "classic", "--show", "q"]):
        with pytest.raises(SystemExit):
            main(argv)
    app = WatchApp(MINI, "density", seed=0)
    try:
        press(app, pygame.K_q)                                     # ignored: no exact belief
        assert app.show == "p" and app.q is None
    finally:
        pygame.quit()


def test_step_mode_fires_one_shot_per_press_or_click_and_stays_paused():
    app = WatchApp(MINI, "belief", seed=5, step_mode=True)
    try:
        assert not app.auto
        press(app, pygame.K_SPACE)
        assert app.observation.num_shots == 1
        cell = next(c for c in app.observation.legal_actions)
        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                            pos=app.cells[cell].center))
        assert app.observation.num_shots == 2              # a click on the board: one shot
        press(app, pygame.K_n)
        assert app.observation.num_shots == 0 and not app.auto   # a new game stays in step mode
        press(app, pygame.K_a)
        assert app.auto                                    # A still plays on by itself
    finally:
        pygame.quit()


def test_clicking_the_board_does_nothing_outside_step_mode():
    app = WatchApp(MINI, "belief", seed=5, auto=False)
    try:
        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                            pos=app.cells[0].center))
        assert app.observation.num_shots == 0
    finally:
        pygame.quit()


def test_show_q_starts_in_step_mode(monkeypatch):
    import battleship.watch as watch
    made = {}

    class Fake:
        def __init__(self, *args, **kwargs):
            made.update(kwargs)

        def run(self, delay):
            pass

    monkeypatch.setattr(watch, "WatchApp", Fake)
    watch.main(["--agent", "optimal", "--show", "q"])
    assert made["step_mode"] is True
    watch.main(["--agent", "optimal", "--show", "q", "--auto"])
    assert made["step_mode"] is False
    watch.main(["--agent", "belief", "--manual"])            # the old flag still works
    assert made["step_mode"] is True
    watch.main(["--agent", "belief"])
    assert made["step_mode"] is False


def test_info_view_shows_the_planners_information_gain_and_the_agent_fires_at_the_most():
    from math import log2
    from battleship.planning import planner
    app = WatchApp(MINI, "infogain", seed=17, show="i", step_mode=True)
    try:
        plan = planner(MINI)
        while not app.game.done:
            app.render()
            layouts, fired = plan.state(app.agent.belief)
            bits = app.info["bits"]
            assert set(bits) == set(plan.hit_counts(layouts, fired))    # squares that could hold a ship
            for cell, b in bits.items():
                expected = log2(layouts.bit_count()) - plan.expected_entropy(layouts, fired, cell)
                assert b == pytest.approx(max(0.0, expected))
            assert app.target in plan.info_gain_shots(layouts, fired)
            assert bits[app.target] == pytest.approx(max(bits.values()))
            assert app.q is not None                                     # Q* shown alongside
            press(app, pygame.K_SPACE)
        assert app.info is None and "All ships sunk" in app.last
    finally:
        pygame.quit()


def test_q_and_i_keys_switch_between_the_three_views():
    app = WatchApp(MINI, "optimal", seed=17, step_mode=True)
    try:
        press(app, pygame.K_i)
        assert app.show == "i" and app.info is not None and app.q is not None
        press(app, pygame.K_q)
        assert app.show == "q" and app.info is None and app.q is not None
        press(app, pygame.K_q)
        assert app.show == "p" and app.q is None and app.info is None
    finally:
        pygame.quit()


def test_info_view_is_only_for_pomdp_agents_on_the_small_board():
    for argv in (["--agent", "density", "--show", "i"],
                 ["--agent", "infogain", "--board", "classic"]):
        with pytest.raises(SystemExit):
            main(argv)


# --- a DQN's own Q on the Q key ---------------------------------------------------

def _dqn(config, seed=0):
    torch = pytest.importorskip("torch")
    from battleship.dqn import DQNAgent, NetConfig, QNet
    torch.manual_seed(seed)
    return DQNAgent(QNet(NetConfig(8, 2)), config)


@pytest.mark.parametrize("board", ["mini", "classic"])
def test_q_key_shows_the_networks_own_q_on_both_boards(board):
    from battleship import CLASSIC
    config = MINI if board == "mini" else CLASSIC
    agent = _dqn(config)
    app = WatchApp(config, "dqn", seed=1, auto=False, agent=agent)
    assert app.can_show_q() and not app.can_show_info()
    press(app, pygame.K_q)
    assert app.show == "q" and app.q["dqn"]
    values = agent.q_values(app.observation)
    for cell, shots in app.q["q"].items():
        assert shots == pytest.approx(-float(values[cell]))       # shown as shots left
    assert app.q["q"][app.target] == app.q["best"]                 # fires at the fewest
    app.render()                                                   # the DQN panel draws
    press(app, pygame.K_i)                                         # no info gain for a DQN
    assert app.show == "q" and app.info is None
    press(app, pygame.K_q)
    assert app.show == "p" and app.q is None


def test_dqn_q_view_follows_every_shot_to_the_end():
    app = WatchApp(MINI, "dqn", seed=2, auto=False, agent=_dqn(MINI))
    press(app, pygame.K_q)
    while not app.game.done:
        before = dict(app.q["q"])
        target = app.target
        app.step()
        if not app.game.done:
            assert target not in app.q["q"] and app.q["q"] != before
    assert app.q is None and app.observation.num_shots <= MINI.num_cells


def test_model_option_watches_a_saved_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from battleship.dqn import NetConfig, QNet
    from battleship.dqn import model as qmodel
    path = tmp_path / "c.pt"
    qmodel.save(path, QNet(NetConfig(8, 4, kernel=2)), MINI)
    seen = {}
    monkeypatch.setattr(WatchApp, "run", lambda self, delay=0: seen.update(app=self))
    main(["--model", str(path), "--show", "q"])
    app = seen["app"]
    assert app.is_dqn() and app.show == "q" and app.step_mode
    assert "2x2" in app.agent_name
    with pytest.raises(SystemExit):
        main(["--model", str(path), "--show", "i"])


# --- the S key: inside the network -------------------------------------------------

@pytest.mark.parametrize("net_options", [dict(), dict(kernel=2), dict(blocks=True, layers=3),
                                         dict(use_density=True, residual=1.0)])
def test_network_trace_rebuilds_q_from_every_layer(net_options):
    torch = pytest.importorskip("torch")
    from battleship.dqn import DQNAgent, NetConfig, QNet
    from battleship.dqn.netview import trace
    torch.manual_seed(0)
    options = {"channels": 8, "layers": 4, **net_options}
    agent = DQNAgent(QNet(NetConfig(**options)), MINI)
    app = WatchApp(MINI, "dqn", seed=4, auto=False, agent=agent)
    app.step(); app.step()
    tr = trace(agent.model, app.observation)
    assert tr.stages[0].title == "Input" and tr.stages[-1].title == "A"
    assert tr.stages[0].maps.shape[0] == agent.model.net.in_planes
    hidden = tr.stages[1:-1]
    assert all(s.maps.shape[0] == 8 and (s.maps >= 0).all() for s in hidden)   # after ReLU
    assert torch.equal(tr.q.flatten(), agent.q_values(app.observation))      # same as the agent
    legal = torch.isfinite(tr.q)
    expected = tr.value + tr.advantage - tr.a_mean
    if tr.residual == 0:
        assert torch.allclose(tr.q[legal], expected[legal], atol=1e-5)          # Q = V + A - mean A


def test_s_key_opens_the_network_and_follows_every_shot():
    agent = _dqn(MINI)
    app = WatchApp(MINI, "dqn", seed=6, auto=False, step_mode=True, agent=agent)
    press(app, pygame.K_s)
    assert app.network and app.net_view is not None
    first = app.net_view.trace.stages[0].maps.clone()
    rect, stage, channel = app.net_view.tiles[12]
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center))
    assert app.net_pick == (stage, channel)
    assert app.observation.num_shots == 0          # a click picks a map; it does not fire
    app.render()
    press(app, pygame.K_SPACE)
    assert app.observation.num_shots == 1
    assert not app.net_view.trace.stages[0].maps.equal(first)   # the input planes changed
    while not app.game.done:
        press(app, pygame.K_SPACE)
    assert app.net_view is not None                 # still drawable after the last shot
    press(app, pygame.K_s)
    assert not app.network and app.net_view is None


def test_s_key_does_nothing_for_agents_without_a_network():
    app = WatchApp(MINI, "belief", seed=0, auto=False)
    press(app, pygame.K_s)
    assert not app.network and app.net_view is None
