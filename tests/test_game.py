"""The game client, driven headless: every screen, from the title to the results."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window needed
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from battleship import CLASSIC, MINI
from battleship.agents import ProbabilityDensityAgent, RandomAgent
from battleship.game import roster
from battleship.game.app import GameApp, Loader, Settings
from battleship.game.battle import BattleScene, SoloScene
from battleship.game.lab import LabScene
from battleship.game.match import Match
from battleship.game.menus import PauseScene, SettingsScene
from battleship.game.placement import PlacementScene
from battleship.game.results import ResultsScene, SoloResults
from battleship.game.select import PlayerSelectScene, WatersScene
from battleship.game.session import AI_VS_AI, LAB, VERSUS, Session
from battleship.game.splash import VersusSplash
from battleship.game.title import TitleScene


@pytest.fixture(autouse=True)
def _quit_pygame():
    yield
    pygame.quit()


@pytest.fixture
def app():
    game = GameApp(Settings(sound=False, speed="fast"), sound=False)
    game.running = True
    return game


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")


def click(pos, button=1):
    return [pygame.event.Event(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0)),
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)]


def run(app, seconds=.0, events=(), dt=.05):
    """Run frames: the events go in the first one; waits for any fade to finish."""
    app.frame(list(events), dt)
    for _ in range(int(seconds / dt)):
        app.frame([], dt)
    while app.fade is not None:
        app.frame([], dt)


def until(app, condition, limit=4000, dt=.05):
    for _ in range(limit):
        if condition():
            return
        app.frame([], dt)
    raise AssertionError("the game never got there")


def start(app, scene):
    app.stack = [scene]
    scene.enter()


# --- title -----------------------------------------------------------------------------

def test_the_intro_gives_way_to_the_menu_and_esc_on_the_press_screen_quits(app):
    title = TitleScene(app)
    start(app, title)
    run(app, .3, [key(pygame.K_x)])                     # any key skips the intro
    assert title.state in ("intro", "press") and title.t >= 2.0
    run(app, .1, [key(pygame.K_RETURN)])
    assert title.state == "menu"
    run(app, .1, [key(pygame.K_ESCAPE)])                # back to "press enter"
    assert title.state == "press"
    run(app, .1, [key(pygame.K_ESCAPE)])
    assert not app.running


def test_menu_arrows_reach_every_mode_settings_and_quit(app):
    title = TitleScene(app, skip_intro=True)
    start(app, title)
    seen = {title.focus}
    for _ in range(6):
        run(app, 0, [key(pygame.K_DOWN)])
        seen.add(title.focus)
    assert seen == {0, 1, 2, 3, 4, 5, 6} and title.focus == 6
    run(app, 0, [key(pygame.K_UP)])
    run(app, 0, [key(pygame.K_DOWN)])
    run(app, 0, [key(pygame.K_RETURN)])                 # Quit
    assert not app.running


def test_settings_change_and_go_back(app):
    title = TitleScene(app, skip_intro=True)
    start(app, title)
    title.focus = 5
    run(app, 0, [key(pygame.K_RETURN)])
    assert isinstance(app.top, SettingsScene)
    run(app, 0, [key(pygame.K_RETURN)])                 # sound off -> on
    assert app.settings.sound is True
    run(app, 0, [key(pygame.K_DOWN)])
    run(app, 0, [key(pygame.K_RETURN)])                 # music off
    assert app.settings.music is False and app.settings.sound is True
    run(app, 0, [key(pygame.K_DOWN)])
    run(app, 0, [key(pygame.K_LEFT)])                   # fast -> normal
    assert app.settings.speed == "normal"
    run(app, 0, [key(pygame.K_ESCAPE)])
    assert app.top is title


def test_settings_file_round_trip_and_bad_files_are_ignored(tmp_path):
    path = tmp_path / "settings.json"
    Settings(sound=False, music=False, speed="slow", board="classic").save(path)
    assert Settings.load(path) == Settings(sound=False, music=False, speed="slow", board="classic")
    path.write_text("{not json", encoding="utf-8")
    assert Settings.load(path) == Settings()
    path.write_text('{"speed": "warp", "board": 3}', encoding="utf-8")
    assert Settings.load(path) == Settings()


# --- choosing ----------------------------------------------------------------------------

def open_select(app, mode, board="mini"):
    title = TitleScene(app, skip_intro=True)
    start(app, title)
    title.focus = {VERSUS: 0, AI_VS_AI: 1, LAB: 3}[mode]
    run(app, 0, [key(pygame.K_RETURN)])
    assert isinstance(app.top, WatersScene)
    run(app, 0, [key(pygame.K_RIGHT if board == "classic" else pygame.K_LEFT)])
    run(app, 0, [key(pygame.K_RETURN)])
    assert isinstance(app.top, PlayerSelectScene)
    return app.top


def move_to(select, seat, key_):
    select.cursor[seat] = select.index_of(key_)


def test_versus_select_has_you_in_seat_one_and_locks_an_opponent(app):
    select = open_select(app, VERSUS)
    assert select.locked[0].human and select.active == 1
    move_to(select, 1, "density")
    run(app, 0, [key(pygame.K_RETURN)])
    assert select.ready and select.locked[1].key == "density"
    run(app, 0, [key(pygame.K_ESCAPE)])                 # unlock again
    assert not select.ready and 0 in select.locked


@pytest.mark.parametrize("mode", [LAB, AI_VS_AI])
def test_a_crowded_family_wraps_instead_of_running_under_the_side_panel(app, monkeypatch, mode):
    from dataclasses import replace

    from battleship.game import widgets as w

    real = roster.players("mini")
    table = next(f for f in real if f.family == "table")
    extra = tuple(replace(table, choice=replace(table.choice, key=f"{table.key}-{n}"))
                  for n in range(7))                       # eight Q-tables: two lines
    monkeypatch.setattr(roster, "players", lambda board: real + extra)
    select = PlayerSelectScene(app, Session(mode=mode, board="mini"))
    rects = [rect for _f, rect, _row in select.cards]
    panel = w.W - 30 - select.PANEL_W
    assert all(r.right < panel and r.bottom <= select.GRID_BOTTOM for r in rects)
    assert not any(a.colliderect(b) for i, a in enumerate(rects) for b in rects[i + 1:])
    seen = set()
    for _ in rects:                                        # right walks every card in turn
        select.move(0, "right")
        seen.add(select.cursor[0])
    assert seen == set(range(len(rects)))
    lines = set()
    for _ in range(12):                                    # down visits every line, then wraps
        select.move(0, "down")
        lines.add(select.cards[select.cursor[0]][1].y)
    assert lines == {r.y for r in rects}


def test_locked_players_and_a_duplicate_pick_are_refused(app):
    select = open_select(app, AI_VS_AI, "classic")
    move_to(select, 0, "rollout")                       # 4 x 4 only
    run(app, 0, [key(pygame.K_RETURN)])
    assert 0 not in select.locked and "locked" in select.denied_why
    move_to(select, 0, "density")
    run(app, 0, [key(pygame.K_RETURN)])
    move_to(select, 1, "density")
    run(app, 0, [key(pygame.K_RETURN)])
    assert 1 not in select.locked and "Player 1" in select.denied_why
    move_to(select, 1, "hunt")
    run(app, 0, [key(pygame.K_RETURN)])
    assert select.ready


def test_cursor_moves_by_rows_and_mouse_hover_and_click_lock(app):
    select = open_select(app, AI_VS_AI)
    move_to(select, 0, "random")
    run(app, 0, [key(pygame.K_DOWN)])
    assert select.hovered(0).family == "planner"
    run(app, 0, [key(pygame.K_LEFT)])                   # wraps to the end of the row above
    assert select.hovered(0).key == "density"
    rect = next(r for f, r, _ in select.cards if f.key == "hunt")
    run(app, 0, click(rect.center))
    assert select.locked[0].key == "hunt"


# --- placement ---------------------------------------------------------------------------

def test_placement_places_rotates_refuses_overlaps_and_picks_ships_up(app):
    session = Session(mode=VERSUS, board="mini", picks=[roster.find("mini", "you"),
                                                        roster.find("mini", "density")])
    place = PlacementScene(app, session)
    start(app, place)
    place.anchor = 0
    run(app, 0, [key(pygame.K_RETURN)])                 # the 3-ship along row 1
    assert place.placed[0] == frozenset({0, 1, 2})
    place.anchor = 1
    run(app, 0, [key(pygame.K_r)])                      # vertical 2-ship onto B1: overlaps
    run(app, 0, [key(pygame.K_RETURN)])
    assert place.placed[1] is None
    place.anchor = 4
    run(app, 0, [key(pygame.K_RETURN)])                 # A2-A3
    assert place.placed[1] == frozenset({4, 8}) and place.complete
    run(app, 0, click(place.art.cells[1].center))       # pick the 3-ship up again
    assert not place.complete and place.current is not None
    run(app, 0, [key(pygame.K_x)])                      # random fleet
    assert place.complete
    run(app, 0, [key(pygame.K_RETURN)])                 # ready
    assert isinstance(app.top, VersusSplash) and session.layout is not None


# --- matches -----------------------------------------------------------------------------

def test_a_match_alternates_turns_and_puts_your_fleet_where_the_ai_fires():
    from battleship.layout import layout_from_cells
    mine = layout_from_cells(MINI, [[0, 1, 2], [12, 13]])
    match = Match(MINI, [None, RandomAgent()], seed=1, first=0, layouts=(mine, None))
    assert match.envs[1]._layout == mine                # board 1 holds your fleet
    assert match.fire(1, 5) is None                     # not their turn
    assert match.fire(0, 5) is not None and match.turn == 1
    assert match.fire(0, 6) is None                     # not yours any more
    while not match.done:
        seat = match.turn
        cell = match.choose(seat) if seat == 1 else match.envs[0].legal_actions()[0]
        match.fire(seat, cell)
    winner = match.tally[match.winner]
    assert winner.hits == sum(MINI.fleet) and match.afloat(1 - match.winner) == 0


def test_you_vs_ai_plays_from_the_vs_screen_to_the_results_and_a_rematch(app):
    title = TitleScene(app, skip_intro=True)
    session = Session(mode=VERSUS, board="mini",
                      picks=[roster.find("mini", "you"), roster.find("mini", "density")])
    title.session = session
    place = PlacementScene(app, session)
    app.stack = [title, place]
    run(app, 0, [key(pygame.K_x)])
    run(app, 0, [key(pygame.K_RETURN)])
    splash = app.top
    assert isinstance(splash, VersusSplash)
    until(app, lambda: isinstance(app.top, BattleScene) and app.fade is None)
    battle = app.top
    assert battle.first == 0 and battle.match.envs[1]._layout == session.layout
    until(app, lambda: battle.phase == "turn")
    while not battle.match.done:
        m = battle.match
        if battle.phase == "turn" and m.human(m.turn):
            cell = m.envs[0].legal_actions()[0]
            run(app, 0, click(battle.arts[0].cells[cell].center))
        else:
            app.frame([], .05)
    until(app, lambda: isinstance(app.top, ResultsScene) and app.fade is None)
    assert sum(session.series.wins) == 1 and session.series.played == 1
    run(app, 0, [key(pygame.K_RETURN)])                 # rematch
    until(app, lambda: isinstance(app.top, BattleScene) and app.fade is None)
    assert app.top.first == 1                           # the other player opens


def test_ai_vs_ai_runs_by_itself_and_pause_returns_to_the_title(app):
    title = TitleScene(app, skip_intro=True)
    session = Session(mode=AI_VS_AI, board="mini",
                      picks=[roster.find("mini", "hunt"), roster.find("mini", "random")])
    title.session = session
    app.stack = [title, VersusSplash(app, session)]
    until(app, lambda: isinstance(app.top, BattleScene) and app.fade is None)
    battle = app.top
    until(app, lambda: battle.match.tally[0].shots >= 3)
    run(app, 0, [key(pygame.K_SPACE)])                  # pause the AIs
    shots = battle.match.tally[0].shots + battle.match.tally[1].shots
    run(app, 2.0)
    assert battle.match.tally[0].shots + battle.match.tally[1].shots <= shots + 1
    run(app, 0, [key(pygame.K_ESCAPE)])
    assert isinstance(app.top, PauseScene)
    run(app, 0, [key(pygame.K_ESCAPE)])                 # resume
    assert app.top is battle
    run(app, 0, [key(pygame.K_ESCAPE)])
    for _ in range(4):
        run(app, 0, [key(pygame.K_DOWN)])
    run(app, 0, [key(pygame.K_RETURN)])                 # main menu
    assert app.top is title and session.series.played == 0


def test_a_10x10_ai_match_finishes(app):
    title = TitleScene(app, skip_intro=True)
    session = Session(mode=AI_VS_AI, board="classic",
                      picks=[roster.find("classic", "hunt"), roster.find("classic", "density")])
    app.stack = [title, VersusSplash(app, session)]
    until(app, lambda: isinstance(app.top, ResultsScene), limit=20000, dt=.1)
    assert app.top.match.config == CLASSIC


# --- solo hunt and the lab ------------------------------------------------------------------

def test_solo_hunt_counts_shots_and_compares_them_with_the_ais(app):
    session = Session(mode="solo", board="mini")
    title = TitleScene(app, skip_intro=True)
    solo = SoloScene(app, session)
    app.stack = [title, solo]
    for cell in range(16):
        if solo.done:
            break
        run(app, .4, click(solo.art.cells[cell].center))
    until(app, lambda: isinstance(app.top, SoloResults) and app.fade is None)
    results = app.top
    assert results.tally.shots == solo.tally.shots
    assert results.beat == sum(1 for f in results.par if solo.tally.shots < f.shots)


def test_the_lab_loads_an_ai_steps_and_switches_views(app):
    session = Session(mode=LAB, board="mini", picks=[roster.find("mini", "belief"), None])
    lab = LabScene(app, session, seed=2)
    app.stack = [TitleScene(app, skip_intro=True), lab]
    until(app, lambda: lab.study is not None and lab.busy is None)
    run(app, 0, [key(pygame.K_SPACE)])
    until(app, lambda: lab.busy is None)
    assert len(lab.study.history) == 1
    run(app, 0, [key(pygame.K_3)])
    until(app, lambda: lab.busy is None)
    assert lab.study.view == "q" and lab.study.q is not None
    run(app, 0, [key(pygame.K_2)])                      # belief has no learned values
    assert lab.study.view == "q"
    run(app, 0, [key(pygame.K_a)])                      # auto play to the end
    until(app, lambda: lab.study.done and lab.busy is None)
    assert "sunk" in lab.message


def test_the_lab_shows_the_exact_odds_for_an_ai_without_a_belief(app):
    session = Session(mode=LAB, board="mini", picks=[roster.find("mini", "random"), None])
    lab = LabScene(app, session, agent=RandomAgent())
    app.stack = [TitleScene(app, skip_intro=True), lab]
    until(app, lambda: lab.study is not None)
    assert lab.study.kind == "odds"
    run(app, 0, [key(pygame.K_4)])
    until(app, lambda: lab.busy is None)
    assert lab.study.view == "i" and lab.study.info is not None


# --- pieces ------------------------------------------------------------------------------

def test_the_loader_reports_errors_instead_of_losing_them():
    def boom():
        raise ValueError("no such model")
    loader = Loader(boom)
    assert loader.wait(5) and isinstance(loader.error, ValueError)
    good = Loader(lambda: 42)
    assert good.wait(5) and good.result == 42 and good.error is None


@pytest.mark.parametrize("board", ["mini", "classic"])
def test_every_player_has_a_short_name_a_badge_and_a_readable_lock(board):
    from battleship.game.emblems import emblem
    players = roster.players(board)
    assert players[0].human
    ranks = [f.rank for f in players if f.rank is not None]
    assert sorted(ranks) == list(range(1, len(ranks) + 1))
    names = [f.name for f in players]
    assert len(set(names)) == len(names)                  # no two cards look the same
    for f in players:
        assert f.name and len(f.name) <= 12 and f.kind
        assert emblem(f.mark, f.family, 40, f.letter).get_width() == 40
        if not f.available:
            assert f.lock and "PR" not in f.lock and "uv " not in f.lock
    assert roster.default_ai(board).available


def test_cli_shortcuts_open_the_right_screen(monkeypatch):
    import battleship.game as game
    from battleship import ui, watch
    calls = []
    monkeypatch.setattr(game, "play", lambda **kw: calls.append(kw))
    ui.main([])
    ui.main(["--hand", "--board", "classic"])
    ui.main(["--agent", "optimal", "--show", "q"])
    watch.main(["--agent", "density", "--board", "classic", "--seed", "7", "--auto"])
    assert calls[0]["start"] == "title"
    assert calls[1]["start"] == "solo" and calls[1]["board"] == "classic"
    assert calls[2]["start"] == "lab" and calls[2]["agent"] == "optimal" and calls[2]["view"] == "q"
    assert calls[3]["seed"] == 7 and calls[3]["auto"] and isinstance(calls[3]["agent_object"],
                                                                     ProbabilityDensityAgent)
    with pytest.raises(SystemExit):
        watch.main(["--agent", "optimal", "--board", "classic"])
    with pytest.raises(SystemExit):
        watch.main(["--agent", "density", "--board", "classic", "--show", "q"])


def test_music_loops_are_seamless_and_follow_the_screen():
    import numpy as np
    from battleship.game import sound
    loops = sound._music()
    assert set(loops) == {"calm", "battle"}
    for track in loops.values():
        assert np.max(np.abs(track)) <= .81 and abs(track[-1] - track[0]) < .02
    assert TitleScene.music == "calm" and BattleScene.music == "battle" \
        and SoloScene.music == "battle" and PauseScene.overlay
    quiet = sound.Sound(enabled=False)
    quiet.music("calm")
    assert quiet.playing is None


def test_the_full_screen_maps_the_mouse_back_to_the_canvas():
    from battleship.game.app import _GpuScreen
    screen = object.__new__(_GpuScreen)                 # just the arithmetic, no window
    screen.scale, screen.dest = 1.5, pygame.Rect(240, 0, 1440, 1080)
    moved = screen.to_canvas(pygame.event.Event(pygame.MOUSEMOTION, pos=(240 + 150, 300),
                                                rel=(3, -3), buttons=(0, 0, 0)))
    assert moved.pos == (100, 200) and moved.rel == (2, -2)
    keyed = key(pygame.K_a)
    assert screen.to_canvas(keyed) is keyed
