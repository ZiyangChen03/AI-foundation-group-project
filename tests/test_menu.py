import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window needed

import pygame
import pytest

from battleship import CLASSIC, MINI, models, play_solo
from battleship.menu import MenuApp
from battleship.ui import BoardApp
from battleship.watch import WatchApp


@pytest.fixture(autouse=True)
def _quit_pygame():
    yield
    pygame.quit()


def click(app, rect):
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center))


def row(menu, key):
    return next(rect for rect, choice in menu.rows if choice.key == key)


def index(menu, key):
    return next(i for i, (_, choice) in enumerate(menu.rows) if choice.key == key)


def press(menu, key):
    menu.handle_event(pygame.event.Event(pygame.KEYDOWN, key=key))


# --- the list of players ------------------------------------------------------------

@pytest.mark.parametrize("config", [MINI, CLASSIC], ids=["4x4", "10x10"])
def test_every_player_has_a_unique_key_and_the_builtin_ones_are_there(config):
    found = models.choices(config)
    keys = [c.key for c in found]
    assert len(keys) == len(set(keys))
    assert {"you", "random", "hunt", "density", "belief"} <= set(keys)
    assert found[0].human
    for choice in found:
        assert choice.available or choice.problem            # greyed out says why


def test_planners_that_need_the_exact_belief_are_greyed_out_on_10x10():
    rollout = models.find(CLASSIC, "rollout")
    assert not rollout.available and "4 × 4" in rollout.problem
    assert models.find(MINI, "optimal").available


@pytest.mark.parametrize("config", [MINI, CLASSIC], ids=["4x4", "10x10"])
def test_every_available_player_plays_a_legal_game(config):
    for choice in models.choices(config):
        if choice.human or not choice.available or choice.slow:
            continue
        if config == CLASSIC and choice.key == "belief":
            continue                                          # ~3 s a game; covered elsewhere
        record = play_solo(choice.make(), config, seed=1)
        assert record.num_shots <= config.num_cells, choice.key


def test_models_without_a_saved_file_are_offered_greyed_out(tmp_path, monkeypatch):
    for name in ("DQN_DIR", "WINDOWS_DIR", "Q_TABLE_DIR", "BELIEF_Q_DIR", "Q_10X10_DIR"):
        monkeypatch.setattr(models, name, tmp_path / name)
    found = {c.key: c for c in models.choices(MINI)}
    for key in ("dqn", "q:board", "q:belief"):
        assert not found[key].available and "train" in found[key].problem


def test_dqn_runs_are_named_and_use_the_reported_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "DQN_DIR", tmp_path)
    monkeypatch.setattr(models, "WINDOWS_DIR", tmp_path / "none")
    for run in ("classic_board_s0", "classic_residual_s0", "classic_density-parity_s0",
                "mini_board_lr1e-4_s0", "mini_board_s0"):
        (tmp_path / run).mkdir()
        for name in ("best.pt", "final.pt"):
            (tmp_path / run / name).write_bytes(b"")
    classic = {c.key: c for c in models.choices(CLASSIC) if c.key.startswith("dqn:")}
    assert list(classic) == ["dqn:classic_board_s0", "dqn:classic_residual_s0",
                             "dqn:classic_density-parity_s0"]          # A, C, D
    assert classic["dqn:classic_density-parity_s0"].name == "DQN-D: density + parity"
    mini = [c for c in models.choices(MINI) if c.key.startswith("dqn:")]
    assert [c.name for c in mini] == ["DQN-A: board only", "DQN-A: board only (lr 1e-4)"]
    assert models._reported_checkpoint("classic", "residual") == "final.pt"
    assert models._reported_checkpoint("classic", "density") == "best.pt"
    assert models._reported_checkpoint("mini", "board") == "final.pt"


def test_the_2x2_window_dqns_are_offered_on_their_own_board():
    mini = {c.key: c for c in models.choices(MINI)}
    classic = {c.key: c for c in models.choices(CLASSIC)}
    small = mini["dqn:windows_4x4/C_s0"]
    assert small.name == "DQN-A: board only (2x2 windows)"
    assert "17,826 weights" in small.detail and small.shots_note == "exact"
    board = classic["dqn:windows_10x10/A_2x2x4_lr1e-4_t2000_s0"]
    density = classic["dqn:windows_10x10/B_2x2x4_s0"]
    assert board.shots_note == density.shots_note == "2,000 test boards"
    assert board.shots == pytest.approx(50.1, abs=0.01) and density.shots == pytest.approx(45.2, abs=0.01)
    assert not any(k.startswith("dqn:windows_10x10") for k in mini)
    assert not any(k.startswith("dqn:windows_4x4") for k in classic)
    for config, choice in ((MINI, small), (CLASSIC, board), (CLASSIC, density)):
        if choice.available:
            agent = choice.make()
            assert agent.model.net.kernel == 2
            assert play_solo(agent, config, seed=1).num_shots <= config.num_cells


def test_every_learned_or_fixed_player_has_its_average_shots():
    for config in (MINI, CLASSIC):
        for choice in models.choices(config):
            if choice.available and not choice.human:
                assert choice.shots is not None and choice.shots_note, choice.key
    assert models.find(MINI, "optimal").shots == pytest.approx(8.746)


# --- the title screen -----------------------------------------------------------------

def test_title_screen_items_lead_to_play_watch_versus_and_quit():
    menu = MenuApp("mini")
    menu.render()
    assert menu.view == "title"
    click(menu, menu.item_rect(1))                          # Watch an agent
    assert menu.view == "watch" and menu.picked is None
    press(menu, pygame.K_ESCAPE)                            # Esc goes back, not out
    assert menu.view == "title" and menu.picked is None
    click(menu, menu.item_rect(2))
    assert menu.view == "versus"
    press(menu, pygame.K_ESCAPE)
    click(menu, menu.item_rect(0))                          # Play: you, by hand
    assert menu.picked.choice.human and menu.picked.agent is None
    assert menu.picked.screen == "title"


def test_title_keyboard_and_quit():
    menu = MenuApp("mini")
    menu.running = True
    press(menu, pygame.K_DOWN)
    press(menu, pygame.K_DOWN)
    press(menu, pygame.K_RETURN)
    assert menu.view == "versus"
    menu.open("title")
    menu.item = 3
    menu.running = True
    press(menu, pygame.K_RETURN)                            # Quit
    assert not menu.running and menu.picked is None


def test_board_switch_on_both_screens_reloads_the_roster():
    menu = MenuApp("mini")
    click(menu, menu.title_board.parts["classic"])
    assert menu.board == "classic" and menu.roster_board.value == "classic"
    menu.open("watch")
    assert all(c.key != "you" for _, c in menu.rows)       # you play from the title screen
    assert models.find(CLASSIC, "rollout").key in [c.key for _, c in menu.rows]
    click(menu, menu.roster_board.parts["mini"])
    assert menu.board == "mini" and menu.title_board.value == "mini"
    press(menu, pygame.K_b)
    assert menu.board == "classic"


@pytest.mark.parametrize("board", ["mini", "classic"])
@pytest.mark.parametrize("view", ["watch", "versus"])
def test_roster_rows_fit_beside_the_panel_and_above_the_bar(board, view):
    menu = MenuApp(board, screen=view)
    for i in range(len(menu.rows)):
        menu.selected = i
        menu.render()
    for rect, _ in menu.rows:
        assert rect.right < menu.PANEL.x and rect.bottom < menu.BAR_Y - 16


# --- the roster: watch ------------------------------------------------------------------

def test_watch_a_click_selects_a_second_click_starts_with_the_chosen_pace():
    menu = MenuApp("mini", screen="watch")
    click(menu, menu.pace.parts["step"])
    click(menu, row(menu, "density"))
    assert menu.picked is None and menu.shown.key == "density"
    click(menu, row(menu, "density"))
    picked = menu.picked
    assert picked.agent is not None and picked.step and picked.screen == "watch"


def test_watch_button_and_enter_start_the_selected_player():
    menu = MenuApp("mini", screen="watch")
    menu.selected = index(menu, "hunt")
    click(menu, menu.go_button)
    assert menu.picked.choice.key == "hunt"
    menu = MenuApp("mini", screen="watch")
    menu.selected = index(menu, "random")
    press(menu, pygame.K_DOWN)
    press(menu, pygame.K_RETURN)
    assert menu.picked.choice.key == "hunt-noparity"


def test_arrows_move_within_and_across_the_two_columns():
    menu = MenuApp("mini", screen="watch")
    menu.selected = index(menu, "random")
    press(menu, pygame.K_RIGHT)
    assert menu.rows[menu.selected][0].x == menu.COLS[1]
    press(menu, pygame.K_LEFT)
    assert menu.rows[menu.selected][0].x == menu.COLS[0]
    press(menu, pygame.K_UP)                                 # stops at the top
    assert menu.rows[menu.selected][1].key == "random"


def test_hover_changes_the_panel_but_not_the_selection():
    menu = MenuApp("mini", screen="watch")
    menu.selected = index(menu, "random")
    menu.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=row(menu, "optimal").center,
                                         rel=(0, 0), buttons=(0, 0, 0)))
    assert menu.shown.key == "optimal" and menu.rows[menu.selected][1].key == "random"


def test_a_player_that_cannot_play_only_explains_itself():
    menu = MenuApp("classic", screen="watch")
    click(menu, row(menu, "rollout"))
    click(menu, row(menu, "rollout"))
    assert menu.picked is None and "4 × 4" in menu.status
    menu.render()


def test_a_model_that_fails_to_load_keeps_the_menu_open():
    menu = MenuApp("mini", screen="watch")

    def broken():
        raise ValueError("bad file")

    menu.launch([models.Choice("x", "Broken", models.DQN, make=broken)], "solo")
    assert menu.picked is None and "bad file" in menu.status


# --- the roster: versus ------------------------------------------------------------------

def test_versus_fills_two_seats_then_starts_with_separate_agents():
    menu = MenuApp("mini", screen="versus")
    menu.render()
    click(menu, menu.go_button)                              # no button yet: nothing happens
    assert menu.picked is None
    click(menu, row(menu, "density"))
    assert menu.slots[0].key == "density" and menu.active_slot == 1 and menu.picked is None
    click(menu, row(menu, "density"))                        # the same player in both seats
    menu.render()
    click(menu, menu.go_button)
    picked = menu.picked
    assert picked.mode == "versus" and len(picked.agents) == 2 and picked.screen == "versus"
    assert picked.agents[0] is not picked.agents[1]
    assert picked.names == ["Probability density (1)", "Probability density (2)"]


def test_versus_seat_click_and_backspace_replace_a_seat():
    menu = MenuApp("mini", screen="versus")
    click(menu, row(menu, "random"))
    click(menu, row(menu, "hunt"))
    menu.render()                                            # lays out the seat lines
    click(menu, menu.seat_rects[0])
    assert menu.active_slot == 0
    press(menu, pygame.K_BACKSPACE)
    assert menu.slots[0] is None
    click(menu, row(menu, "you"))
    assert [s.key for s in menu.slots] == ["you", "hunt"]


# --- back to the menu from a game ----------------------------------------------------

def test_m_leaves_a_game_for_the_menu():
    app = BoardApp(MINI)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m))
    assert app.run() is True and pygame.display.get_init()    # the window stays for the menu


def test_menu_button_leaves_the_watch_screen_and_a_prebuilt_agent_plays():
    agent = models.find(MINI, "density").make()
    app = WatchApp(MINI, "Probability density", seed=0, agent=agent, step_mode=True)
    assert app.agent is agent
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
    assert app.observation.num_shots == 1
    click(app, app.menu_button)
    assert app.go_menu and not app.running
