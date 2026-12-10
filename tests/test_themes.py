"""The three looks and the drawing layer that draws them at screen resolution."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from battleship import theme as t
from battleship.game import gfx, skins, sound
from battleship.game.app import GameApp, Settings, _Screen
from battleship.game.menus import PauseScene, SettingsScene, ThemeScene
from battleship.game.title import THEME, TitleScene


@pytest.fixture(autouse=True)
def _standard_look_after():
    yield
    skins.use("default")
    gfx.use(1.0, "default", False)
    pygame.quit()


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")


def run(app, seconds, events=(), dt=1 / 30):
    app.frame(list(events), dt)
    for _ in range(int(seconds / dt)):
        app.frame([], dt)


# --- the drawing layer ------------------------------------------------------------------


def test_rectangles_that_touch_in_game_units_touch_on_screen():
    for s in (1.5, 1.3667, 2 / 3):
        a, b = gfx.prect((10, 10, 33, 20), s), gfx.prect((43, 10, 33, 20), s)
        assert a.right == b.x and a.w >= 1 and b.w >= 1


def test_pictures_and_letters_are_measured_in_game_units_at_any_scale():
    pygame.display.init()
    pygame.font.init()
    t.reset()
    gfx.use(1.5)
    surf = gfx.Surface((100, 40), pygame.SRCALPHA)
    assert isinstance(surf, gfx.Surface) and surf.get_size() == (100, 40)
    assert surf.raw.get_size() == (150, 60)
    words = t.font(20).render("HARBOR", True, t.TEXT)
    assert abs(words.get_height() - t.font(20).get_height()) <= 1
    gfx.draw.rect(surf, (255, 0, 0), (10, 10, 20, 10))
    assert surf.raw.get_at((20, 20))[:3] == (255, 0, 0)
    gfx.use(1.0)
    assert isinstance(gfx.Surface((10, 10)), pygame.Surface)        # plain pygame at 1x


def test_shared_text_pictures_are_copied_before_they_change():
    pygame.display.init()
    pygame.font.init()
    t.reset()
    gfx.use(1.5)
    f = t.font(16)
    first = f.render("A", True, t.TEXT)
    first.fill((0, 0, 0, 0))
    again = f.render("A", True, t.TEXT)
    assert again.raw is not first.raw and again.raw.get_bounding_rect().w > 0


# --- the looks ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", skins.NAMES)
def test_every_look_fits_a_wide_screen_and_maps_the_mouse(name):
    pygame.display.init()
    skin = skins.get(name)
    for window in ((1920, 1080), (1366, 768), (960, 720), (2560, 1440)):
        layout = skin.layout(window)
        assert pygame.Rect(0, 0, *window).contains(layout.dest)
        assert abs(layout.dest.w / layout.dest.h - 4 / 3) < .02
        if name == "retro":
            assert layout.canvas == (640, 480)
            # whole pixels, unless that would waste over a third of a step (then sharp-then-smooth)
            assert layout.zoom == int(layout.zoom) or layout.zoom < 1 or layout.zoom % 1 > .35
        else:
            assert layout.canvas == layout.dest.size
    layout = skin.layout((1920, 1080))
    screen = object.__new__(_Screen)
    screen.dest, screen.scale = layout.dest, layout.unit
    corner = pygame.event.Event(pygame.MOUSEMOTION, pos=layout.dest.bottomright, rel=(0, 0))
    assert screen.to_canvas(corner).pos in ((959, 719), (960, 720), (959, 720), (960, 719))


@pytest.mark.parametrize("name", skins.NAMES)
def test_every_look_plays_from_the_title_into_a_battle(name):
    app = GameApp(Settings(sound=False, theme=name), sound=False)
    assert app.skin.name == name
    title = TitleScene(app)
    app.stack = [title]
    title.enter()
    run(app, 2.6)
    for _ in range(5):                                  # menu, mode, waters, both players
        run(app, .6, [key(pygame.K_RETURN)])
    run(app, .3, [key(pygame.K_x)])
    run(app, .5, [key(pygame.K_RETURN)])
    for _ in range(400):
        run(app, .05)
        if type(app.top).__name__ == "BattleScene" and app.fade is None:
            break
    assert type(app.top).__name__ == "BattleScene"
    layers = app.skin.layers(app, app.layout, gfx.raw(app.canvas), (0, 0))
    assert any(layer.key == "canvas" for layer in layers)


def test_the_theme_screen_switches_the_look_on_the_spot():
    app = GameApp(Settings(sound=False), sound=False)
    title = TitleScene(app, skip_intro=True)
    app.stack = [title]
    title.enter()
    for _ in range(4):
        run(app, .05, [key(pygame.K_DOWN)])
    assert title.focus == THEME
    run(app, .6, [key(pygame.K_RETURN)])
    assert isinstance(app.top, ThemeScene)
    standard = t.ACCENT
    run(app, .1, [key(pygame.K_DOWN)])
    run(app, .1, [key(pygame.K_RETURN)])
    assert app.settings.theme == "cyber" and app.skin.name == "cyber" and t.ACCENT != standard
    run(app, .1, [key(pygame.K_DOWN)])
    run(app, .1, [key(pygame.K_RETURN)])
    assert app.settings.theme == "retro" and app.layout.canvas == (640, 480)
    run(app, .1, [key(pygame.K_UP)])
    run(app, .1, [key(pygame.K_UP)])
    run(app, .1, [key(pygame.K_RETURN)])
    assert app.settings.theme == "default" and t.ACCENT == standard
    run(app, .6, [key(pygame.K_ESCAPE)])
    assert app.top is title
    assert "THEME" in PauseScene.OPTIONS and "THEME" not in SettingsScene.ROWS


def test_the_theme_is_saved_with_the_settings(tmp_path):
    path = tmp_path / "settings.json"
    Settings(theme="retro").save(path)
    assert Settings.load(path).theme == "retro"
    path.write_text('{"theme": "neon"}', encoding="utf-8")
    assert Settings.load(path).theme == "default"


@pytest.mark.parametrize("name", skins.NAMES)
def test_every_look_has_every_sound_and_both_loops(name):
    effects, loops = sound.bank(name)
    assert set(effects) == set(sound._recipes())
    assert set(loops) == {"calm", "battle"}
    for samples in list(effects.values()) + list(loops.values()):
        assert float(np.max(np.abs(np.asarray(samples)))) <= 1.0


# --- found in the final audit -------------------------------------------------------------


def test_a_run_only_mute_is_not_saved_and_stays_muted(tmp_path):
    app = GameApp(Settings(sound=True), sound=False)
    app.save_settings()                                   # e.g. picking a board saves
    assert app.sound.enabled is False and app.settings.sound is False
    path = tmp_path / "settings.json"
    app.settings.save(path, keep=app.keep)
    assert Settings.load(path).sound is True              # the saved choice is untouched


def test_a_window_dragged_down_to_nothing_still_draws(monkeypatch):
    monkeypatch.setenv("BATTLESHIP_WINDOW", "120x1")
    for name in skins.NAMES:
        app = GameApp(Settings(sound=False, theme=name), sound=False)
        title = TitleScene(app, skip_intro=True)
        app.stack = [title]
        title.enter()
        run(app, .2)
        assert app.layout.unit > 0


def test_switching_look_with_sound_off_builds_the_new_sounds_later():
    pygame.mixer.quit()
    s = sound.Sound(True, True, "default")
    s.warm()
    s._building.join(30)
    if s.failed:
        pytest.skip("no audio device")
    s.enabled = False
    s.set_theme("cyber")
    s.enabled = True
    s.warm()
    s._building.join(30)
    assert s.ready and s.sounds is s.banks["cyber"][0]
    s.music("calm")                                       # the music swap happens here
    assert s.loops is s.banks["cyber"][1]
