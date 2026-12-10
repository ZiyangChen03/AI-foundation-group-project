import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window needed

import pygame
import pytest

from battleship import CLASSIC, MINI, BattleshipEnv, CellState
from battleship import theme
from battleship.art import BoardArt, ship_surface


@pytest.fixture(autouse=True)
def _pygame():
    pygame.display.init()
    pygame.font.init()
    theme.reset()                       # fonts from an earlier pygame session are gone
    screen = pygame.display.set_mode((600, 600))
    yield screen
    pygame.quit()


@pytest.mark.parametrize("config", [MINI, CLASSIC], ids=["4x4", "10x10"])
def test_cells_tile_the_board_without_gaps_or_overlap(config):
    art = BoardArt(config, 50, 60, 380)
    covered = sum(r.w * r.h for r in art.cells)
    assert covered == art.rect.w * art.rect.h
    for i, a in enumerate(art.cells):
        assert art.rect.contains(a)
        assert all(not a.colliderect(b) for b in art.cells[i + 1:])
    assert art.cell_at(art.cells[7].center) == 7 and art.cell_at((0, 0)) is None


@pytest.mark.parametrize("length", [2, 3, 4, 5])
def test_ships_are_as_long_as_their_cells(length):
    for style in ("afloat", "sunk"):
        image = ship_surface(length, 38, style)
        assert image.get_size() == (length * 38, 38)


@pytest.mark.parametrize("config", [MINI, CLASSIC], ids=["4x4", "10x10"])
def test_a_whole_game_draws_every_state(config, _pygame):
    env = BattleshipEnv(config)
    obs = env.reset(seed=3)
    art = BoardArt(config, 50, 60, 380)
    seen = set()
    for cell in range(config.num_cells):
        if env.done:
            break
        result = env.step(cell)
        obs = result.observation
        seen |= set(obs.board)
        overlay = {c: ((228, 242, 250), 0.5, "12") for c in obs.legal_actions[:3]}
        art.draw(_pygame, obs.board, env._layout, cell * 40, show_ships=True, overlay=overlay,
                 target=obs.legal_actions[0] if obs.legal_actions else None,
                 fresh=(cell, 100, True), last=cell)
    assert {CellState.MISS, CellState.SUNK} <= seen
