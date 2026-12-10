"""Deploy your fleet: place each ship on your board before a You vs AI match."""

from __future__ import annotations

import random

import pygame

from .. import theme as t
from ..art import BoardArt, ship_surface
from ..layout import layout_from_cells, random_layout
from . import fx, roster
from . import widgets as w
from .app import Scene


class PlacementScene(Scene):
    def __init__(self, app, session):
        super().__init__(app)
        self.session = session
        self.config = roster.board_config(session.board)
        n = self.config.size
        grid = 440
        self.art = BoardArt(self.config, 92, 150, grid)
        self.fleet = sorted(self.config.fleet, reverse=True)
        self.placed: list[frozenset | None] = [None] * len(self.fleet)
        self.vertical = False
        self.anchor = (n // 2) * n + max(0, n // 2 - self.fleet[0] // 2)
        self.mouse_on_board = False
        self.particles = fx.Particles(3)
        self.rng = random.Random(session.seed * 31 + 7)
        if session.layout is not None:                 # a rematch keeps the last fleet
            for ship in session.layout:
                i = next(i for i, (L, c) in enumerate(zip(self.fleet, self.placed))
                         if L == ship.length and c is None)
                self.placed[i] = frozenset(ship.cells)
        panel_x = 590
        self.buttons = {
            "rotate": pygame.Rect(panel_x, 470, 150, 44),
            "random": pygame.Rect(panel_x + 162, 470, 150, 44),
            "ready": pygame.Rect(panel_x, 526, 312, 52),
        }
        self.focus_button = None

    # --- the fleet ----------------------------------------------------------------

    @property
    def current(self) -> int | None:
        for i, cells in enumerate(self.placed):
            if cells is None:
                return i
        return None

    @property
    def complete(self) -> bool:
        return self.current is None

    def cells_for(self, anchor: int, length: int, vertical: bool) -> list[int] | None:
        n = self.config.size
        r, c = divmod(anchor, n)
        if vertical:
            if r + length > n:
                return None
            return [(r + k) * n + c for k in range(length)]
        if c + length > n:
            return None
        return [r * n + c + k for k in range(length)]

    def taken(self) -> set[int]:
        return {c for cells in self.placed if cells for c in cells}

    def ghost(self):
        """(cells, fits) for the ship being placed, or None."""
        i = self.current
        if i is None:
            return None
        cells = self.cells_for(self.anchor, self.fleet[i], self.vertical)
        if cells is None:                              # slide back inside the board
            n = self.config.size
            r, c = divmod(self.anchor, n)
            L = self.fleet[i]
            if self.vertical:
                r = min(r, n - L)
            else:
                c = min(c, n - L)
            cells = self.cells_for(r * n + c, L, self.vertical)
        return cells, not (set(cells) & self.taken())

    def place(self) -> None:
        g = self.ghost()
        if g is None:
            return
        cells, fits = g
        if not fits:
            self.app.sound.play("locked")
            return
        self.placed[self.current] = frozenset(cells)
        self.app.sound.play("stamp", .7)
        for c in cells:
            self.particles.burst(self.art.cells[c].center, t.FOAM, 6, (30, 110), (.3, .6), (1, 3),
                                 gravity=120)

    def pick_up(self, cell: int) -> bool:
        for i, cells in enumerate(self.placed):
            if cells and cell in cells:
                self.placed[i] = None
                ordered = sorted(cells)
                self.vertical = len(ordered) > 1 and ordered[1] - ordered[0] != 1
                self.anchor = ordered[0]
                self.app.sound.play("move")
                # put the picked ship first among the unplaced so it is the one in hand
                if self.current != i:
                    j = self.current
                    self.fleet[i], self.fleet[j] = self.fleet[j], self.fleet[i]
                    self.placed[i], self.placed[j] = self.placed[j], self.placed[i]
                return True
        return False

    def undo(self) -> None:
        done = [i for i, c in enumerate(self.placed) if c is not None]
        if done:
            self.placed[done[-1]] = None
            self.app.sound.play("back")

    def randomize(self) -> None:
        layout = random_layout(self.config, self.rng)
        self.fleet = [s.length for s in layout]
        self.placed = [frozenset(s.cells) for s in layout]
        self.app.sound.play("swoosh")
        for s in layout:
            for c in s.cells:
                self.particles.burst(self.art.cells[c].center, t.FOAM, 4, (30, 90), (.25, .5),
                                     (1, 3), gravity=100)

    def ready(self) -> None:
        if not self.complete:
            self.app.sound.play("locked")
            return
        self.session.layout = layout_from_cells(self.config, [sorted(c) for c in self.placed])
        self.app.sound.play("select")
        from .splash import VersusSplash
        self.app.push(VersusSplash(self.app, self.session))

    # --- input --------------------------------------------------------------------

    def handle(self, event) -> None:
        n = self.config.size
        if event.type == pygame.MOUSEMOTION:
            cell = self.art.cell_at(event.pos)
            self.mouse_on_board = cell is not None
            if cell is not None:
                self.anchor = cell
            self.focus_button = next((k for k, r in self.buttons.items()
                                      if r.collidepoint(event.pos)), None)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 3:
                self.rotate()
                return
            if event.button != 1:
                return
            for key, rect in self.buttons.items():
                if rect.collidepoint(event.pos):
                    {"rotate": self.rotate, "random": self.randomize, "ready": self.ready}[key]()
                    return
            cell = self.art.cell_at(event.pos)
            if cell is not None:
                if cell in self.taken():
                    self.pick_up(cell)
                elif not self.complete:
                    self.anchor = cell
                    self.place()
        elif event.type == pygame.MOUSEWHEEL:
            self.rotate()
        elif event.type == pygame.KEYDOWN:
            r, c = divmod(self.anchor, n)
            if event.key in (pygame.K_LEFT, pygame.K_a):
                c = max(0, c - 1)
            elif event.key in (pygame.K_RIGHT, pygame.K_d):
                c = min(n - 1, c + 1)
            elif event.key in (pygame.K_UP, pygame.K_w):
                r = max(0, r - 1)
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                r = min(n - 1, r + 1)
            elif event.key == pygame.K_r:
                self.rotate()
            elif event.key == pygame.K_x:
                self.randomize()
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.ready() if self.complete else self.place()
            elif event.key == pygame.K_BACKSPACE:
                self.undo()
            elif event.key == pygame.K_ESCAPE:
                self.app.sound.play("back")
                self.app.pop()
            self.anchor = r * n + c

    def rotate(self) -> None:
        self.vertical = not self.vertical
        self.app.sound.play("rotate", .8)

    def update(self, dt: float) -> None:
        self.particles.update(dt)

    # --- drawing ------------------------------------------------------------------

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=225)
        opponent = self.session.picks[1]
        w.header(surf, "Deploy your fleet",
                 f"You vs {opponent.name if opponent else 'AI'}", self.app.now,
                 fx.clamp(self.t / .35))
        now = int(self.app.now * 1000)
        self.art.draw_sea(surf, now, t.ACCENT)
        self.art.draw_grid(surf)
        p = round(self.art.pitch)
        for cells in self.placed:
            if cells:
                self.blit_ship(surf, sorted(cells), p, 255)
        g = self.ghost()
        if g is not None:
            cells, fits = g
            for c in cells:
                layer = pygame.Surface(self.art.cells[c].size, pygame.SRCALPHA)
                layer.fill((226, 240, 248, 50) if fits else (216, 67, 47, 90))
                surf.blit(layer, self.art.cells[c].topleft)
            self.blit_ship(surf, cells, p, 170 if fits else 110)
        self.particles.draw(surf)
        self.draw_panel(surf)
        w.hints(surf, [("CLICK", "Place"), ("R", "Rotate"), ("X", "Random"),
                       ("⌫", "Undo"), ("ENTER", "Ready"), ("ESC", "Back")])

    def blit_ship(self, surf, cells, p, alpha) -> None:
        image = ship_surface(len(cells), p)
        if len(cells) > 1 and cells[1] - cells[0] != 1:
            image = pygame.transform.rotate(image, -90)
        if alpha < 255:
            image = image.copy()
            image.set_alpha(alpha)
        surf.blit(image, self.art.cells[cells[0]].topleft)

    def draw_panel(self, surf) -> None:
        x, y = 590, 150
        w.blit_at(surf, w.spaced("YOUR FLEET", 13, t.ACCENT, spacing=.3), "topleft", (x, y))
        y += 34
        current = self.current
        for i, length in enumerate(self.fleet):
            row = pygame.Rect(x, y, 312, 46)
            done = self.placed[i] is not None
            active = i == current
            if active:
                pygame.draw.rect(surf, t.SURFACE_HOVER, row, border_radius=t.RADIUS_SM)
                pygame.draw.rect(surf, t.ACCENT, row, 2, border_radius=t.RADIUS_SM)
            image = ship_surface(length, 28)
            if done:
                image = image.copy()
                image.set_alpha(110)
            surf.blit(image, (row.x + 14, row.centery - 14))
            names = {5: "CARRIER", 4: "BATTLESHIP", 3: "CRUISER", 2: "DESTROYER"}
            t.text(surf, names.get(length, f"{length}-SHIP"), (row.x + 14 + 5 * 28 + 14, row.centery),
                   t.TEXT if active else (t.FAINT if done else t.MUTED), 13, True, "midleft")
            t.text(surf, "PLACED" if done else str(length), (row.right - 14, row.centery),
                   t.FAINT if done else t.MUTED, 11, True, "midright")
            y += 52
        for key, words in (("rotate", "ROTATE  ·  R"), ("random", "RANDOM  ·  X")):
            rect = self.buttons[key]
            w.button(surf, rect, words, focused=self.focus_button == key)
        w.button(surf, self.buttons["ready"], "READY" if self.complete else
                 f"{sum(c is None for c in self.placed)} TO PLACE",
                 focused=self.focus_button == "ready", primary=self.complete,
                 enabled=self.complete)
