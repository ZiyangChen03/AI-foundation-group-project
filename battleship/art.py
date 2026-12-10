"""How a board is drawn: open sea, a chart grid, ships seen from above, pegs.

Everything is drawn with pygame shapes, so there are no image files to ship
or license. ``BoardArt`` owns the cell rectangles of one board (the apps use
them for clicks) and draws, back to front:

    sea and moving wave crests
    optional wash per cell (probabilities, Q*, information gain) with numbers
    the grid and the coordinates
    ships: sunk ones in scorched grey, the rest only when the fleet is shown
    pegs: white for a miss (with a splash ring), red for a hit (burning until
          the ship sinks)
    a splash or burst on the newest shot, and brass brackets on the next target
"""

from __future__ import annotations

import math
import random

import pygame

from . import theme as t
from .game import gfx
from .env import CellState


def _hook(name):
    """The current look's version of a board layer, if it draws its own."""
    from .game import skins
    return skins.hook("b", name)


def _rgba(color, alpha):
    c = pygame.Color(color) if isinstance(color, str) else pygame.Color(*color)
    return (c.r, c.g, c.b, alpha)


@gfx.cached(maxsize=64)
def ship_surface(length: int, pitch: int, style: str = "afloat") -> pygame.Surface:
    """A ship seen from above, bow to the right, ``length`` cells long."""
    hook = _hook("ship")
    if hook:
        return hook(length, pitch, style)
    w, h = length * pitch, pitch
    s = gfx.Surface((w, h), pygame.SRCALPHA)
    hull, shade, deck = ((t.SCORCHED, "#383d41", "#5d6469") if style == "sunk"
                         else (t.HULL, t.HULL_SHADE, t.DECK))
    my, mx = round(pitch * 0.2), round(pitch * 0.1)
    top, bottom, mid = my, h - my, h / 2
    hh = bottom - top
    bow = round(pitch * (0.5 if length <= 2 else 0.6))     # length of the pointed bow
    body = pygame.Rect(mx, top, w - mx - bow, hh)
    gfx.draw.rect(s, hull, body, border_radius=round(hh * 0.45))
    gfx.draw.polygon(s, hull, [(body.right - 2, top), (w - mx, mid), (body.right - 2, bottom)])
    # a thin outline so the hull reads against the sea and the grid
    outline = [(body.x + hh * 0.45, top), (body.right, top), (w - mx, mid), (body.right, bottom),
               (body.x + hh * 0.45, bottom)]
    gfx.draw.lines(s, shade, False, outline, 1)
    gfx.draw.arc(s, shade, (body.x, top, round(hh * 0.9), hh), math.pi / 2, 3 * math.pi / 2, 1)
    # deck: centre line, bridge, turrets with barrels pointing forward
    gfx.draw.line(s, shade, (body.x + hh * 0.5, mid), (w - mx - bow * 0.5, mid), 1)
    bridge = pygame.Rect(0, 0, round(pitch * (0.35 if length <= 2 else 0.55)), round(hh * 0.5))
    bridge.center = (round(w * (0.42 if length <= 2 else 0.5)), round(mid))
    gfx.draw.rect(s, deck, bridge, border_radius=2)
    gfx.draw.rect(s, shade, bridge, width=1, border_radius=2)
    turrets = [0.2, 0.78] if length >= 3 else [0.72]
    if length >= 5:
        turrets.append(0.34)
    r = max(2, round(hh * 0.24))
    for f in turrets:
        cx = round(w * f)
        gfx.draw.line(s, shade, (cx, mid), (cx + r * 2, mid), max(1, r // 2))
        gfx.draw.circle(s, deck, (cx, round(mid)), r)
        gfx.draw.circle(s, shade, (cx, round(mid)), r, 1)
    return s


@gfx.cached(maxsize=64)
def ship_image(length: int, pitch: int, style: str = "afloat", vertical: bool = False):
    """``ship_surface``, turned bow-down for a vertical ship."""
    image = ship_surface(length, pitch, style)
    return gfx.transform.rotate(image, -90) if vertical else image


class BoardArt:
    """One board on screen: ``left, top`` corner, ``grid`` pixels square."""

    def __init__(self, config, left: int, top: int, grid: int):
        self.config, self.size = config, config.size
        ship_surface.cache_clear()          # images from an earlier pygame session are gone
        self.pitch = grid / config.size
        self.rect = pygame.Rect(left, top, round(self.pitch * self.size), round(self.pitch * self.size))
        p = self.pitch
        self.cells = [pygame.Rect(round(left + c * p), round(top + r * p),
                                  round(left + (c + 1) * p) - round(left + c * p),
                                  round(top + (r + 1) * p) - round(top + r * p))
                      for r in range(self.size) for c in range(self.size)]
        rng = random.Random(config.size * 7919)
        area = self.rect.w * self.rect.h
        self.waves = [(rng.uniform(0, self.rect.w), rng.uniform(0, self.rect.h),
                       rng.uniform(0.25, 0.6) * p, rng.uniform(4, 9))
                      for _ in range(max(12, area // 2600))]
        self._layers = {}

    @property
    def _grid(self):
        """The grid lines, drawn once per scale and look."""
        k = ("grid", gfx.key())
        if k not in self._layers:
            self._layers.clear()
            self._layers[k] = self._grid_layer()
        return self._layers[k]

    @property
    def cell_font(self):
        return t.font(max(10, min(20, round(self.pitch * 0.22))), True, "mono")

    def _grid_layer(self) -> pygame.Surface:
        g = gfx.Surface(self.rect.size, pygame.SRCALPHA)
        for i in range(1, self.size):
            x = round(i * self.pitch)
            gfx.draw.line(g, _rgba(t.FOAM, 45), (x, 0), (x, self.rect.h))
            gfx.draw.line(g, _rgba(t.FOAM, 45), (0, x), (self.rect.w, x))
        return g

    # --- layers ------------------------------------------------------------------

    def draw_sea(self, screen, now: int, frame=None) -> None:
        hook = _hook("sea")
        if hook:
            return hook(self, screen, now, frame)
        outer = self.rect.inflate(10, 10)
        gfx.draw.rect(screen, t.SEA_DARK, outer, border_radius=t.RADIUS)
        if frame:
            gfx.draw.rect(screen, frame, outer, width=2, border_radius=t.RADIUS)
        gfx.draw.rect(screen, t.SEA, self.rect)
        crest = gfx.scratch(self.rect.size)
        for x, y, w, speed in self.waves:
            x = (x + now / 1000 * speed) % (self.rect.w + w) - w
            bob = math.sin(now / 900 + y) * 1.5
            gfx.draw.arc(crest, _rgba(t.FOAM, 38), (x, y + bob, w, w * 0.45),
                            0.35, math.pi - 0.35, 1)
        for i, (x, y, w, speed) in enumerate(self.waves[::2]):   # sun glints on the swell
            k = math.sin(now / 420 + i * 2.3) * math.sin(now / 1300 + i)
            if k > .55:
                gx = (x * 1.7 + now / 1000 * speed * .6) % self.rect.w
                a = round(160 * (k - .55) / .45)
                gfx.draw.line(crest, _rgba(t.FOAM, a), (gx - w * .18, y + 4), (gx + w * .18, y + 4), 1)
        screen.blit(crest, self.rect.topleft)

    def draw_wash(self, screen, overlay) -> None:
        """``overlay``: cell -> (rgb, strength 0..1, text or None)."""
        hook = _hook("wash")
        if hook:
            return hook(self, screen, overlay)
        layer = gfx.Surface(self.rect.size, pygame.SRCALPHA)
        labels = []
        for cell, (rgb, strength, words) in overlay.items():
            rect = self.cells[cell].move(-self.rect.x, -self.rect.y).inflate(-2, -2)
            alpha = round(215 * max(0.0, min(1.0, strength)) ** 0.85)
            layer.fill(_rgba(rgb, alpha), rect)
            if words:
                labels.append((cell, words, alpha > 95))
        screen.blit(layer, self.rect.topleft)
        for cell, words, dark in labels:
            surface = self.cell_font.render(words, True, t.SEA_INK if dark else t.TEXT)
            screen.blit(surface, surface.get_rect(center=self.cells[cell].center))

    def draw_grid(self, screen, labels: bool = True) -> None:
        hook = _hook("grid")
        if hook:
            return hook(self, screen, labels)
        screen.blit(self._grid, self.rect.topleft)
        if not labels:
            return
        for c in range(self.size):
            t.text(screen, chr(65 + c), (self.cells[c].centerx, self.rect.y - 16), t.FAINT,
                   t.CAPTION, True, "center")
        for r in range(self.size):
            t.text(screen, str(r + 1), (self.rect.x - 18, self.cells[r * self.size].centery),
                   t.FAINT, t.CAPTION, True, "center")

    def draw_ships(self, screen, layout, board, show_all: bool, now: int | None = None) -> None:
        hook = _hook("ships")
        if hook:
            return hook(self, screen, layout, board, show_all, now)
        p = round(self.pitch)
        for ship in layout:
            cells = sorted(ship.cells)
            sunk = all(board[c] is CellState.SUNK for c in cells)
            if not sunk and not show_all:
                continue
            vertical = len(cells) > 1 and cells[1] - cells[0] != 1
            at = self.cells[cells[0]].topleft
            age = self.sinking(cells, sunk, now)
            if age is not None:                                  # going down
                self.draw_sinking(screen, cells, p, vertical, age)
                continue
            image = ship_image(len(cells), p, "sunk" if sunk else "afloat", vertical)
            if not sunk:
                image = image.copy()
                image.set_alpha(120)                             # a hidden ship, shown faintly
            screen.blit(image, at)

    SINK_MS = 1100

    def sinking(self, cells, sunk: bool, now) -> int | None:
        """Milliseconds since this ship sank, while it is still going down (else None).
        Ships already sunk the first time the board is drawn do not sink again."""
        if now is None:
            return None
        known = self.__dict__.setdefault("_sunk_at", {})
        first = self.__dict__.setdefault("_first_draw", now)
        key = tuple(cells)
        if not sunk:
            known.pop(key, None)
            return None
        if key not in known:
            known[key] = -10 ** 9 if now == first else now
        age = now - known[key]
        return age if 0 <= age < self.SINK_MS else None

    def draw_sinking(self, screen, cells, p: int, vertical: bool, age: int) -> None:
        """The hull settles and darkens; bubbles rise along it; a ring spreads."""
        k = age / self.SINK_MS
        at = self.cells[cells[0]]
        afloat = ship_image(len(cells), p, "afloat", vertical).copy()
        sunk = ship_image(len(cells), p, "sunk", vertical).copy()
        drop = round(3 * k)
        afloat.set_alpha(round(255 * (1 - k) ** 1.5))
        sunk.set_alpha(round(255 * min(1.0, k * 1.6)))
        screen.blit(sunk, (at.x, at.y + drop))
        screen.blit(afloat, (at.x, at.y + drop))
        rng = random.Random(cells[0] * 31 + len(cells))
        for _ in range(4 * len(cells)):
            c = self.cells[rng.choice(cells)]
            start = rng.uniform(0, .6)
            j = (k - start) / .4
            if 0 < j < 1:
                x = c.x + rng.uniform(.2, .8) * c.w
                y = c.centery - j * c.h * .55
                r = max(1.5, self.pitch * rng.uniform(.03, .06) * (1 + j))
                gfx.draw.circle(screen, _rgba(t.FOAM, round(200 * (1 - j))), (x, y), r, 1)
        box = pygame.Rect(at.topleft, (p * (1 if vertical else len(cells)), p * (len(cells) if vertical else 1)))
        ring = gfx.Surface(box.inflate(40, 40).size, pygame.SRCALPHA)
        inner = ring.get_rect().inflate(-40 + round(30 * k), -40 + round(30 * k))
        gfx.draw.rect(ring, _rgba(t.FOAM, round(110 * (1 - k))), inner, 2, border_radius=round(p * .4))
        screen.blit(ring, box.inflate(40, 40).topleft)

    def draw_pegs(self, screen, board, now: int) -> None:
        hook = _hook("pegs")
        if hook:
            return hook(self, screen, board, now)
        p = self.pitch
        for cell, state in enumerate(board):
            if state is CellState.UNKNOWN:
                continue
            cx, cy = self.cells[cell].center
            if state is CellState.MISS:
                gfx.draw.circle(screen, "#5f8aa3", (cx, cy), round(p * 0.3), 1)    # splash ring
                gfx.draw.circle(screen, t.PEG, (cx, cy), max(3, round(p * 0.12)))
                gfx.draw.circle(screen, "#9fb3bf", (cx, cy), max(3, round(p * 0.12)), 1)
                continue
            if state is CellState.HIT:                           # still burning
                flicker = 0.75 + 0.25 * math.sin(now / 90 + cell * 1.7)
                for color, scale in (("#ff8a3d", 0.42), ("#ffcf5a", 0.28)):
                    h = p * scale * flicker
                    gfx.draw.polygon(screen, color, [(cx - h * 0.45, cy), (cx, cy - h * 1.2),
                                                        (cx + h * 0.45, cy)])
            radius = max(4, round(p * (0.16 if state is CellState.HIT else 0.13)))
            gfx.draw.circle(screen, t.HIT_RIM, (cx, cy), radius + 2)
            gfx.draw.circle(screen, t.HIT, (cx, cy), radius)
            gfx.draw.circle(screen, "#ff9b87", (cx - radius // 3, cy - radius // 3),
                               max(1, radius // 3))

    def draw_fresh(self, screen, cell: int, age_ms: int, hit: bool) -> None:
        """A splash (miss) or burst (hit) spreading from the newest shot."""
        hook = _hook("fresh")
        if hook:
            return hook(self, screen, cell, age_ms, hit)
        if cell is None or not 0 <= age_ms < 500:
            return
        f = age_ms / 500
        layer = gfx.Surface(self.rect.size, pygame.SRCALPHA)
        cx, cy = self.cells[cell].move(-self.rect.x, -self.rect.y).center
        color = t.rgb(t.BURST) if hit else t.rgb(t.FOAM)
        gfx.draw.circle(layer, (*color, round(200 * (1 - f))), (cx, cy),
                           round(self.pitch * (0.2 + 0.5 * f)), 2)
        screen.blit(layer, self.rect.topleft)

    def draw_target(self, screen, cell, color=None) -> None:
        """Brass corner brackets: where the next shot goes."""
        if cell is None:
            return
        color = t.ACCENT if color is None else color
        hook = _hook("target")
        if hook:
            return hook(self, screen, cell, color)
        r = self.cells[cell].inflate(-4, -4)
        arm, w = max(5, round(self.pitch * 0.24)), 3 if self.pitch > 40 else 2
        corners = (((r.left, r.top), (1, 1)), ((r.right - 1, r.top), (-1, 1)),
                   ((r.left, r.bottom - 1), (1, -1)), ((r.right - 1, r.bottom - 1), (-1, -1)))
        for edge, width in ((t.SEA_INK, w + 2), (color, w)):
            for (x, y), (dx, dy) in corners:
                gfx.draw.line(screen, edge, (x, y), (x + dx * arm, y), width)
                gfx.draw.line(screen, edge, (x, y), (x, y + dy * arm), width)

    def draw_hover(self, screen, cell) -> None:
        hook = _hook("hover")
        if hook:
            return hook(self, screen, cell)
        if cell is None:
            return
        layer = gfx.Surface(self.cells[cell].size, pygame.SRCALPHA)
        layer.fill(_rgba(t.FOAM, 40))
        screen.blit(layer, self.cells[cell].topleft)

    def cell_at(self, pos):
        for cell, rect in enumerate(self.cells):
            if rect.collidepoint(pos):
                return cell
        return None

    # --- everything --------------------------------------------------------------

    def draw(self, screen, board, layout, now: int, *, show_ships=False, overlay=None,
             target=None, hover=None, fresh=None, frame=None, last=None) -> None:
        """``fresh``: (cell, age in ms, was a hit) of the newest shot."""
        self.draw_sea(screen, now, frame)
        if overlay:
            self.draw_wash(screen, overlay)
        self.draw_grid(screen)
        self.draw_ships(screen, layout, board, show_ships, now)
        self.draw_hover(screen, hover)
        self.draw_pegs(screen, board, now)
        if last is not None:
            hook = _hook("last")
            if hook:
                hook(self, screen, last)
            else:
                gfx.draw.rect(screen, t.ACCENT, self.cells[last].inflate(-3, -3), 1)
        if fresh:
            self.draw_fresh(screen, *fresh)
        self.draw_target(screen, target)


_BAND_WAVES = [(random.Random(i).uniform(0, 1), random.Random(i * 31).uniform(0.15, 0.9),
                random.Random(i * 7).uniform(14, 30), random.Random(i * 3).uniform(6, 14))
               for i in range(46)]


def sea_band(screen, rect, now: int) -> None:
    """A strip of sea with a ship crossing it slowly (the menu header)."""
    gfx.draw.rect(screen, t.SEA, rect)
    layer = gfx.scratch(rect.size)
    for fx, fy, w, speed in _BAND_WAVES:
        x = (fx * rect.w + now / 1000 * speed) % (rect.w + w) - w
        y = fy * rect.h + math.sin(now / 800 + fx * 9) * 1.5
        gfx.draw.arc(layer, _rgba(t.FOAM, 40), (x, y, w, w * 0.4), 0.35, math.pi - 0.35, 1)
    ship = ship_surface(5, 30)
    span = rect.w + ship.get_width()
    x = (now / 1000 * 18) % span - ship.get_width()          # about a minute per crossing
    y = rect.bottom - ship.get_height() - 8
    for k in range(1, 5):                                    # wake: fading foam behind the stern
        gfx.draw.arc(layer, _rgba(t.FOAM, 70 - 14 * k),
                        (x - 14 * k, y + 15 - 3 * k, 14, 6 * k), math.pi / 2, 3 * math.pi / 2, 1)
    screen.blit(layer, rect.topleft)
    screen.blit(ship, (rect.x + x, rect.y + y))
    gfx.draw.line(screen, t.SEA_DARK, (rect.x, rect.bottom - 1), (rect.right, rect.bottom - 1), 2)


_SCENE_WAVES = [(random.Random(i).uniform(0, 1), random.Random(i * 31).uniform(0, 1),
                 random.Random(i * 7).uniform(16, 34), random.Random(i * 3).uniform(5, 12))
                for i in range(160)]


def sea_scene(screen, rect, now: int, fleet=((5, 0.10, 16), (3, 0.52, -11), (4, 0.80, 9))) -> None:
    """The title screen: open sea with ships under way. ``fleet``: (length, height as a
    fraction of the rect, speed in px/s; negative sails right to left)."""
    hook = _hook("sea_scene")
    if hook:
        return hook(screen, rect, now, fleet)
    gfx.draw.rect(screen, t.SEA, rect)
    layer = gfx.scratch(rect.size)
    for fx, fy, w, speed in _SCENE_WAVES:
        x = (fx * rect.w + now / 1000 * speed) % (rect.w + w) - w
        y = fy * rect.h + math.sin(now / 800 + fx * 9) * 1.5
        gfx.draw.arc(layer, _rgba(t.FOAM, 36), (x, y, w, w * 0.4), 0.35, math.pi - 0.35, 1)
    screen.blit(layer, rect.topleft)
    for length, fy, speed in fleet:
        ship = ship_surface(length, 56)
        if speed < 0:
            ship = gfx.transform.flip(ship, True, False)
        span = rect.w + ship.get_width()
        x = (now / 1000 * abs(speed) + fy * 997) % span - ship.get_width()
        if speed < 0:
            x = rect.w - x - ship.get_width()
        y = rect.y + fy * rect.h
        wake = gfx.Surface((ship.get_width() + 60, ship.get_height()), pygame.SRCALPHA)
        for k in range(1, 6):                              # fading foam behind the stern
            stern = 60 - 12 * k if speed > 0 else ship.get_width() + 12 * (k - 1)
            gfx.draw.arc(wake, _rgba(t.FOAM, 80 - 14 * k),
                            (stern, 22 - 4 * k, 14, 8 * k), math.pi / 2, 3 * math.pi / 2, 1)
        screen.blit(wake, (rect.x + x - (60 if speed > 0 else 0), y))
        screen.blit(ship, (rect.x + x, y))
