"""The arcade look: 640 x 480 pixels on a curved CRT inside a cabinet.

Screens still lay out on the 960 x 720 grid, but the canvas is 640 x 480
real pixels with pixel fonts and no smoothing, from a 14-color palette. The
picture goes up by a whole number (2x on a 1080p screen) so every pixel stays
square, then gets scanlines, a phosphor glow, dark glass corners and a
reflection. Around it: the cabinet's side art, speaker grilles, a pulsing
1P START button and a coin door.
"""

from __future__ import annotations

import math
import random

import pygame

from ... import theme as t
from ...env import CellState
from .. import gfx
from . import HEIGHT, WIDTH, Layer, Layout, Skin, font_file

INK = (8, 10, 30)
NAVY = (18, 24, 66)
NAVY_HI = (30, 40, 100)
DEEP = (24, 48, 128)
SEA = (34, 82, 196)
SEA_LT = (60, 130, 236)
CYAN = (110, 210, 255)
WHITE = (244, 244, 236)
GRAY = (124, 130, 150)
MUTED = (178, 184, 206)
DARK = (54, 58, 86)
YELLOW = (255, 214, 64)
YELLOW_HI = (255, 236, 140)
ORANGE = (255, 124, 40)
RED = (226, 44, 58)
GREEN = (92, 222, 104)
PINK = (255, 120, 170)

PX = 1.5                      # one screen pixel, in game units

TOKENS = dict(
    BG=INK, SURFACE=NAVY, SURFACE_HOVER=NAVY_HI, BORDER=GRAY, TEXT=WHITE, MUTED=MUTED, FAINT=GRAY,
    ACCENT=YELLOW, ACCENT_HOVER=YELLOW_HI, ON_ACCENT=INK, WARN=ORANGE, P2=CYAN, P2_DARK=(16, 50, 80),
    VEIL=INK, KEY=NAVY, KEY_EDGE=WHITE, KEY_TEXT=WHITE, EMBLEM_BG=INK, LIP=ORANGE,
    LOGO=YELLOW, LOGO_SHADE=INK, ROW_ON=YELLOW,
    FAMILY_RULES=ORANGE, FAMILY_PLANNER=CYAN, FAMILY_TABLE=GREEN, FAMILY_NETWORK=PINK,
    SEA=DEEP, SEA_DARK=NAVY, FOAM=CYAN, HIT=RED, HIT_RIM=YELLOW, PEG=WHITE,
    HULL=GRAY, HULL_SHADE=DARK, DECK=MUTED, SCORCHED=DARK, HEAT=YELLOW, INFO=PINK, GOOD=GREEN,
    SHADOW=INK, SHADE=INK, BAND=NAVY, STRIP=INK, DEEP=INK, TOOLTIP=INK, GRID_LINE=SEA_LT,
    SEA_INK=INK, ON_ACCENT_DIM=ORANGE, GLINT=WHITE,
    SHELL=WHITE, SHELL_TRAIL=YELLOW, SHELL_CORE=WHITE,
    SPLASH=WHITE, SPLASH_MID=CYAN, SPLASH_DEEP=SEA_LT,
    FIRE=YELLOW, EMBER=ORANGE, SMOKE=GRAY, BLAST=RED, BURST=ORANGE,
    LEFT_TINT=(70, 50, 10), RIGHT_TINT=(14, 46, 90),
    RADIUS_SM=0, RADIUS=0,
)


def _pixel_font(size: int, bold: bool, role: str):
    """A pixel face at a size it was drawn for (8, 16, 24 or 32 pixels)."""
    phys = size * gfx.SCALE
    if role == "display" or (bold and size >= 28):
        px = 32 if phys >= 52 else 24 if phys >= 36 else 16
        return font_file("PressStart2P-Regular", px)
    if bold and size >= 16:
        return font_file("PressStart2P-Regular", 16 if phys >= 20 else 8)
    big = phys >= 13
    return font_file("Silkscreen-Bold" if bold else "Silkscreen-Regular", 16 if big else 8)


class Retro(Skin):
    name = "retro"
    tokens = TOKENS
    pixel = True
    tracking = .4                 # pixel faces are wide already: letter-spacing shrinks
    CANVAS = (640, 480)

    def __init__(self):
        self._static: dict = {}
        self._big: dict = {}

    def font(self, size: int, bold: bool, role: str) -> gfx.Font:
        return gfx.Font(_pixel_font(size, bold, role), gfx.SCALE, antialias=False)

    # --- the cabinet ---------------------------------------------------------------------------

    def layout(self, window) -> Layout:
        w, h = window
        u = h / 1080
        cw, ch = self.CANVAS
        avail_w, avail_h = w - 2 * round(300 * u), h - round(120 * u)
        best = min(avail_w / cw, avail_h / ch)
        zoom = math.floor(best)
        if zoom < 1:                                      # a small window: 1x if it fits at all
            zoom = 1 if w >= cw and h >= ch else min(w / cw, h / ch)
        elif best - zoom > .35:                           # whole pixels would waste the screen:
            zoom = round(best, 3)                         # go between, drawn sharp (see layers)
        size = (round(cw * zoom), round(ch * zoom))
        dest = pygame.Rect((w - size[0]) // 2, (h - size[1]) // 2, *size)
        return Layout(window, cw / WIDTH, (cw, ch), dest, zoom)

    def frame(self, app, layout: Layout) -> list[Layer]:
        w, h = layout.window
        out = [Layer("cab", self._cabinet(layout), pygame.Rect(0, 0, w, h), blend="opaque", static=True)]
        u = h / 1080
        side = layout.dest.x - round(40 * u)
        if side >= 160:
            button = self._start_button(u, app.now)
            out.append(Layer("cab-start", button, button.get_rect(center=(side // 2, round(940 * u)))))
            coin = self._coin(u, app.now)
            out.append(Layer("cab-coin", coin, coin.get_rect(midtop=(w - side // 2, round(820 * u)))))
        return out

    def layers(self, app, layout: Layout, canvas, offset) -> list[Layer]:
        """Between whole sizes the canvas goes up by the next whole number with hard
        pixels first; the window then only shrinks it a little, smoothly."""
        if layout.zoom == int(layout.zoom) or layout.zoom < 1:
            return super().layers(app, layout, canvas, offset)
        k = math.ceil(layout.zoom)
        big = self._big.get(k)
        size = (canvas.get_width() * k, canvas.get_height() * k)
        if big is None or big.get_size() != size:
            big = self._big[k] = pygame.Surface(size)
        pygame.transform.scale(canvas, size, big)
        out = self.frame(app, layout)
        u = layout.unit
        dest = layout.dest.move(round(offset[0] * u), round(offset[1] * u))
        out.append(Layer("canvas", big, dest, smooth=True, blend="opaque"))
        return out + self.over(app, layout)

    def over(self, app, layout: Layout) -> list[Layer]:
        d = layout.dest
        out = [Layer("crt-bloom", self._bloom(app), d, smooth=True, blend="add")]
        roll = self._roll(d.w, max(8, d.h // 12))
        y = d.y + int(app.now * d.h * .12) % (d.h + roll.get_height() * 3) - roll.get_height()
        out.append(Layer("crt-roll", roll, pygame.Rect(d.x, y, d.w, roll.get_height()), static=True))
        out.append(Layer("crt-glass", self._glass(d.size, layout.zoom), d, static=True))
        return out

    def _bloom(self, app) -> pygame.Surface:
        """Phosphor glow: the picture, very blurred, added back on top."""
        raw = gfx.raw(app.canvas)
        small = pygame.transform.smoothscale(raw, (raw.get_width() // 6, raw.get_height() // 6))
        small = pygame.transform.smoothscale(small, (small.get_width() // 2, small.get_height() // 2))
        small.fill((52, 52, 60), special_flags=pygame.BLEND_RGB_MULT)
        return small

    def _roll(self, w, h) -> pygame.Surface:
        key = ("roll", w, h)
        if key not in self._static:
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            for i in range(h):
                s.fill((255, 255, 255, round(9 * math.sin(math.pi * i / h))), (0, i, w, 1))
            self._static[key] = s
        return self._static[key]

    def _glass(self, size, zoom) -> pygame.Surface:
        """Scanlines, darker corners, the rounded glass edge and a reflection: one picture."""
        key = ("glass", size, zoom)
        if key in self._static:
            return self._static[key]
        w, h = size
        s = pygame.Surface(size, pygame.SRCALPHA)
        if zoom >= 1.5:                                   # a dark line under every row of pixels
            rows = round(h / zoom)
            for i in range(rows):
                bottom = round((i + 1) * zoom)
                s.fill((0, 0, 0, 105), (0, bottom - 1, w, 1))
                if zoom >= 2.8:
                    s.fill((0, 0, 0, 40), (0, bottom - 2, w, 1))
        small = pygame.Surface((64, 48), pygame.SRCALPHA)  # vignette, smoothed up
        for y in range(48):
            for x in range(64):
                d = math.hypot((x - 31.5) / 32, (y - 23.5) / 24)
                small.set_at((x, y), (0, 0, 0, max(0, min(150, round(170 * (d - .62) * 2.2)))))
        s.blit(pygame.transform.smoothscale(small, size), (0, 0))
        r = max(8, round(h * .045))                        # the tube's rounded corners
        corners = pygame.Surface(size, pygame.SRCALPHA)
        corners.fill((4, 4, 8, 255))
        pygame.draw.rect(corners, (0, 0, 0, 0), corners.get_rect(), border_radius=r)
        s.blit(corners, (0, 0))
        glare = pygame.Surface(size, pygame.SRCALPHA)
        span = round(h * .3)
        for i in range(span):
            a = round(14 * (1 - i / span))
            pygame.draw.line(glare, (255, 255, 255, a), (0, span - i), (span - i + round(w * .24), 0), 2)
        s.blit(glare, (0, 0))
        self._static[key] = s
        return s

    def _cabinet(self, layout: Layout) -> pygame.Surface:
        key = ("cab", layout.window, tuple(layout.dest))
        if key in self._static:
            return self._static[key]
        w, h = layout.window
        u = h / 1080
        s = pygame.Surface((w, h))
        for y in range(h):                                 # the cabinet's painted sides
            k = y / h
            s.fill((round(14 + 10 * k), round(10 + 6 * k), round(36 + 30 * k)), (0, y, w, 1))
        d = layout.dest
        side = d.x - round(40 * u)
        if side >= 160:
            for x0, left in ((0, True), (w - side, False)):
                for i, col in enumerate((YELLOW, ORANGE, RED, PINK)):     # stripes up the side
                    y0 = round((760 + i * 34) * u)
                    pts = [(x0, y0), (x0 + side, y0 - round(200 * u)), (x0 + side, y0 - round(176 * u)),
                           (x0, y0 + round(24 * u))]
                    pygame.draw.polygon(s, col, pts)
                cx = x0 + side // 2
                for row in range(6):                       # speaker grille
                    for col in range(7):
                        p = (cx - round(72 * u) + round(col * 24 * u), round(70 * u) + round(row * 22 * u))
                        pygame.draw.circle(s, (4, 4, 8), p, max(2, round(6 * u)))
                        pygame.draw.circle(s, (40, 34, 60), (p[0], p[1] - 1), max(2, round(6 * u)), 1)
                if left:
                    f = font_file("PressStart2P-Regular", max(8, round(40 * u) // 8 * 8))
                    img = pygame.transform.rotate(f.render("BATTLESHIP", False, YELLOW), 90)
                    edge = pygame.transform.rotate(f.render("BATTLESHIP", False, INK), 90)
                    pos = img.get_rect(center=(cx, round(470 * u)))
                    step = max(2, round(4 * u))
                    for dx, dy in ((-step, 0), (step, 0), (0, step), (0, -step), (step + 2, step + 2)):
                        s.blit(edge, pos.move(dx, dy))
                    s.blit(img, pos)
        bezel = d.inflate(round(80 * u), round(80 * u))
        pygame.draw.rect(s, (6, 6, 9), bezel, border_radius=round(34 * u))
        pygame.draw.rect(s, (46, 44, 60), bezel, max(2, round(3 * u)), border_radius=round(34 * u))
        pygame.draw.rect(s, (2, 2, 4), d.inflate(round(14 * u), round(14 * u)), border_radius=round(40 * u))
        self._static[key] = s
        if len(self._static) > 12:
            self._static.clear()
        return s

    def _start_button(self, u, now) -> pygame.Surface:
        r = max(12, round(44 * u))
        s = pygame.Surface((r * 3, r * 3 + round(40 * u)), pygame.SRCALPHA)
        c = (r * 3 // 2, r * 3 // 2 - round(10 * u))
        glow = .5 + .5 * math.sin(now * 5)
        pygame.draw.circle(s, (20, 14, 6), (c[0] + 4, c[1] + 6), r + 2)
        pygame.draw.circle(s, (round(150 + 105 * glow), round(120 + 94 * glow), 30), c, r)
        pygame.draw.circle(s, (255, 244, 180), (c[0] - r // 4, c[1] - r // 3), max(2, r // 4))
        f = font_file("PressStart2P-Regular", 8 if u < 1.4 else 16)
        lab = f.render("1P START", False, WHITE)
        s.blit(lab, lab.get_rect(midtop=(c[0], c[1] + r + round(12 * u))))
        return s

    def _coin(self, u, now) -> pygame.Surface:
        door = pygame.Rect(0, 0, round(180 * u), round(210 * u))
        s = pygame.Surface(door.size, pygame.SRCALPHA)
        pygame.draw.rect(s, (30, 30, 38), door, border_radius=round(8 * u))
        pygame.draw.rect(s, (70, 70, 84), door, max(2, round(3 * u)), border_radius=round(8 * u))
        for i in range(2):
            slot = pygame.Rect(round((30 + i * 70) * u), round(40 * u), round(50 * u), round(70 * u))
            on = int(now * 2 + i) % 2 == 0
            pygame.draw.rect(s, (200, 30, 40) if on else (90, 16, 22), slot, border_radius=round(6 * u))
            pygame.draw.rect(s, (12, 12, 16), slot.inflate(-round(34 * u), -round(16 * u)),
                             border_radius=round(3 * u))
        f = font_file("PressStart2P-Regular", 8)
        s.blit(f.render("INSERT", False, WHITE), f.render("INSERT", False, WHITE).get_rect(
            midtop=(door.centerx, round(136 * u))))
        s.blit(f.render("COIN 25", False, YELLOW), f.render("COIN 25", False, YELLOW).get_rect(
            midtop=(door.centerx, round(160 * u))))
        return s

    # --- screen changes: tiles flip to black and back ----------------------------------------

    def fade(self, canvas, x: float) -> None:
        k = 1 - abs(2 * x - 1)
        if k <= 0:
            return
        tile = 24
        for row in range(HEIGHT // tile):
            for col in range(WIDTH // tile):
                order = BAYER[(row % 4) * 4 + col % 4] / 16
                sweep = col / (WIDTH // tile) * .35
                if order * .65 + sweep < k * 1.0:
                    canvas.fill(INK, (col * tile, row * tile, tile, tile))

    # --- widgets ---------------------------------------------------------------------------------

    def w_backdrop(self, surf, now, dim, fleet) -> None:
        surf.blit(self._sky(dim), (0, 0))
        horizon = 300
        for i, row in enumerate(range(horizon + 12, HEIGHT, 18)):       # wave dashes drift
            off = (now * 24 * (1 + i % 3)) % 48
            color = SEA if i % 2 else SEA_LT
            for x in range(-48, WIDTH, 48):
                surf.fill(color, (x + off, row, 18, PX))
        rng = random.Random(3)
        for _ in range(46):                                              # twinkling stars
            x, y = rng.randrange(WIDTH), rng.randrange(horizon - 60)
            if (int(now * 2) + x) % 7:
                surf.fill(WHITE if rng.random() < .3 else GRAY, (x, y, PX, PX))
        if dim > 160:
            veil = _veil(dim)
            surf.blit(veil, (0, 0))

    @gfx.cached(maxsize=6)
    def _sky(self, dim):
        s = gfx.Surface((WIDTH, HEIGHT))
        horizon = 300
        bands = [INK, NAVY, (26, 30, 84), (40, 36, 104)]
        for i, col in enumerate(bands):
            s.fill(col, (0, i * horizon / 4, WIDTH, horizon / 4 + 1))
        s.fill(DEEP, (0, horizon, WIDTH, HEIGHT - horizon))
        for x, y, wd in ((700, 270, 156), (742, 248, 42), (766, 230, 9)):   # a ship on the horizon
            s.fill(INK, (x, y, wd, 300 - y))
        return s

    def w_header(self, surf, title, step, now, enter) -> None:
        x = 48 + (1 - min(1.0, enter * 1.4)) * -90
        f = t.font(30, True)
        img = f.render(title.upper(), False, YELLOW)
        shadow = f.render(title.upper(), False, INK)
        surf.blit(shadow, (x + 3, 39))
        surf.blit(img, (x, 36))
        for i in range(0, 120, 12):
            surf.fill(ORANGE, (x + i, 36 + img.get_height() + 8, 7.5, 3))
        if step:
            tag = t.font(13).render(step.upper(), False, CYAN)
            surf.blit(tag, tag.get_rect(topright=(WIDTH - 48, 48)))

    def w_keycap(self, surf, rect, key) -> None:
        surf.fill(INK, rect.move(PX * 2, PX * 2))
        surf.fill(NAVY, rect)
        gfx.draw.rect(surf, WHITE, rect, 1)
        if key and not all(ch in "↑↓←→⌫ " for ch in key):
            img = t.font(12).render(key, False, WHITE)
            surf.blit(img, img.get_rect(center=rect.center))

    def w_panel(self, surf, rect, alpha, border) -> None:
        _box(surf, rect, NAVY, WHITE if t.rgb(border) == YELLOW else border, alpha)

    def w_button(self, surf, rect, words, focused, primary, enabled) -> None:
        room = rect.w - 16                               # big pixel letters, small if they overflow
        size = t.BODY if t.font(t.BODY, True).size(words)[0] <= room else 11
        if not enabled:
            gfx.frame(surf, DARK, rect)
            t.text(surf, words, rect.center, GRAY, size, True, "center", width=room)
            return
        if primary:
            surf.fill(INK, rect.move(PX * 2, PX * 2))
            surf.fill(YELLOW_HI if focused else YELLOW, rect)
            surf.fill(ORANGE, (rect.x, rect.bottom - PX * 2, rect.w, PX * 2))
            t.text(surf, words, rect.center, INK, size, True, "center", width=room)
        else:
            _box(surf, rect, NAVY_HI if focused else NAVY, YELLOW if focused else GRAY)
            t.text(surf, words, rect.center, YELLOW if focused else WHITE, size, True, "center",
                   width=room)
        if focused:
            _cursor(surf, rect.x - 14, rect.centery)

    def w_chip(self, surf, rect, label, color, fill) -> None:
        if fill:
            surf.fill(fill, rect)
        gfx.draw.rect(surf, color, rect, 1)
        surf.blit(label, label.get_rect(center=rect.center))

    def w_bar(self, surf, rect, fraction, color, track) -> None:
        surf.fill(INK, rect)
        n = max(4, rect.w // 9)
        seg = rect.w / n
        lit = round(n * max(0.0, min(1.0, fraction)))
        for i in range(n):
            surf.fill(color if i < lit else DARK, (rect.x + i * seg, rect.y, seg - PX, rect.h))

    def w_pips(self, surf, pos, total, alive, color, dead, size) -> None:
        x, y = pos
        for i in range(total):
            surf.fill(color if i < alive else dead, (x + i * (size * 2 + 4), y, size * 2, size))

    def w_highlight(self, surf, rect, now) -> None:
        surf.fill(DEEP, rect)
        gfx.draw.rect(surf, SEA_LT, rect, 1)
        if int(now * 3) % 2 == 0:
            _cursor(surf, rect.x + 8, rect.centery)

    def w_outline(self, surf, rect, color) -> None:
        gfx.frame(surf, WHITE, rect)
        gfx.frame(surf, INK, rect, 1)

    def w_focus(self, surf, rect) -> None:
        gfx.frame(surf, YELLOW, rect)

    # --- the boards ------------------------------------------------------------------------------

    def b_sea(self, art, screen, now, frame) -> None:
        art._now = now
        outer = art.rect.inflate(9, 9)
        screen.fill(INK, outer.move(4, 4))
        screen.fill(NAVY, outer)
        gfx.draw.rect(screen, frame or WHITE, outer, 2 if frame else 1)
        screen.fill(DEEP, art.rect)
        step = max(12, art.pitch / 3)
        y, i = art.rect.y + step / 2, 0
        while y < art.rect.bottom - 2:
            off = (now / 1000 * 10 * (1 + i % 3)) % (step * 2)
            x = art.rect.x - step * 2 + off
            while x < art.rect.right:
                a, b = max(x, art.rect.x), min(x + step * .5, art.rect.right)
                if b > a:
                    screen.fill(SEA if i % 2 else SEA_LT, (a, y, b - a, PX))
                x += step * 2
            y += step
            i += 1

    def b_grid(self, art, screen, labels) -> None:
        n = art.size
        for i in range(1, n):
            x = art.rect.x + round(i * art.pitch)
            y = art.rect.y + round(i * art.pitch)
            for k in range(0, art.rect.h, 6):              # dotted lines
                screen.fill(SEA_LT, (x, art.rect.y + k, PX, PX * 2))
                screen.fill(SEA_LT, (art.rect.x + k, y, PX * 2, PX))
        if not labels:
            return
        f = t.font(12)
        for c in range(n):
            img = f.render(chr(65 + c), False, GRAY)
            screen.blit(img, img.get_rect(midbottom=(art.cells[c].centerx, art.rect.y - 10)))
        for r in range(n):
            img = f.render(str(r + 1), False, GRAY)
            screen.blit(img, img.get_rect(midright=(art.rect.x - 12, art.cells[r * n].centery)))

    def b_ship(self, length, pitch, style):
        w, h = length * pitch, pitch
        s = gfx.Surface((w, h), pygame.SRCALPHA)
        sunk = style == "sunk"
        pad = max(PX * 2, round(pitch * .2))
        body = pygame.Rect(PX * 2, pad, w - PX * 4, h - 2 * pad)
        hull, top, dot = (DARK, GRAY, RED) if sunk else (GRAY, WHITE, DARK)
        s.fill(INK, body.inflate(PX * 2, PX * 2))
        s.fill(hull, body)
        s.fill(top, (body.x, body.y, body.w, PX))
        bow = pygame.Rect(body.right - pitch * .3, body.y + PX * 2, pitch * .3, body.h - PX * 4)
        s.fill(INK, (bow.right - PX * 2, body.y, PX * 2, PX * 2))
        s.fill(INK, (bow.right - PX * 2, body.bottom - PX * 2, PX * 2, PX * 2))
        for i in range(length):
            cx = i * pitch + pitch / 2
            s.fill(dot, (cx - PX * 2, h / 2 - PX * 2, PX * 4, PX * 4))
        tower = pygame.Rect(0, 0, pitch * .3, body.h * .5)
        tower.center = (w * (.42 if length <= 2 else .55), h / 2)
        s.fill(top if not sunk else GRAY, tower)
        return s

    def b_pegs(self, art, screen, board, now) -> None:
        p = art.pitch
        q = max(PX, round(p * .05 / PX) * PX)              # the size of one "big pixel"
        for cell, state in enumerate(board):
            if state is CellState.UNKNOWN:
                continue
            cx, cy = art.cells[cell].center
            if state is CellState.MISS:
                screen.fill(WHITE, (cx - q, cy - q, q * 2, q * 2))
                for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
                    screen.fill(CYAN, (cx + dx * q - q / 2, cy + dy * q - q / 2, q, q))
                continue
            if state is CellState.HIT:                     # a two-frame flame
                f = (int(now / 100) + cell) % 2
                screen.fill(RED, (cx - 3 * q, cy - 2 * q, 6 * q, 5 * q))
                screen.fill(ORANGE, (cx - 2 * q, cy - (4 + f) * q, 4 * q, 4 * q))
                screen.fill(YELLOW, (cx - q, cy - (5 + f) * q, 2 * q, 3 * q))
            else:
                screen.fill(INK, (cx - 3 * q, cy - 3 * q, 6 * q, 6 * q))
                screen.fill(RED, (cx - 2 * q, cy - 2 * q, 4 * q, 4 * q))

    def b_fresh(self, art, screen, cell, age, hit) -> None:
        if cell is None or not 0 <= age < 480:
            return
        step = int(age / 120)                               # four hard steps outward
        r = art.cells[cell].inflate(step * art.pitch * .25, step * art.pitch * .25)
        gfx.draw.rect(screen, ORANGE if hit else WHITE, r, 2)

    def b_target(self, art, screen, cell, color) -> None:
        if int(getattr(art, "_now", 0) / 250) % 2:
            return
        r = art.cells[cell].inflate(-PX * 4, -PX * 4)
        arm = max(6, art.pitch * .25)
        for (x, y, dx, dy) in ((r.x, r.y, 1, 1), (r.right - PX * 2, r.y, -1, 1),
                               (r.x, r.bottom - PX * 2, 1, -1), (r.right - PX * 2, r.bottom - PX * 2, -1, -1)):
            screen.fill(color, (min(x, x + arm * dx), y, arm, PX * 2))
            screen.fill(color, (x, min(y, y + arm * dy), PX * 2, arm))

    def b_hover(self, art, screen, cell) -> None:
        if cell is None:
            return
        r = art.cells[cell]
        for k in range(0, r.w, 6):
            screen.fill(WHITE, (r.x + k, r.y + PX, PX * 2, PX))
            screen.fill(WHITE, (r.x + k, r.bottom - PX * 2, PX * 2, PX))
        for k in range(0, r.h, 6):
            screen.fill(WHITE, (r.x + PX, r.y + k, PX, PX * 2))
            screen.fill(WHITE, (r.right - PX * 2, r.y + k, PX, PX * 2))

    def b_last(self, art, screen, cell) -> None:
        r = art.cells[cell].inflate(-PX * 2, -PX * 2)
        for x, y in ((r.x, r.y), (r.right - PX * 3, r.bottom - PX * 3)):
            screen.fill(YELLOW, (x, y, PX * 3, PX * 3))

    def b_sea_scene(self, screen, rect, now, fleet) -> None:
        screen.fill(DEEP, rect)
        for i, row in enumerate(range(rect.y + 10, rect.bottom, 18)):
            off = (now / 1000 * 24 * (1 + i % 3)) % 48
            for x in range(rect.x - 48, rect.right, 48):
                screen.fill(SEA if i % 2 else SEA_LT, (x + off, row, 18, PX))


BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5]


def _box(surf, rect, fill, edge, alpha: int = 255) -> None:
    """An arcade window: a hard shadow, a light edge and a dark line inside it."""
    surf.fill(INK, rect.move(PX * 2, PX * 2))
    if alpha >= 250:
        surf.fill(fill, rect)
    else:
        layer = gfx.Surface(rect.size, pygame.SRCALPHA)
        layer.fill((*t.rgb(fill), alpha))
        surf.blit(layer, rect.topleft)
    gfx.frame(surf, edge, rect)
    gfx.frame(surf, INK, rect, 1)


def _cursor(surf, x, cy) -> None:
    """A blocky arrow pointing right."""
    for i in range(4):
        surf.fill(YELLOW, (x + i * PX, cy - (4 - i) * PX, PX, (4 - i) * 2 * PX))


@gfx.cached(maxsize=4)
def _veil(dim: int):
    v = gfx.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    v.fill((*INK, max(0, min(205, round((dim - 150) * 2.4)))))
    return v


SKIN = Retro()
