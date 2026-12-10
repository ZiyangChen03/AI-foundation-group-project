"""The standard look: the chart room, in a ship's-bridge console.

On a wide screen the 4:3 game sits between two brushed-steel wings with live
instruments: a compass that drifts with the swell, a sonar whose contacts are
the enemy ships still afloat, and signal bars that jump with the sound.
"""

from __future__ import annotations

import math
import random

import pygame

from ... import theme as t
from .. import gfx
from . import HEIGHT, WIDTH, Layer, Layout, Skin, font_sys

STEEL = (12, 21, 28)
BRASS = (227, 163, 59)
BRASS_DK = (120, 84, 30)
FOAM = (169, 184, 195)
FAINT = (90, 108, 120)
INK = (6, 10, 14)


def _label(surf, words, center, size, color=FAINT, spacing=.2, bold=True):
    """Spaced capitals centred on ``center`` (window pixels)."""
    f = font_sys(t.FAMILY, size, bold)
    glyphs = [f.render(ch, True, color) for ch in words]
    gap = round(size * spacing)
    width = sum(g.get_width() for g in glyphs) + gap * max(0, len(glyphs) - 1)
    x = center[0] - width // 2
    y = center[1] - f.get_height() // 2
    for g in glyphs:
        surf.blit(g, (x, y))
        x += g.get_width() + gap
    return pygame.Rect(center[0] - width // 2, y, width, f.get_height())


def _in_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def _rivet(s, x, y, u):
    r = max(2, round(6 * u))
    pygame.draw.circle(s, INK, (x + 1, y + 2), r)
    pygame.draw.circle(s, BRASS_DK, (x, y), r)
    pygame.draw.circle(s, BRASS, (x - 1, y - 1), max(1, r // 2))


class Default(Skin):
    name = "default"
    tokens: dict = {}

    def __init__(self):
        self._static = {}

    # --- between screens: a steel shutter with a brass edge wipes across ----------------

    def fade(self, canvas, x: float) -> None:
        slant = 110
        if x < .5:
            k = _in_out(x / .5)
            e = -slant + (WIDTH + 2 * slant) * k
            shape = [(0, 0), (e + slant, 0), (e, HEIGHT), (0, HEIGHT)]
        else:
            k = _in_out((x - .5) / .5)
            e = -slant + (WIDTH + 2 * slant) * k
            shape = [(e + slant, 0), (WIDTH, 0), (WIDTH, HEIGHT), (e, HEIGHT)]
        gfx.draw.polygon(canvas, (9, 15, 20), shape)
        top, bottom = (e + slant, 0), (e, HEIGHT)
        if 0 < k < 1:
            gfx.draw.line(canvas, BRASS_DK, (top[0] - 9, 0), (bottom[0] - 9, HEIGHT), 2)
            gfx.draw.line(canvas, BRASS, top, bottom, 4)

    # --- the console -------------------------------------------------------------------

    def frame(self, app, layout: Layout) -> list[Layer]:
        ww = layout.dest.x
        if ww < 90:                               # no room: plain bars
            return []
        w, h = layout.window
        status = app.status()
        out = []
        for side in (0, 1):
            wing = self._wing(side, ww, h).copy()
            self._instruments(wing, side, h / 1080, app.now, status, app.sound.level)
            x = 0 if side == 0 else w - ww
            out.append(Layer(f"wing{side}", wing, pygame.Rect(x, 0, ww, h)))
        return out

    def _wing(self, side: int, ww: int, h: int) -> pygame.Surface:
        key = (side, ww, h)
        if key in self._static:
            return self._static[key]
        u = h / 1080
        s = pygame.Surface((ww, h))
        rng = random.Random(side + 7)
        for y in range(h):                        # brushed steel, a little uneven
            c = 12 + rng.randrange(4) + (2 if y % 3 == 0 else 0)
            s.fill((c, c + 9, c + 16), (0, y, ww, 1))
        shade = pygame.Surface((ww, h), pygame.SRCALPHA)
        for i in range(ww):                       # darker toward the game, as if recessed
            k = i / ww if side == 0 else 1 - i / ww
            shade.fill((0, 0, 0, round(70 * k ** 2)), (i, 0, 1, h))
        s.blit(shade, (0, 0))
        inner = ww - 2 if side == 0 else 1
        pygame.draw.line(s, BRASS, (inner, 0), (inner, h), max(2, round(3 * u)))
        step = round(10 * u)
        rule = inner - step if side == 0 else inner + step
        pygame.draw.line(s, BRASS_DK, (rule, 0), (rule, h), 1)
        rx = round(30 * u) if side == 0 else ww - round(30 * u)
        for y in range(round(60 * u), h, round(160 * u)):
            _rivet(s, rx, y, u)
        cx = ww // 2
        _label(s, "HEADING" if side == 0 else "SONAR", (cx, round(118 * u)), max(9, round(15 * u)))
        _label(s, "SIGNAL", (cx, round(726 * u)), max(9, round(15 * u)))
        # a brass name plate near the foot of each wing
        plate = pygame.Rect(0, 0, min(ww - round(40 * u), round(170 * u)), round(36 * u))
        plate.center = (cx, round(990 * u))
        pygame.draw.rect(s, INK, plate.move(0, 2), border_radius=3)
        pygame.draw.rect(s, BRASS_DK, plate, border_radius=3)
        pygame.draw.rect(s, BRASS, plate, 1, border_radius=3)
        _label(s, "CHART ROOM" if side == 0 else "MK I · 2026", plate.center, max(8, round(14 * u)),
               (32, 22, 8), .18)
        # the instrument bezels, which do not move
        c = (cx, round(300 * u))
        r = round(min(90 * u, ww * .36))
        pygame.draw.circle(s, INK, (c[0] + 2, c[1] + 4), r + round(16 * u))
        pygame.draw.circle(s, (8, 14, 19), c, r + round(14 * u))
        pygame.draw.circle(s, BRASS_DK, c, r + round(14 * u), 2)
        pygame.draw.circle(s, BRASS, c, r + round(14 * u) - 3, 1)
        self._static[key] = s
        if len(self._static) > 8:
            self._static.pop(next(iter(self._static)))
        return s

    def _instruments(self, s, side, u, now, status, level):
        ww = s.get_width()
        cx = ww // 2
        c = (cx, round(300 * u))
        r = round(min(90 * u, ww * .36))
        if side == 0:
            heading = (274 + 9 * math.sin(now * .07) + 3 * math.sin(now * .31)) % 360
            self._compass(s, c, r, heading, u)
            _label(s, f"{int(heading) % 360:03d}°", (cx, round(430 * u)), max(10, round(24 * u)), BRASS, .08)
            mode = status.get("mode", "STANDBY")
            _label(s, mode, (cx, round(470 * u)), max(8, round(13 * u)), FOAM, .2)
        else:
            contacts = status.get("contacts")
            self._sonar(s, c, r, now, 2 if contacts is None else contacts, u)
            words = "NO CONTACTS" if contacts == 0 else f"{2 if contacts is None else contacts} CONTACTS"
            _label(s, words, (cx, round(430 * u)), max(9, round(16 * u)), FOAM, .14)
        # signal bars: a slow shimmer, jumping with the sound
        n, bw = 8, max(3, round(10 * u))
        gap = max(2, round(7 * u))
        x0 = cx - (n * bw + (n - 1) * gap) // 2
        base = round(706 * u)
        for i in range(n):
            wobble = .5 + .5 * math.sin(now * (2.1 + i * .37) + i * 1.3 + side)
            k = min(1.0, .25 + .35 * wobble + level * (.4 + .6 * math.sin(i * 1.7 + side) ** 2))
            hh = max(2, round(46 * u * k))
            lit = i < round(2 + 6 * min(1.0, .3 + level))
            s.fill(BRASS if lit else FAINT, (x0 + i * (bw + gap), base - hh, bw, hh))

    def _compass(self, s, c, r, heading, u):
        cx, cy = c
        pygame.draw.circle(s, (10, 17, 23), c, r)
        pygame.draw.circle(s, BRASS, c, r, 2)
        for d in range(0, 360, 10):
            a = math.radians(d - 90 - heading)
            long = d % 30 == 0
            inner = r - (14 if long else 7) * u
            pygame.draw.line(s, BRASS if long else FAINT, (cx + inner * math.cos(a), cy + inner * math.sin(a)),
                             (cx + r * math.cos(a), cy + r * math.sin(a)), 2 if long else 1)
        f = font_sys(t.FAMILY, max(9, round(20 * u)), True)
        for d, ch in ((0, "N"), (90, "E"), (180, "S"), (270, "W")):
            a = math.radians(d - 90 - heading)
            img = f.render(ch, True, BRASS if ch == "N" else FOAM)
            s.blit(img, img.get_rect(center=(cx + (r - 32 * u) * math.cos(a), cy + (r - 32 * u) * math.sin(a))))
        needle = r - 40 * u
        pygame.draw.polygon(s, BRASS, [(cx, cy - needle), (cx - 7 * u, cy), (cx + 7 * u, cy)])
        pygame.draw.polygon(s, FAINT, [(cx, cy + needle), (cx - 7 * u, cy), (cx + 7 * u, cy)])
        pygame.draw.circle(s, BRASS, c, max(2, round(6 * u)))

    def _sonar(self, s, c, r, now, contacts, u):
        cx, cy = c
        pygame.draw.circle(s, (8, 30, 44), c, r)
        for k in (.33, .66, 1):
            pygame.draw.circle(s, (40, 80, 100), c, round(r * k), 1)
        pygame.draw.line(s, (30, 62, 80), (cx - r, cy), (cx + r, cy))
        pygame.draw.line(s, (30, 62, 80), (cx, cy - r), (cx, cy + r))
        a = now * 1.4
        box = pygame.Rect(0, 0, 2 * r + 4, 2 * r + 4)
        box.center = c
        sweep = pygame.Surface(box.size, pygame.SRCALPHA)
        lc = (box.w // 2, box.h // 2)
        for i in range(30):
            aa = a - i * .035
            pygame.draw.line(sweep, (169, 220, 240, max(0, 120 - i * 4)), lc,
                             (lc[0] + r * math.cos(aa), lc[1] + r * math.sin(aa)), 2)
        s.blit(sweep, box.topleft)
        rng = random.Random(41)
        for _ in range(contacts):                 # blips glow as the sweep passes
            ang, dist = rng.uniform(0, 2 * math.pi), rng.uniform(.25, .85)
            since = (a - ang) % (2 * math.pi)
            glow = max(0.0, 1 - since / 3.5)
            col = (round(90 + 136 * glow), round(140 + 100 * glow), round(160 + 88 * glow))
            pygame.draw.circle(s, col, (round(cx + dist * r * math.cos(ang)), round(cy + dist * r * math.sin(ang))),
                               max(2, round(4 * u)))


SKIN = Default()
