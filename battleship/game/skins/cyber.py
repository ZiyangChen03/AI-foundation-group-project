"""The cyber look: a neon combat net.

Each color has one job: acid yellow is you and the interface, hot red is the
enemy and damage, cyan is scans and information. Panels are cut at the
corners, buttons lean forward, readouts are monospaced, and big words are
condensed italics. Around the game: a status bar, rails of barcodes and
hazard stripes, and a live ticker. Hits tear the picture sideways for a moment;
screens change through a glitch.

Glow is drawn into the shapes that have it (wide faint strokes under thin
bright ones) instead of blurring the whole screen every frame.
"""

from __future__ import annotations

import math
import random
import time

import pygame

from ... import theme as t
from ...env import CellState
from .. import gfx
from . import HEIGHT, WIDTH, Layer, Layout, Skin, font_file

VOID = (5, 6, 10)
INK = (11, 13, 19)
PANEL = (15, 17, 25)
LINE = (46, 50, 64)
LINE_HI = (70, 76, 96)
TEXT = (236, 240, 245)
MUTED = (140, 148, 164)
FAINT = (104, 112, 128)
YEL = (246, 232, 34)
YEL_HI = (255, 246, 120)
YEL_DIM = (124, 116, 22)
RED = (255, 46, 84)
RED_DIM = (110, 22, 40)
CYAN = (0, 226, 255)
CYAN_DIM = (0, 92, 110)
MAGENTA = (255, 64, 200)
GREEN = (64, 255, 150)
ORANGE = (255, 150, 40)

TOKENS = dict(
    BG=VOID, SURFACE=PANEL, SURFACE_HOVER=(26, 28, 40), BORDER=LINE, TEXT=TEXT, MUTED=MUTED,
    FAINT=FAINT, ACCENT=YEL, ACCENT_HOVER=YEL_HI, ON_ACCENT=VOID, WARN=RED,
    P2=RED, P2_DARK=(60, 10, 24), VEIL=VOID, KEY=(18, 20, 28), KEY_EDGE=YEL_DIM, KEY_TEXT=YEL,
    EMBLEM_BG=(8, 9, 14), LIP=YEL_DIM, LOGO=YEL, LOGO_SHADE=RED, ROW_ON=VOID,
    FAMILY_RULES=ORANGE, FAMILY_PLANNER=CYAN, FAMILY_TABLE=GREEN, FAMILY_NETWORK=MAGENTA,
    SEA=INK, SEA_DARK=(8, 9, 14), FOAM=CYAN, HIT=RED, HIT_RIM=(255, 170, 190), PEG=CYAN,
    HULL=(80, 76, 20), HULL_SHADE=YEL_DIM, DECK=YEL, SCORCHED=(64, 68, 84),
    HEAT=CYAN, INFO=MAGENTA, GOOD=GREEN,
    SHADOW=(0, 0, 0), SHADE=VOID, BAND=INK, STRIP=INK, DEEP=VOID, TOOLTIP=INK,
    GRID_LINE=LINE_HI, SEA_INK=VOID, ON_ACCENT_DIM=YEL_DIM, GLINT=(255, 255, 220),
    SHELL=YEL, SHELL_TRAIL=YEL_DIM, SHELL_CORE=(255, 255, 230),
    SPLASH=CYAN, SPLASH_MID=CYAN_DIM, SPLASH_DEEP=(0, 140, 170),
    FIRE=YEL, EMBER=RED, SMOKE=(70, 74, 90), BLAST=RED, BURST=RED,
    LEFT_TINT=(40, 38, 6), RIGHT_TINT=(52, 8, 20),
    RADIUS_SM=0, RADIUS=0,
)


def cut(rect, c: float):
    """A rectangle with its top-right and bottom-left corners cut off."""
    x, y, r, b = rect.x, rect.y, rect.right - 1, rect.bottom - 1
    return [(x, y), (r - c, y), (r, y + c), (r, b), (x + c, b), (x, b - c)]


def skew(rect, slant: float):
    """A parallelogram leaning forward."""
    x, y, r, b = rect.x, rect.y, rect.right, rect.bottom
    return [(x + slant, y), (r, y), (r - slant, b), (x, b)]


def _alpha(color, a):
    return (*t.rgb(color), max(0, min(255, round(a))))


def _glow_line(surf, color, a, b, width: int = 2, glow: int = 5, strength: int = 70):
    """A bright line over a faint wide one: neon without a blur pass."""
    layer_color = _alpha(color, strength)
    gfx.draw.line(surf, layer_color, a, b, glow)
    gfx.draw.line(surf, color, a, b, width)


def _clock() -> str:
    return time.strftime("%H:%M:%S")


class Cyber(Skin):
    name = "cyber"
    tokens = TOKENS

    def __init__(self):
        self._static: dict = {}

    # --- type -------------------------------------------------------------------------

    def font(self, size: int, bold: bool, role: str) -> gfx.Font:
        s = gfx.SCALE
        if role == "mono":
            f = font_file("ShareTechMono-Regular", max(6, round(size * 1.02 * s)))
        elif role == "display" or (bold and size >= 28):
            f = font_file("BarlowCondensed-ExtraBoldItalic", max(6, round(size * 1.12 * s)))
        elif bold:
            f = font_file("BarlowCondensed-Bold" if size >= 15 else "BarlowCondensed-SemiBold",
                          max(6, round(size * 1.12 * s)))
        else:
            f = font_file("BarlowCondensed-Medium", max(6, round(size * 1.14 * s)))
        return gfx.Font(f, s)

    # --- the window: status bar, rails, ticker ---------------------------------------------

    def layout(self, window) -> Layout:
        w, h = window
        u = h / 1080
        top, bottom = round(46 * u), round(40 * u)
        gh = h - top - bottom
        s = min(gh / HEIGHT, w / WIDTH)
        size = (max(1, round(WIDTH * s)), max(1, round(HEIGHT * s)))
        dest = pygame.Rect((w - size[0]) // 2, top + (gh - size[1]) // 2, *size)
        return Layout(window, s, size, dest)

    def frame(self, app, layout: Layout) -> list[Layer]:
        w, h = layout.window
        u = h / 1080
        status = app.status()
        out = [Layer("cyber-frame", self._frame_static(layout), pygame.Rect(0, 0, w, h),
                     blend="opaque", static=True)]
        top = round(46 * u)
        out.append(Layer("cyber-top", self._topbar(w, top, u, app.now, status, app.sound.level),
                         pygame.Rect(0, 0, w, top)))
        bottom = round(40 * u)
        out.append(Layer("cyber-ticker", self._ticker(w, bottom, u, app.now, status),
                         pygame.Rect(0, h - bottom, w, bottom)))
        rail = layout.dest.x
        if rail >= 120:
            box = self._meter(rail, u, app.now, app.sound.level)
            out.append(Layer("cyber-meter", box, box.get_rect(topleft=(0, round(h * .52)))))
            dump = self._dump(rail, u, app.now)
            out.append(Layer("cyber-dump", dump, dump.get_rect(topright=(w, round(h * .52)))))
        return out

    def _frame_static(self, layout: Layout) -> pygame.Surface:
        key = ("frame", layout.window, layout.dest.topleft, layout.dest.size)
        if key in self._static:
            return self._static[key]
        w, h = layout.window
        u = h / 1080
        s = pygame.Surface((w, h))
        s.fill(VOID)
        g = layout.dest
        rail = g.x
        mono = font_file("ShareTechMono-Regular", max(8, round(15 * u)))
        head = font_file("BarlowCondensed-Bold", max(9, round(22 * u)))
        if rail >= 120:
            for side in (0, 1):
                x0 = 0 if side == 0 else g.right
                area = pygame.Rect(x0, g.y, rail, g.h)
                inner = area.right - round(18 * u) if side == 0 else area.x + round(18 * u)
                pygame.draw.line(s, LINE, (inner, area.y), (inner, area.bottom), 1)
                cx = area.centerx
                # a label and a barcode
                label = head.render("NAVAL//NET" if side == 0 else "THREAT//SCAN", True, YEL if side == 0 else RED)
                s.blit(label, label.get_rect(midtop=(cx, area.y + round(28 * u))))
                small = mono.render("SYS 2.0.77" if side == 0 else "NODE 07-B", True, FAINT)
                s.blit(small, small.get_rect(midtop=(cx, area.y + round(58 * u))))
                rng = random.Random(side * 13 + 5)
                bx, by = cx - round(70 * u), area.y + round(96 * u)
                x = bx
                while x < bx + round(140 * u):
                    bw = rng.choice((1, 1, 2, 3))
                    if rng.random() < .7:
                        s.fill(MUTED, (x, by, max(1, round(bw * u)), round(34 * u)))
                    x += max(1, round(bw * u)) + max(1, round(u))
                # hazard stripes at the foot
                haz = pygame.Rect(cx - round(70 * u), area.bottom - round(40 * u), round(140 * u), round(14 * u))
                self._hazard(s, haz, YEL if side == 0 else RED, max(4, round(12 * u)))
        # a hairline either side of the game, a yellow tick at two corners
        pygame.draw.line(s, LINE, (g.x - 1, g.y), (g.x - 1, g.bottom), 1)
        pygame.draw.line(s, LINE, (g.right, g.y), (g.right, g.bottom), 1)
        arm, wide = round(70 * u), max(2, round(3 * u))
        s.fill(YEL, (g.x - wide, g.y, wide, arm))
        s.fill(YEL, (g.right, g.bottom - arm, wide, arm))
        self._static[key] = s
        if len(self._static) > 6:
            self._static.pop(next(iter(self._static)))
        return s

    @staticmethod
    def _hazard(s, rect, color, step):
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        for x in range(-rect.h, rect.w + rect.h, step * 2):
            pygame.draw.polygon(layer, color, [(x, rect.h), (x + rect.h, 0), (x + rect.h + step, 0),
                                               (x + step, rect.h)])
        s.blit(layer, rect)

    def _topbar(self, w, h, u, now, status, level) -> pygame.Surface:
        s = pygame.Surface((w, h))
        s.fill(INK)
        pygame.draw.line(s, LINE, (0, h - 1), (w, h - 1))
        block = round(230 * u)
        pygame.draw.polygon(s, YEL, [(0, 0), (block, 0), (block - round(24 * u), h), (0, h)])
        head = font_file("BarlowCondensed-Bold", max(10, round(30 * u)))
        mono = font_file("ShareTechMono-Regular", max(8, round(18 * u)))
        img = head.render("NAVAL//NET", True, VOID)
        s.blit(img, img.get_rect(midleft=(round(26 * u), h // 2)))
        label = status.get("label") or status.get("mode", "STANDBY")
        img = mono.render(label, True, MUTED)
        s.blit(img, img.get_rect(midleft=(block + round(28 * u), h // 2)))
        right = mono.render(f"{_clock()}   SECTOR 07   LINK", True, MUTED)
        bars_w = 5 * round(20 * u)
        s.blit(right, right.get_rect(midright=(w - bars_w - round(40 * u), h // 2)))
        lit = 2 + round(3 * min(1.0, .2 + level + .15 * math.sin(now * 3)))
        for i in range(5):
            bh = round((8 + i * 3) * u)
            s.fill(YEL if i < lit else LINE, (w - bars_w - round(14 * u) + i * round(20 * u),
                                              h // 2 + round(10 * u) - bh, round(12 * u), bh))
        return s

    def _ticker(self, w, h, u, now, status) -> pygame.Surface:
        s = pygame.Surface((w, h))
        s.fill(INK)
        pygame.draw.line(s, YEL, (0, 0), (w, 0), max(1, round(2 * u)))
        live = round(120 * u)
        s.fill(RED, (0, 2, live, h - 2))
        head = font_file("BarlowCondensed-Bold", max(10, round(24 * u)))
        img = head.render("LIVE", True, VOID)
        s.blit(img, img.get_rect(center=(live // 2, h // 2 + 1)))
        mono = font_file("ShareTechMono-Regular", max(8, round(18 * u)))
        words = status.get("ticker") or ticker_words()
        line = mono.render(words + "   //   ", True, MUTED)
        span = line.get_width()
        off = int(now * 90 * u) % max(1, span)
        x = live + round(20 * u) - off
        s.set_clip(pygame.Rect(live + round(10 * u), 0, w, h))
        while x < w:
            s.blit(line, (x, (h - line.get_height()) // 2 + 1))
            x += span
        s.set_clip(None)
        return s

    def _meter(self, rail, u, now, level) -> pygame.Surface:
        """A signal trace on the left rail that jumps with the sound."""
        w, h = rail - round(36 * u), round(150 * u)
        s = pygame.Surface((w, h))
        s.fill(VOID)
        mono = font_file("ShareTechMono-Regular", max(8, round(14 * u)))
        s.blit(mono.render("AUDIO TRACE", True, FAINT), (round(18 * u), 0))
        mid = h // 2 + round(8 * u)
        pts = []
        for i in range(0, w - round(36 * u), max(2, round(3 * u))):
            k = i / max(1, w)
            amp = (8 + 40 * level) * u * (.6 + .4 * math.sin(k * 9 + now * 2))
            y = mid + amp * math.sin(k * 40 + now * 11) * math.sin(k * 7 - now * 3)
            pts.append((round(18 * u) + i, y))
        if len(pts) > 1:
            pygame.draw.lines(s, CYAN_DIM, False, [(x, y + 1) for x, y in pts], max(2, round(4 * u)))
            pygame.draw.lines(s, CYAN, False, pts, max(1, round(2 * u)))
        return s

    def _dump(self, rail, u, now) -> pygame.Surface:
        """Hex scrolling up the right rail."""
        w, h = rail - round(36 * u), round(150 * u)
        s = pygame.Surface((w, h))
        s.fill(VOID)
        mono = font_file("ShareTechMono-Regular", max(8, round(14 * u)))
        line_h = mono.get_linesize()
        first = int(now * 4)
        frac = (now * 4) % 1
        for row in range(h // line_h + 2):
            rng = random.Random(first + row)
            words = " ".join(f"{rng.randrange(256):02X}" for _ in range(4))
            color = RED if rng.random() < .08 else FAINT
            img = mono.render(words, True, color)
            s.blit(img, (round(18 * u), round(row * line_h - frac * line_h)))
        return s

    # --- impact and screen changes ------------------------------------------------------------

    def post(self, app, canvas) -> None:
        """A hard hit (the screen shakes) tears the picture into sliding bands."""
        strength = app.shake.strength
        if strength > 3:
            _tear(canvas, random.Random(int(app.now * 30)), min(1.0, strength / 14))

    def fade(self, canvas, x: float) -> None:
        k = 1 - abs(2 * x - 1)
        rng = random.Random(int(x * 40))
        _tear(canvas, rng, k)
        veil = gfx.Surface((WIDTH, HEIGHT))
        veil.fill(VOID)
        veil.set_alpha(round(255 * min(1.0, k * 1.25)))
        canvas.blit(veil, (0, 0))
        for _ in range(int(6 * k)):
            y = rng.randrange(HEIGHT)
            color = rng.choice((YEL, CYAN, RED))
            canvas.fill(color, (0, y, WIDTH, rng.choice((1, 2, 3))))

    # --- widgets ----------------------------------------------------------------------------

    def w_backdrop(self, surf, now, dim, fleet) -> None:
        surf.blit(self._backdrop(dim), (0, 0))
        y = (now * 120) % (HEIGHT + 160) - 80               # a slow scan line
        band = _scan_band()
        surf.blit(band, (0, y - 40))

    @gfx.cached(maxsize=6)
    def _backdrop(self, dim: int):
        s = gfx.Surface((WIDTH, HEIGHT))
        s.fill(VOID)
        k = max(.25, 1 - (dim - 150) / 140)
        dots = gfx.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        for y in range(0, HEIGHT, 10):                    # halftone, fading in from the right
            for x in range(WIDTH // 2, WIDTH, 10):
                r = (x - WIDTH / 2) / (WIDTH / 2) * (1 - abs(y - HEIGHT * .45) / HEIGHT) * 2.1
                if r > .5:
                    gfx.draw.circle(dots, (*RED, round(30 * k)), (x, y), r)
        s.blit(dots, (0, 0))
        horizon = HEIGHT * .64                            # a grid floor running to the horizon
        floor = gfx.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        for i in range(-12, 13):
            gfx.draw.line(floor, (*CYAN, round(22 * k)), (WIDTH / 2 + i * 18, horizon),
                          (WIDTH / 2 + i * 150, HEIGHT), 1)
        for j in range(1, 9):
            y = horizon + (HEIGHT - horizon) * (j / 8) ** 1.8
            gfx.draw.line(floor, (*CYAN, round(26 * k)), (0, y), (WIDTH, y), 1)
        s.blit(floor, (0, 0))
        lines = gfx.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        for y in range(0, HEIGHT, 3):
            lines.fill((0, 0, 0, 60), (0, y, WIDTH, 1))
        s.blit(lines, (0, 0))
        return s

    def w_header(self, surf, title, step, now, enter) -> None:
        x = 48 + (1 - _ease(enter)) * -60
        alpha = round(255 * min(1.0, enter * 1.5))
        gfx.draw.polygon(surf, YEL, skew(pygame.Rect(x, 38, 14, 40), 6))
        img = t.font(34, True, "display").render(title.upper(), True, TEXT)
        if alpha < 255:
            img.set_alpha(alpha)
        surf.blit(img, (x + 26, 30))
        right = x + 26 + img.get_width()
        gfx.draw.line(surf, YEL, (x, 86), (x + 90, 86), 3)
        gfx.draw.line(surf, LINE, (x + 96, 86), (max(x + 220, right + 40), 86), 1)
        if step:
            tag = t.mono(13).render(f"// {step.upper()}", True, MUTED)
            surf.blit(tag, tag.get_rect(topright=(WIDTH - 48, 48)))

    def w_keycap(self, surf, rect, key) -> None:
        gfx.draw.polygon(surf, (12, 13, 19), cut(rect, 5))
        gfx.draw.polygon(surf, YEL_DIM, cut(rect, 5), 1)
        if key and not all(ch in "↑↓←→⌫ " for ch in key):
            img = t.mono(12).render(key, True, YEL)
            surf.blit(img, img.get_rect(center=rect.center))

    def w_panel(self, surf, rect, alpha, border) -> None:
        c = min(16, rect.h // 4, rect.w // 4)
        layer = gfx.Surface(rect.size, pygame.SRCALPHA)
        gfx.draw.polygon(layer, (*PANEL, alpha), cut(layer.get_rect(), c))
        surf.blit(layer, rect.topleft)
        gfx.draw.polygon(surf, border, cut(rect, c), 1)
        if t.rgb(border) == YEL:                           # focused: bright corner ticks
            gfx.draw.line(surf, YEL, (rect.x + c, rect.bottom - 1), (rect.x + c + 28, rect.bottom - 1), 3)
            gfx.draw.line(surf, YEL, (rect.right - 1, rect.y + c), (rect.right - 1, rect.y + c + 20), 3)

    def w_button(self, surf, rect, words, focused, primary, enabled) -> None:
        slant = min(14, rect.h * .32)
        shape = skew(rect, slant)
        if not enabled:
            gfx.draw.polygon(surf, LINE, shape, 1)
            t.text(surf, words, rect.center, FAINT, t.BODY, True, "center")
            return
        if primary:
            gfx.draw.polygon(surf, YEL_HI if focused else YEL, shape)
            if focused:
                gfx.draw.rect(surf, RED, (rect.right - slant - 22, rect.y, 7, rect.h))
                gfx.draw.rect(surf, RED, (rect.right - slant - 11, rect.y, 3, rect.h))
            t.text(surf, words, rect.center, VOID, t.BODY, True, "center")
            return
        if focused:
            gfx.draw.polygon(surf, (30, 29, 10), shape)
            gfx.draw.polygon(surf, YEL, shape, 2)
            t.text(surf, words, rect.center, YEL, t.BODY, True, "center")
        else:
            gfx.draw.polygon(surf, (12, 13, 19), shape)
            gfx.draw.polygon(surf, LINE_HI, shape, 1)
            t.text(surf, words, rect.center, TEXT, t.BODY, True, "center")

    def w_chip(self, surf, rect, label, color, fill) -> None:
        shape = cut(rect, 5)
        if fill:
            gfx.draw.polygon(surf, fill, shape)
        gfx.draw.polygon(surf, color, shape, 1)
        surf.blit(label, label.get_rect(center=rect.center))

    def w_bar(self, surf, rect, fraction, color, track) -> None:
        n = max(6, rect.w // 9)
        gap = 2
        seg = (rect.w - gap * (n - 1)) / n
        lit = round(n * max(0.0, min(1.0, fraction)))
        for i in range(n):
            x = rect.x + i * (seg + gap)
            gfx.draw.rect(surf, color if i < lit else (24, 26, 36), (x, rect.y, max(1, seg), rect.h))

    def w_pips(self, surf, pos, total, alive, color, dead, size) -> None:
        x, y = pos
        for i in range(total):
            r = pygame.Rect(x + i * (size * 2 + 4), y, size * 2, size)
            gfx.draw.polygon(surf, color if i < alive else dead, skew(r, size * .6))

    def w_outline(self, surf, rect, color) -> None:
        c = min(18, rect.h // 5)
        gfx.draw.polygon(surf, color, cut(rect, c), 1)
        gfx.draw.line(surf, YEL, (rect.x + c, rect.bottom - 1), (rect.x + c + 40, rect.bottom - 1), 3)
        gfx.draw.line(surf, YEL, (rect.right - 1, rect.y + c), (rect.right - 1, rect.y + c + 30), 3)

    def w_focus(self, surf, rect) -> None:
        gfx.draw.polygon(surf, YEL, cut(rect, min(16, rect.h // 4, rect.w // 4)), 2)

    def w_highlight(self, surf, rect, now) -> None:
        gfx.draw.polygon(surf, YEL, skew(rect, 16))
        gfx.draw.rect(surf, RED, (rect.right - 44, rect.y, 9, rect.h))
        gfx.draw.rect(surf, RED, (rect.right - 30, rect.y, 4, rect.h))

    # --- the boards -------------------------------------------------------------------------------

    def b_sea(self, art, screen, now, frame) -> None:
        art._now = now
        outer = art.rect.inflate(18, 18)
        layer = gfx.Surface(outer.size, pygame.SRCALPHA)
        gfx.draw.polygon(layer, (*INK, 245), cut(layer.get_rect(), 14))
        screen.blit(layer, outer.topleft)
        gfx.draw.polygon(screen, LINE, cut(outer, 14), 1)
        gfx.draw.rect(screen, (8, 10, 15), art.rect)
        if frame:
            arm = min(60, outer.w // 4)
            for (cx, cy, dx, dy) in ((outer.x, outer.y, 1, 1), (outer.right - 1, outer.bottom - 1, -1, -1)):
                _glow_line(screen, frame, (cx, cy), (cx + arm * dx, cy), 3, 7, 50)
                _glow_line(screen, frame, (cx, cy), (cx, cy + arm * dy), 3, 7, 50)
        k = (now / 1000 * .22) % 1                          # a scan beam sweeping the board
        x = art.rect.x + art.rect.w * k
        beam = _beam(art.rect.h)
        screen.blit(beam, (x - beam.get_width(), art.rect.y))
        gfx.draw.line(screen, _alpha(CYAN, 90), (x, art.rect.y), (x, art.rect.bottom - 1), 1)

    def b_grid(self, art, screen, labels) -> None:
        n = art.size
        for i in range(n + 1):
            col = LINE_HI if (i % 5 == 0 and n >= 10) or i in (0, n) else LINE
            x = art.rect.x + round(i * art.pitch)
            y = art.rect.y + round(i * art.pitch)
            gfx.draw.line(screen, col, (x, art.rect.y), (x, art.rect.bottom - 1))
            gfx.draw.line(screen, col, (art.rect.x, y), (art.rect.right - 1, y))
        if not labels:
            return
        f = t.mono(12)
        for c in range(n):
            img = f.render(chr(65 + c), True, FAINT)
            screen.blit(img, img.get_rect(midbottom=(art.cells[c].centerx, art.rect.y - 14)))
        for r in range(n):
            img = f.render(f"{r + 1:02d}", True, FAINT)
            screen.blit(img, img.get_rect(midright=(art.rect.x - 20, art.cells[r * n].centery)))

    def b_ship(self, length, pitch, style):
        w, h = length * pitch, pitch
        s = gfx.Surface((w, h), pygame.SRCALPHA)
        pad = max(3, round(pitch * .16))
        r = pygame.Rect(pad, pad, w - 2 * pad, h - 2 * pad)
        c = max(3, round(pitch * .14))
        sunk = style == "sunk"
        edge, fill, rib = (RED_DIM, (40, 10, 18, 230), (80, 16, 30)) if sunk else (YEL, (40, 38, 8, 220), YEL_DIM)
        gfx.draw.polygon(s, fill, cut(r, c))
        if not sunk:
            gfx.draw.polygon(s, (*YEL, 60), cut(r.inflate(4, 4), c + 1), 3)
        gfx.draw.polygon(s, edge, cut(r, c), 2)
        for k in range(1, length):
            x = k * pitch
            gfx.draw.line(s, rib, (x, r.y + 4), (x, r.bottom - 5), 1)
        tower = pygame.Rect(0, 0, max(4, round(pitch * .34)), max(3, round(r.h * .36)))
        tower.center = (round(w * (.42 if length <= 2 else .56)), h // 2)
        gfx.draw.rect(s, edge, tower, 1 if sunk else 0)
        if sunk:
            gfx.draw.line(s, RED_DIM, r.topleft, r.bottomright, 2)
            gfx.draw.line(s, RED_DIM, (r.x, r.bottom), (r.right, r.y), 2)
        return s

    def b_pegs(self, art, screen, board, now) -> None:
        p = art.pitch
        for cell, state in enumerate(board):
            if state is CellState.UNKNOWN:
                continue
            cx, cy = art.cells[cell].center
            if state is CellState.MISS:
                arm = max(3, p * .12)
                gfx.draw.line(screen, CYAN_DIM, (cx - arm, cy), (cx + arm, cy), 2)
                gfx.draw.line(screen, CYAN_DIM, (cx, cy - arm), (cx, cy + arm), 2)
                continue
            box = art.cells[cell].inflate(-round(p * .38), -round(p * .38))
            c = max(2, round(box.w * .22))
            burning = state is CellState.HIT
            if burning:
                k = .5 + .5 * math.sin(now / 160 + cell)
                gfx.draw.polygon(screen, _alpha(RED, 40 + 50 * k), cut(box.inflate(10, 10), c + 3))
            gfx.draw.polygon(screen, RED if burning else (150, 26, 52), cut(box, c))
            arm = box.w * .26
            gfx.draw.line(screen, VOID, (cx - arm, cy - arm), (cx + arm, cy + arm), 3)
            gfx.draw.line(screen, VOID, (cx + arm, cy - arm), (cx - arm, cy + arm), 3)

    def b_fresh(self, art, screen, cell, age, hit) -> None:
        if cell is None or not 0 <= age < 520:
            return
        k = age / 520
        box = art.cells[cell].inflate(round(art.pitch * 1.4 * k), round(art.pitch * 1.4 * k))
        color = RED if hit else CYAN
        gfx.draw.polygon(screen, _alpha(color, 230 * (1 - k)), cut(box, 6), 2)
        if hit and k < .2:
            flash = gfx.Surface(art.cells[cell].size, pygame.SRCALPHA)
            flash.fill((*RED, round(160 * (1 - k / .2))))
            screen.blit(flash, art.cells[cell].topleft)

    def b_target(self, art, screen, cell, color) -> None:
        now = getattr(art, "_now", 0)
        cx, cy = art.cells[cell].center
        dim = _alpha(color, 90)
        half = art.pitch / 2
        gfx.draw.line(screen, dim, (cx, art.rect.y), (cx, cy - half - 4), 1)
        gfx.draw.line(screen, dim, (art.rect.x, cy), (cx - half - 4, cy), 1)
        rad = art.pitch * .58
        spin = now / 1000 * 1.6
        for k in range(4):
            a0 = spin + k * math.pi / 2
            pts = [(cx + rad * math.cos(a0 + j * .1), cy + rad * math.sin(a0 + j * .1)) for j in range(9)]
            gfx.draw.lines(screen, _alpha(color, 70), False, pts, 6)
            gfx.draw.lines(screen, color, False, pts, 2)
        gfx.draw.circle(screen, color, (cx, cy), 2.5)

    def b_hover(self, art, screen, cell) -> None:
        if cell is None:
            return
        r = art.cells[cell]
        layer = gfx.Surface(r.size, pygame.SRCALPHA)
        layer.fill((*CYAN, 34))
        screen.blit(layer, r.topleft)
        gfx.draw.rect(screen, _alpha(CYAN, 150), r.inflate(-2, -2), 1)

    def b_last(self, art, screen, cell) -> None:
        r = art.cells[cell].inflate(-4, -4)
        s = max(4, round(art.pitch * .14))
        gfx.draw.polygon(screen, YEL, [(r.x, r.y), (r.x + s, r.y), (r.x, r.y + s)])
        gfx.draw.polygon(screen, YEL, [(r.right, r.bottom), (r.right - s, r.bottom), (r.right, r.bottom - s)])

    def b_sea_scene(self, screen, rect, now, fleet) -> None:
        gfx.draw.rect(screen, VOID, rect)
        for i in range(0, rect.w, 40):
            gfx.draw.line(screen, (16, 18, 26), (rect.x + i, rect.y), (rect.x + i, rect.bottom))
        for j in range(0, rect.h, 40):
            gfx.draw.line(screen, (16, 18, 26), (rect.x, rect.y + j), (rect.right, rect.y + j))


@gfx.cached(maxsize=4)
def _scan_band():
    band = gfx.Surface((WIDTH, 80), pygame.SRCALPHA)
    for i in range(0, 80, 2):
        a = round(14 * math.sin(math.pi * i / 80))
        band.fill((*CYAN, a), (0, i, WIDTH, 2))
    return band


@gfx.cached(maxsize=8)
def _beam(height: int):
    beam = gfx.Surface((48, height), pygame.SRCALPHA)
    for i in range(0, 48, 2):
        beam.fill((*CYAN, round(26 * (i / 48) ** 2)), (i, 0, 2, height))
    return beam


def _tear(canvas, rng, strength: float) -> None:
    """Shift a few horizontal bands sideways, like a torn signal (in screen pixels)."""
    raw = gfx.raw(canvas)
    w, h = raw.get_size()
    for _ in range(int(7 * strength)):
        bh = rng.randint(max(2, h // 140), max(3, h // 26))
        y = rng.randint(0, h - bh)
        dx = round(rng.uniform(-1, 1) * w * .05 * strength)
        band = raw.subsurface((0, y, w, bh)).copy()
        raw.blit(band, (dx, y))
        if rng.random() < .4:                             # a split color edge on some bands
            tint = pygame.Surface((w, max(1, bh // 5)))
            tint.fill(rng.choice(((90, 10, 30), (0, 70, 90))))
            raw.blit(tint, (0, y), special_flags=pygame.BLEND_RGB_ADD)


def _ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


_TICKER: list[str] = []


def ticker_words() -> str:
    """Facts from the roster: each AI's measured average, both boards."""
    if not _TICKER:
        from .. import roster
        parts = ["NET LINK STABLE"]
        for board, name in (("mini", "4×4"), ("classic", "10×10")):
            ais = sorted((f for f in roster.players(board) if f.shots is not None),
                         key=lambda f: f.shots)
            for f in ais[:3] + ais[-1:]:
                parts.append(f"{f.name} AVERAGES {f.shots:.2f} SHOTS ON {name}")
        parts.append("PRESS ENTER TO ENGAGE")
        _TICKER.append("  //  ".join(parts))
    return _TICKER[0]

SKIN = Cyber()
