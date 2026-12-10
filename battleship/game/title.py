"""Title: the logo arrives over the open sea, then four modes to pick from."""

from __future__ import annotations

import math

import pygame

from .. import theme as t
from . import fx
from . import widgets as w
from .app import Scene
from .emblems import emblem
from .session import AI_VS_AI, LAB, SOLO, VERSUS, Session, intent

MODES = [  # (mode, title, one line)
    (VERSUS, "YOU vs AI", "Outshoot a machine."),
    (AI_VS_AI, "AI vs AI", "Pick two. Watch them race."),
    (SOLO, "SOLO HUNT", "Beat the AIs' par."),
    (LAB, "AI LAB", "See inside an AI's mind."),
]
TILE_W, TILE_H, GAP = 404, 132, 20
TILES_X, TILES_Y = (w.W - 2 * TILE_W - GAP) // 2, 300
LOGO_Y_INTRO, LOGO_Y_MENU = 268, 132


def _logo() -> pygame.Surface:
    word = "BATTLESHIP"
    size, gap = 92, 10
    f = t.font(size, True)
    glyphs = [f.render(ch, True, t.TEXT) for ch in word]
    shade = [f.render(ch, True, "#07121a") for ch in word]
    width = sum(g.get_width() for g in glyphs) + gap * (len(word) - 1)
    return glyphs, shade, width, f.get_height(), gap


class TitleScene(Scene):
    def __init__(self, app, skip_intro: bool = False):
        super().__init__(app)
        self.session = Session(board=app.settings.board)
        self.state = "menu" if skip_intro else "intro"
        self.menu_at = -10.0 if skip_intro else None      # when the menu opened (scene time)
        self.focus = 0
        self.glyphs, self.shade, self.logo_w, self.logo_h, self.gap = _logo()
        self.rects = self._layout()
        self.pinged = False

    def _layout(self):
        rects = []
        for i in range(4):
            col, row = i % 2, i // 2
            rects.append(pygame.Rect(TILES_X + col * (TILE_W + GAP), TILES_Y + row * (TILE_H + GAP),
                                     TILE_W, TILE_H))
        below = TILES_Y + 2 * (TILE_H + GAP) + 10
        rects.append(pygame.Rect(w.W // 2 - 178, below, 168, 44))
        rects.append(pygame.Rect(w.W // 2 + 10, below, 168, 44))
        return rects

    # --- input --------------------------------------------------------------------

    def open_menu(self) -> None:
        if self.state != "menu":
            self.state = "menu"
            self.menu_at = self.t
            self.app.sound.play("swoosh", .7)

    def handle(self, event) -> None:
        move = intent(event)
        if self.state != "menu":
            if move in ("ok",) or event.type == pygame.MOUSEBUTTONDOWN:
                self.open_menu()
            elif move == "back":
                self.app.quit()
            elif event.type == pygame.KEYDOWN and self.t < 2.0:     # any key skips the intro
                self.t = 2.0
            return
        if event.type == pygame.MOUSEMOTION:
            for i, rect in enumerate(self.rects):
                if rect.collidepoint(event.pos) and i != self.focus:
                    self.focus = i
                    self.app.sound.play("move", .5)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, rect in enumerate(self.rects):
                if rect.collidepoint(event.pos):
                    self.focus = i
                    self.activate()
        elif move in ("left", "right", "up", "down"):
            self.move(move)
        elif move == "ok":
            self.activate()
        elif move == "back":
            self.state, self.menu_at = "press", None
            self.app.sound.play("back")

    def move(self, move: str) -> None:
        col, row = (self.focus % 2, self.focus // 2) if self.focus < 4 else (self.focus - 4, 2)
        if move == "left":
            col = 0
        elif move == "right":
            col = 1
        elif move == "up":
            row = max(0, row - 1)
        elif move == "down":
            row = min(2, row + 1)
        new = row * 2 + col if row < 2 else 4 + col
        if new != self.focus:
            self.focus = new
            self.app.sound.play("move", .6)

    def activate(self) -> None:
        if self.focus == 5:
            self.app.quit()
            return
        self.app.sound.play("select")
        if self.focus == 4:
            from .menus import SettingsScene
            self.app.push(SettingsScene(self.app))
            return
        from .select import WatersScene
        self.session.mode = MODES[self.focus][0]
        self.session.picks = [None, None]
        self.app.push(WatersScene(self.app, self.session))

    # --- drawing ------------------------------------------------------------------

    def update(self, dt: float) -> None:
        if self.state == "intro":
            if not self.pinged and self.t > .25:
                self.pinged = True
                self.app.sound.play("swoosh", .5)
            if self.t > 2.0:
                self.state = "press"

    def menu_progress(self) -> float:
        return 0.0 if self.menu_at is None else fx.clamp((self.t - self.menu_at) / .55)

    def draw(self, surf) -> None:
        m = fx.ease_in_out(self.menu_progress())
        w.backdrop(surf, self.app.now, dim=round(fx.lerp(140, 200, m)), fleet=w.TITLE_FLEET)
        intro = self.t if self.state == "intro" else 9.0
        self.draw_sonar(surf, intro)
        self.draw_logo(surf, intro, m)
        if self.state == "menu":
            self.draw_menu(surf)
        elif intro > 1.9:
            if fx.pulse(self.t, 1.1) > .25:
                words = w.spaced("PRESS ENTER", 18, t.TEXT, spacing=.4)
                w.blit_at(surf, words, "center", (w.W // 2, 520))
        t.text(surf, "CS5100 FINAL PROJECT · v1.0", (w.W - 24, w.H - 20), t.FAINT, 11, False,
               "bottomright")
        if self.state == "intro" and self.t < .8:            # fade up from black
            veil = pygame.Surface((w.W, w.H))
            veil.fill("#060b0f")
            veil.set_alpha(round(255 * (1 - self.t / .8)))
            surf.blit(veil, (0, 0))

    def draw_sonar(self, surf, intro: float) -> None:
        if intro > 2.4:
            return
        layer = pygame.Surface((w.W, w.H), pygame.SRCALPHA)
        for k in range(3):
            x = fx.progress(intro, .2 + k * .35, 1.4)
            if 0 < x < 1:
                r = round(30 + 520 * fx.ease_out(x))
                pygame.draw.circle(layer, (227, 163, 59, round(150 * (1 - x))),
                                   (w.W // 2, LOGO_Y_INTRO), r, 2)
        surf.blit(layer, (0, 0))

    def draw_logo(self, surf, intro: float, m: float) -> None:
        y_mid = fx.lerp(LOGO_Y_INTRO, LOGO_Y_MENU, m)
        scale = fx.lerp(1.0, .72, m)
        # letters drop in one by one
        canvas = pygame.Surface((self.logo_w + 8, self.logo_h + 120), pygame.SRCALPHA)
        x = 0
        for i, (g, s) in enumerate(zip(self.glyphs, self.shade)):
            k = fx.progress(intro, .45 + i * .055, .5)
            if k > 0:
                dy = (1 - fx.ease_out_back(k, 2.2)) * -60
                a = round(255 * fx.clamp(k * 2.5))
                s2, g2 = s.copy(), g.copy()
                s2.set_alpha(a)
                g2.set_alpha(a)
                canvas.blit(s2, (x + 4, 60 + dy + 5))
                canvas.blit(g2, (x, 60 + dy))
            x += g.get_width() + self.gap
        if scale != 1.0:
            canvas = pygame.transform.smoothscale(
                canvas, (round(canvas.get_width() * scale), round(canvas.get_height() * scale)))
        rect = canvas.get_rect(center=(w.W // 2, round(y_mid)))
        surf.blit(canvas, rect)
        rect = rect.inflate(0, -round(120 * scale))      # just the letters, for the subtitle
        # the subtitle between two brass rules
        k = fx.progress(intro, 1.25, .6)
        if k > 0:
            sub = w.spaced("AI  ARENA", round(fx.lerp(20, 16, m)), t.ACCENT, spacing=.55)
            y = rect.bottom + round(fx.lerp(6, 2, m))
            sr = w.blit_at(surf, sub, "midtop", (w.W // 2, y), round(255 * k))
            reach = round(fx.lerp(150, 110, m) * fx.ease_out(k))
            cy = sr.centery
            pygame.draw.line(surf, t.ACCENT, (sr.left - 18 - reach, cy), (sr.left - 18, cy), 2)
            pygame.draw.line(surf, t.ACCENT, (sr.right + 18, cy), (sr.right + 18 + reach, cy), 2)

    def draw_menu(self, surf) -> None:
        since = self.t - self.menu_at
        for i, (_mode, title, line) in enumerate(MODES):
            k = fx.ease_out(fx.progress(since, .18 + i * .06, .4))
            if k <= 0:
                continue
            rect = self.rects[i].move(0, round((1 - k) * 30))
            self.draw_tile(surf, rect, i, title, line, round(255 * k))
        k = fx.ease_out(fx.progress(since, .45, .4))
        if k > 0:
            for i, words in ((4, "SETTINGS"), (5, "QUIT")):
                rect = self.rects[i]
                focused = self.focus == i
                pygame.draw.rect(surf, t.SURFACE_HOVER if focused else t.BG, rect,
                                 border_radius=t.RADIUS)
                pygame.draw.rect(surf, t.ACCENT if focused else t.BORDER, rect, 2 if focused else 1,
                                 border_radius=t.RADIUS)
                w.blit_at(surf, w.spaced(words, 14, t.TEXT if focused else t.MUTED, spacing=.25),
                          "center", rect.center)
            w.hints(surf, [("↑↓←→", "Choose"), ("ENTER", "Select"), ("ESC", "Back")])

    def draw_tile(self, surf, rect, i, title, line, alpha) -> None:
        focused = self.focus == i
        if focused:
            rect = rect.move(0, -3)
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        base = pygame.Color(t.SURFACE_HOVER if focused else t.SURFACE)
        layer.fill((base.r, base.g, base.b, round(alpha * (.96 if focused else .88))))
        surf.blit(layer, rect.topleft)
        if focused:
            glow = pygame.Surface((rect.w + 12, rect.h + 12), pygame.SRCALPHA)
            pygame.draw.rect(glow, (227, 163, 59, 50), glow.get_rect(), 4, border_radius=8)
            surf.blit(glow, (rect.x - 6, rect.y - 6))
        pygame.draw.rect(surf, t.ACCENT if focused else t.BORDER, rect, 2 if focused else 1,
                         border_radius=t.RADIUS)
        art = pygame.Rect(rect.x + 16, rect.y + 16, rect.h - 32, rect.h - 32)
        self.draw_art(surf, art, i, focused)
        x = art.right + 22
        head = w.spaced(title, 26, t.TEXT, spacing=.08)
        w.blit_at(surf, head, "topleft", (x, rect.y + 30), alpha)
        t.text(surf, line, (x, rect.y + 72), t.MUTED if not focused else t.TEXT, 15,
               width=rect.right - x - 40)
        if focused:
            ax = rect.right - 22 + round(math.sin(self.t * 6) * 3)
            pygame.draw.polygon(surf, t.ACCENT, [(ax - 8, rect.centery - 8), (ax, rect.centery),
                                                (ax - 8, rect.centery + 8)])

    def draw_art(self, surf, box, i, focused) -> None:
        """A small picture per mode, drawn from the game's own pieces."""
        pygame.draw.rect(surf, t.SEA_DARK, box, border_radius=t.RADIUS_SM)
        bob = math.sin(self.t * 3) * 2 if focused else 0
        if i in (0, 1):
            left = emblem("anchor", "you", 44) if i == 0 else emblem("radar", "planner", 44)
            right = emblem("network", "network", 44, "D")
            surf.blit(left, left.get_rect(center=(box.x + 26, box.y + 26 + bob)))
            surf.blit(right, right.get_rect(center=(box.right - 26, box.bottom - 26 - bob)))
            vs = w.spaced("VS", 14, t.ACCENT, spacing=.1)
            w.blit_at(surf, vs, "center", (box.right - 26, box.y + 24))
            return
        inner = box.inflate(-18, -18)
        n = 4
        p = inner.w / n
        sea = pygame.Rect(inner.x, inner.y, round(p * n), round(p * n))
        pygame.draw.rect(surf, t.SEA, sea)
        if i == 3:
            heat = [.1, .3, .55, .2, .25, .7, 1.0, .4, .15, .5, .65, .3, .05, .2, .3, .1]
            for c, h in enumerate(heat):
                cell = pygame.Rect(round(sea.x + (c % n) * p) + 1, round(sea.y + (c // n) * p) + 1,
                                   round(p) - 2, round(p) - 2)
                k = h if not focused else fx.clamp(h * (.85 + .3 * math.sin(self.t * 2 + c)))
                layer = pygame.Surface(cell.size, pygame.SRCALPHA)
                layer.fill((*t.HEAT, round(200 * k)))
                surf.blit(layer, cell)
        for g in range(1, n):
            pygame.draw.line(surf, "#3d7393", (sea.x + g * p, sea.y), (sea.x + g * p, sea.bottom))
            pygame.draw.line(surf, "#3d7393", (sea.x, sea.y + g * p), (sea.right, sea.y + g * p))
        if i == 2:
            hit = (round(sea.x + 1.5 * p), round(sea.y + 2.5 * p))
            pygame.draw.circle(surf, t.HIT_RIM, hit, 6)
            pygame.draw.circle(surf, t.HIT, hit, 4)
            miss = (round(sea.x + .5 * p), round(sea.y + .5 * p))
            pygame.draw.circle(surf, t.PEG, miss, 3)
            c = 7 if not focused else (6 + int(self.t * 1.5) % 3)
            cell = pygame.Rect(round(sea.x + (c % n) * p), round(sea.y + (c // n) * p), round(p), round(p))
            cell = cell.inflate(-3, -3)
            for (x, y), (dx, dy) in (((cell.left, cell.top), (1, 1)), ((cell.right, cell.top), (-1, 1)),
                                     ((cell.left, cell.bottom), (1, -1)),
                                     ((cell.right, cell.bottom), (-1, -1))):
                pygame.draw.line(surf, t.ACCENT, (x, y), (x + 6 * dx, y), 2)
                pygame.draw.line(surf, t.ACCENT, (x, y), (x, y + 6 * dy), 2)
