"""Title: the logo arrives over the open sea, then a list of the four modes,
with a moving picture of the one under the cursor."""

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
    (VERSUS, "YOU vs AI", "Outshoot a machine.", "Hide your fleet, then trade shots with an AI."),
    (AI_VS_AI, "AI vs AI", "Pick two. Watch them race.", "Two AIs, the same seas, best of a series."),
    (SOLO, "SOLO HUNT", "Beat the AIs' par.", "Sink a hidden fleet in fewer shots than they do."),
    (LAB, "AI LAB", "See inside an AI's mind.", "Its odds, its learned values, the exact best move."),
]
LOGO_Y_INTRO = 268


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
        self.bar_y = None                                   # list layout: the sliding highlight
        self.session = Session(board=app.settings.board)
        self.state = "menu" if skip_intro else "intro"
        self.menu_at = -10.0 if skip_intro else None      # when the menu opened (scene time)
        self.focus = 0
        self.glyphs, self.shade, self.logo_w, self.logo_h, self.gap = _logo()
        self.rects = self._layout()
        self.pinged = False
        self.sonar = False

    def _layout(self):
        """Four mode rows, then Settings and Quit."""
        rects = [pygame.Rect(56, 236 + i * 66, 380, 56) for i in range(4)]
        return rects + [pygame.Rect(56, 516, 180, 40), pygame.Rect(56, 560, 180, 40)]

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
        if move in ("up", "down"):
            self.focus = (self.focus + (1 if move == "down" else -1)) % 6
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
            if not self.sonar and self.t > 1.15:            # the rule draws out under the logo
                self.sonar = True
                self.app.sound.play("ping", .6)
            if self.t > 2.0:
                self.state = "press"

    def menu_progress(self) -> float:
        return 0.0 if self.menu_at is None else fx.clamp((self.t - self.menu_at) / .55)

    def draw(self, surf) -> None:
        m = fx.ease_in_out(self.menu_progress())
        dim = round(fx.lerp(140, 200, m))
        # the title's three ships would cross the logo and the menu: once it opens,
        # crossfade to the menu sea, one ship low down
        w.backdrop(surf, self.app.now, dim=dim, fleet=w.MENU_FLEET if m > 0 else w.TITLE_FLEET)
        if 0 < m < 1:
            old = pygame.Surface(surf.get_size())
            w.backdrop(old, self.app.now, dim=dim, fleet=w.TITLE_FLEET)
            old.set_alpha(round(255 * (1 - m)))
            surf.blit(old, (0, 0))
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

    def logo_target(self):
        """Where the logo settles once the menu is open: (centre x, centre y, scale)."""
        scale = .56
        return 56 + self.logo_w * scale / 2, 128, scale

    def draw_logo(self, surf, intro: float, m: float) -> None:
        tx, ty, ts = self.logo_target()
        x_mid = fx.lerp(w.W // 2, tx, m)
        y_mid = fx.lerp(LOGO_Y_INTRO, ty, m)
        scale = fx.lerp(1.0, ts, m)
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
        rect = canvas.get_rect(center=(round(x_mid), round(y_mid)))
        surf.blit(canvas, rect)
        rect = rect.inflate(0, -round(120 * scale))      # just the letters
        # a brass rule drawn out under the letters, with a glint running along it
        k = fx.ease_out(fx.progress(intro, 1.1, .7))
        if k > 0:
            y = rect.bottom + round(fx.lerp(10, 6, m))
            half = rect.w / 2 * k
            cx = rect.centerx
            pygame.draw.line(surf, t.ACCENT, (cx - half, y), (cx + half, y), 3)
            glint = (self.t * .45) % 1.6
            if glint < 1:
                gx = rect.left + rect.w * glint
                layer = pygame.Surface((60, 9), pygame.SRCALPHA)
                for i in range(30):
                    a = round(160 * (1 - abs(i - 15) / 15))
                    pygame.draw.line(layer, (255, 236, 190, a), (i * 2, 4), (i * 2 + 1, 4), 3)
                surf.blit(layer, (gx - 30, y - 4))

    def draw_menu(self, surf) -> None:
        self.draw_list_menu(surf)

    def draw_list_menu(self, surf) -> None:
        """A column of mode names on the left, a large moving picture of the focused one."""
        since = self.t - self.menu_at
        target = self.rects[self.focus].y
        self.bar_y = target if self.bar_y is None else fx.lerp(self.bar_y, target, .3)
        if self.focus < 4:
            bar = pygame.Rect(40, round(self.bar_y), 410, 56)
            layer = pygame.Surface(bar.size, pygame.SRCALPHA)
            for x in range(bar.w):                           # brass fading to the right
                a = round(120 * (1 - x / bar.w) ** 1.5)
                pygame.draw.line(layer, (227, 163, 59, a), (x, 0), (x, bar.h))
            surf.blit(layer, bar.topleft)
            pygame.draw.rect(surf, t.ACCENT, (40, round(self.bar_y), 4, 56))
        for i, (_mode, title, _line, _detail) in enumerate(MODES):
            k = fx.ease_out(fx.progress(since, .12 + i * .06, .35))
            if k <= 0:
                continue
            rect = self.rects[i]
            focused = self.focus == i
            x = rect.x + 16 + round((1 - k) * -40) + (8 if focused else 0)
            color = t.TEXT if focused else t.MUTED
            w.blit_at(surf, w.spaced(title, 30, color, spacing=.1), "midleft", (x, rect.centery),
                      round(255 * k))
        k = fx.ease_out(fx.progress(since, .4, .35))
        for i, words in ((4, "SETTINGS"), (5, "QUIT")):
            rect = self.rects[i]
            focused = self.focus == i
            color = t.ACCENT if focused else t.FAINT
            label = w.spaced(words, 15, color, spacing=.3)
            r = w.blit_at(surf, label, "midleft", (rect.x + 16 + (8 if focused else 0), rect.centery),
                          round(255 * k))
            if focused:
                pygame.draw.polygon(surf, t.ACCENT, [(r.x - 16, r.centery - 5), (r.x - 8, r.centery),
                                                    (r.x - 16, r.centery + 5)])
        # the picture
        k = fx.ease_out(fx.progress(since, .2, .45))
        if k <= 0:
            return
        panel = pygame.Rect(512, 220, 380, 380).move(round((1 - k) * 60), 0)
        if self.focus < 4:                    # the picture is the panel: no frame around it
            _mode, _title, line, detail = MODES[self.focus]
            art = pygame.Rect(panel.x, panel.y, panel.w, 300)
            self.draw_art(surf, art, self.focus, True)
            pygame.draw.rect(surf, t.BORDER, art, 1, border_radius=t.RADIUS_SM)
            t.text(surf, line, (art.x, art.bottom + 20), t.TEXT, 20, True, "topleft")
            t.text(surf, detail, (art.x, art.bottom + 50), t.MUTED, 14, False, "topleft")
        else:
            words = ("Sound, music, AI speed and display." if self.focus == 4
                     else "See you next time.")
            t.text(surf, words, (panel.x, panel.y + 120), t.MUTED, 16, False, "topleft")
        w.hints(surf, [("↑↓", "Choose"), ("ENTER", "Select"), ("ESC", "Back")])

    def draw_art(self, surf, box, i, focused) -> None:
        """A picture per mode, drawn from the game's own pieces at any size."""
        pygame.draw.rect(surf, t.SEA_DARK, box, border_radius=t.RADIUS_SM)
        s = min(box.w, box.h)
        bob = math.sin(self.t * 3) * s * .02 if focused else 0
        if i in (0, 1):                          # the two emblems face each other across the box
            size = round(min(box.h * .6, box.w * .36))
            left = emblem("anchor", "you", size) if i == 0 else emblem("radar", "planner", size)
            right = emblem("network", "network", size, "D")
            pad = round(box.w * .07)
            top = box.centery - size // 2
            surf.blit(left, (box.x + pad, top + bob))
            surf.blit(right, (box.right - pad - size, top - bob))
            vs = w.spaced("VS", max(12, round(s * .12)), t.ACCENT, spacing=.1)
            w.blit_at(surf, vs, "center", (box.centerx, box.centery + round(s * .24)))
            if focused:                                      # a shell arcing between them
                k = (self.t * .9) % 1
                sx = fx.lerp(box.x + pad + size * .8, box.right - pad - size * .8, k)
                sy = box.centery - size * .1 - math.sin(k * math.pi) * s * .28
                pygame.draw.circle(surf, (255, 230, 170), (round(sx), round(sy)), max(2, s // 60))
            return
        box = pygame.Rect(0, 0, s, s).move(box.centerx - s // 2, box.centery - s // 2)
        inner = box.inflate(-round(s * .14), -round(s * .14))
        n = 4
        p = inner.w / n
        sea = pygame.Rect(inner.x, inner.y, round(p * n), round(p * n))
        pygame.draw.rect(surf, t.SEA, sea)

        def cell_rect(c, pad=1):
            return pygame.Rect(round(sea.x + (c % n) * p) + pad, round(sea.y + (c // n) * p) + pad,
                               round(p) - 2 * pad, round(p) - 2 * pad)
        if i == 3:
            heat = [.1, .3, .55, .2, .25, .7, 1.0, .4, .15, .5, .65, .3, .05, .2, .3, .1]
            for c, h in enumerate(heat):
                cell = cell_rect(c)
                k = h if not focused else fx.clamp(h * (.8 + .35 * math.sin(self.t * 2 + c)))
                layer = pygame.Surface(cell.size, pygame.SRCALPHA)
                layer.fill((*t.HEAT, round(200 * k)))
                surf.blit(layer, cell)
        for g in range(1, n):
            pygame.draw.line(surf, "#3d7393", (sea.x + g * p, sea.y), (sea.x + g * p, sea.bottom))
            pygame.draw.line(surf, "#3d7393", (sea.x, sea.y + g * p), (sea.right, sea.y + g * p))
        if i == 3:
            self.bracket(surf, cell_rect(6, 3), max(4, round(p * .25)))
            return
        hit = cell_rect(9).center
        pygame.draw.circle(surf, t.HIT_RIM, hit, max(4, round(p * .2)))
        pygame.draw.circle(surf, t.HIT, hit, max(3, round(p * .15)))
        pygame.draw.circle(surf, t.PEG, cell_rect(0).center, max(2, round(p * .1)))
        c = 7 if not focused else (5 + int(self.t * 1.2) % 3)
        self.bracket(surf, cell_rect(c, 3), max(4, round(p * .25)))

    def bracket(self, surf, cell, arm) -> None:
        for (x, y), (dx, dy) in (((cell.left, cell.top), (1, 1)), ((cell.right, cell.top), (-1, 1)),
                                 ((cell.left, cell.bottom), (1, -1)),
                                 ((cell.right, cell.bottom), (-1, -1))):
            pygame.draw.line(surf, t.ACCENT, (x, y), (x + arm * dx, y), 2)
            pygame.draw.line(surf, t.ACCENT, (x, y), (x, y + arm * dy), 2)
