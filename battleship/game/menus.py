"""The pause menu and the settings screen."""

from __future__ import annotations

import pygame

from .. import theme as t
from . import fx
from . import widgets as w
from .app import Scene
from .session import intent


class _List:
    """A vertical list of options, moved with the arrows or the mouse."""

    def __init__(self, rects):
        self.rects, self.focus = rects, 0

    def handle(self, event, sound):
        move = intent(event)
        if event.type == pygame.MOUSEMOTION:
            for i, r in enumerate(self.rects):
                if r.collidepoint(event.pos) and i != self.focus:
                    self.focus = i
                    sound.play("move", .5)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, r in enumerate(self.rects):
                if r.collidepoint(event.pos):
                    self.focus = i
                    return "ok"
        elif move in ("up", "down"):
            self.focus = (self.focus + (1 if move == "down" else -1)) % len(self.rects)
            sound.play("move", .6)
            return None
        return move


class PauseScene(Scene):
    overlay = True
    OPTIONS = ["RESUME", "RESTART", "SETTINGS", "MAIN MENU"]

    def __init__(self, app, owner):
        super().__init__(app)
        self.owner = owner
        self.panel = pygame.Rect(0, 0, 360, 340)
        self.panel.center = (w.W // 2, w.H // 2)
        self.list = _List([pygame.Rect(self.panel.x + 40, self.panel.y + 96 + i * 58, 280, 46)
                           for i in range(len(self.OPTIONS))])

    def handle(self, event) -> None:
        move = self.list.handle(event, self.app.sound)
        if move == "back":
            self.resume()
        elif move == "ok":
            choice = self.OPTIONS[self.list.focus]
            if choice == "RESUME":
                self.resume()
            elif choice == "RESTART":
                self.app.sound.play("select")
                self.app.pop(fade=False)
                self.owner.restart()
            elif choice == "SETTINGS":
                self.app.sound.play("select")
                self.app.push(SettingsScene(self.app))
            else:
                from .title import TitleScene
                self.app.sound.play("back")
                if hasattr(self.owner, "finish"):
                    self.owner.finish()
                self.owner.session.series.__init__()
                self.app.back_to(TitleScene)

    def resume(self) -> None:
        self.app.sound.play("back")
        self.app.pop(fade=False)

    def draw(self, surf) -> None:
        k = fx.ease_out(fx.clamp(self.t / .18))
        veil = pygame.Surface((w.W, w.H), pygame.SRCALPHA)
        veil.fill((5, 10, 14, round(170 * k)))
        surf.blit(veil, (0, 0))
        panel = self.panel.move(0, round((1 - k) * 24))
        w.panel(surf, panel, 248)
        pygame.draw.line(surf, t.ACCENT, panel.topleft, (panel.right - 1, panel.y), 3)
        w.blit_at(surf, w.spaced("PAUSED", 30, t.TEXT, spacing=.2), "midtop",
                  (panel.centerx, panel.y + 30))
        for i, words in enumerate(self.OPTIONS):
            rect = self.list.rects[i].move(0, round((1 - k) * 24))
            w.button(surf, rect, words, focused=self.list.focus == i, primary=i == 0)
        surf.fill("#080f14", (0, w.H - 56, w.W, 56))       # over the hints of the screen below
        w.hints(surf, [("↑↓", "Choose"), ("ENTER", "Select"), ("ESC", "Resume")])


class SettingsScene(Scene):
    ROWS = ["SOUND", "MUSIC", "AI SPEED", "DISPLAY", "BACK"]

    def __init__(self, app):
        super().__init__(app)
        self.list = _List([pygame.Rect(230, 176 + i * 72, 500, 58) for i in range(len(self.ROWS))])

    def value(self, row: str) -> str:
        s = self.app.settings
        if row == "SOUND":
            return "ON" if s.sound else "OFF"
        if row == "MUSIC":
            return "ON" if s.music and s.sound else "OFF"
        if row == "AI SPEED":
            return s.speed.upper()
        if row == "DISPLAY":
            return "FULLSCREEN" if self.app.fullscreen else "WINDOW"
        return ""

    def change(self, row: str, step: int) -> None:
        s = self.app.settings
        if row == "SOUND":
            s.sound = not s.sound
        elif row == "MUSIC":
            s.music = not (s.music and s.sound)
            s.sound = s.sound or s.music                 # music on needs sound on
        elif row == "AI SPEED":
            speeds = ["slow", "normal", "fast"]
            s.speed = speeds[(speeds.index(s.speed) + step) % 3]
        elif row == "DISPLAY":
            self.app.toggle_fullscreen()
        self.app.save_settings()
        self.app.sound.play("move", .8)

    def handle(self, event) -> None:
        move = self.list.handle(event, self.app.sound)
        row = self.ROWS[self.list.focus]
        if move == "back" or (move == "ok" and row == "BACK"):
            self.app.sound.play("back")
            self.app.pop()
        elif move in ("left", "right") and row != "BACK":
            self.change(row, -1 if move == "left" else 1)
        elif move == "ok":
            self.change(row, 1)

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=215)
        w.header(surf, "Settings", "", self.app.now, fx.clamp(self.t / .35))
        for i, row in enumerate(self.ROWS):
            rect = self.list.rects[i]
            focused = self.list.focus == i
            if row == "BACK":
                w.button(surf, pygame.Rect(rect.x, rect.y + 10, 180, 46), "BACK", focused=focused)
                continue
            w.panel(surf, rect, 240 if focused else 215, t.ACCENT if focused else t.BORDER)
            if focused:
                pygame.draw.rect(surf, t.ACCENT, rect, 2, border_radius=t.RADIUS_SM)
            w.blit_at(surf, w.spaced(row, 15, t.TEXT if focused else t.MUTED, spacing=.25),
                      "midleft", (rect.x + 24, rect.centery))
            value = w.spaced(self.value(row), 15, t.ACCENT if focused else t.TEXT, spacing=.2)
            vr = w.blit_at(surf, value, "center", (rect.right - 120, rect.centery))
            if focused:
                cy = rect.centery
                for dx in (-1, 1):
                    ax = vr.left - 18 if dx < 0 else vr.right + 18
                    pygame.draw.polygon(surf, t.ACCENT, [(ax, cy - 7), (ax + 8 * dx, cy), (ax, cy + 7)])
        w.hints(surf, [("↑↓", "Choose"), ("←→", "Change"), ("F11", "Fullscreen"), ("ESC", "Back")])
