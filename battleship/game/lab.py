"""AI Lab: one AI plays a hidden board while you see what it believes."""

from __future__ import annotations

import math

import pygame

from .. import theme as t
from ..analysis import Study
from ..art import BoardArt
from ..config import label
from ..env import Result
from . import fx, roster
from . import widgets as w
from .app import Loader, Scene
from .battle import Popups, impact_fx
from .emblems import FAMILY_COLORS, emblem
from .splash import build_agents

VIEW_NAMES = {"p": "HEAT MAP", "q": "Q*", "i": "INFO GAIN"}
VIEW_LINES = {
    "p": "How likely each square is to hide a ship. Brighter is likelier.",
    "q": "Expected shots still needed after firing there. Lower is better.",
    "i": "How many bits about the hidden fleet each shot would reveal.",
}
DENSITY_LINE = "How many ways the remaining ships fit over each square, against the best."
PLANNER_NAMES = {"optimal": "OPTIMAL", "greedy": "BELIEF", "infogain": "INFO GAIN"}


class LabScene(Scene):
    GRID = 452

    def __init__(self, app, session, seed: int = 0, view: str = "p", agent=None, config=None):
        super().__init__(app)
        self.session = session
        self.fighter = session.picks[0]
        self.config = config or roster.board_config(session.board)
        self.art = BoardArt(self.config, 76, 160, self.GRID)
        self.particles = fx.Particles(4)
        self.popups = Popups()
        self.study: Study | None = None
        self.auto = False
        self.reveal = False
        self.next_auto = 0.0
        self.fresh = None
        self.hover = None
        self.message = ""
        self.want_view = view
        self.segments = [pygame.Rect(568 + i * 118, 300, 112, 36) for i in range(3)]
        start_seed = seed

        def load():
            made = agent if agent is not None else build_agents(session.board, [self.fighter, None])[0]
            study = Study(self.config, made, start_seed)
            if view != "p":
                study.set_view(view)
            return study
        self.busy: Loader | None = Loader(load)
        self.busy_kind = "load"

    # --- background work ---------------------------------------------------------

    def run(self, work, kind: str) -> None:
        if self.busy is None:
            self.busy, self.busy_kind = Loader(work), kind

    def update(self, dt: float) -> None:
        self.particles.update(dt)
        self.popups.update(dt)
        if self.busy is not None and self.busy.done:
            busy, self.busy = self.busy, None
            if busy.error is not None:
                self.message = f"Could not run this AI: {busy.error}"
                return
            if self.busy_kind == "load":
                self.study = busy.result
                self.next_auto = self.t + .6
            elif self.busy_kind == "step" and busy.result is not None:
                self.after_shot(busy.result)
        if self.auto and self.study is not None and self.busy is None and self.t >= self.next_auto:
            if self.study.done:
                self.auto = False
            else:
                self.step()

    def step(self) -> None:
        if self.study is not None and not self.study.done:
            self.run(self.study.step, "step")
            self.next_auto = self.t + max(.25, self.app.settings.delay * 1.4)

    def after_shot(self, shot) -> None:
        self.fresh = (shot.cell, self.t, shot.result is not Result.MISS)
        impact_fx(self.particles, self.popups, self.app.shake, self.app.sound,
                  self.art.cells[shot.cell].center, shot.result, shot.sunk_length, self.art.pitch)
        words = {Result.MISS: "miss", Result.HIT: "hit", Result.SUNK: "sunk"}[shot.result]
        self.message = f"Shot {shot.number}: {label(shot.cell, self.config)} {words}"
        if self.study.done:
            self.message = f"Fleet sunk in {shot.number} shots"
            self.app.sound.play("win", .7)
            self.auto = False

    def new_board(self) -> None:
        if self.study is not None:
            seed = self.study.seed + 1
            self.fresh, self.message = None, ""
            self.run(lambda: self.study.new_game(seed), "new")
            self.app.sound.play("swoosh", .6)

    def set_view(self, view: str) -> None:
        if self.study is None or view not in self.study.views() or view == self.study.view:
            if self.study is not None and view not in self.study.views():
                self.app.sound.play("locked")
            return
        self.app.sound.play("move")
        self.run(lambda: self.study.set_view(view), "view")

    def finish(self) -> None:
        if self.study is not None:
            self.study.finish()

    def restart(self) -> None:
        self.new_board()

    # --- input ------------------------------------------------------------------

    def handle(self, event) -> None:
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.art.cell_at(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for view, rect in zip(("p", "q", "i"), self.segments):
                if rect.collidepoint(event.pos):
                    self.set_view(view)
                    return
            if self.art.rect.collidepoint(event.pos):
                self.step()
        elif event.type == pygame.KEYDOWN:
            key = event.key
            if key == pygame.K_ESCAPE:
                from .menus import PauseScene
                self.app.sound.play("back")
                self.app.push(PauseScene(self.app, self))
            elif key in (pygame.K_SPACE, pygame.K_RIGHT, pygame.K_RETURN):
                self.step()
            elif key == pygame.K_a:
                self.auto = not self.auto and self.study is not None and not self.study.done
                self.next_auto = self.t
            elif key == pygame.K_h:
                self.reveal = not self.reveal
            elif key in (pygame.K_n, pygame.K_r):
                self.new_board()
            elif key in (pygame.K_1, pygame.K_p):
                self.set_view("p")
            elif key in (pygame.K_2, pygame.K_q):
                self.set_view("q")
            elif key in (pygame.K_3, pygame.K_i):
                self.set_view("i")

    # --- drawing ----------------------------------------------------------------

    def fmt(self, value: float) -> str:
        view = self.study.view
        if view == "q":
            return f"{value:.2f}"
        if view == "i":
            return f"{value:.2f}"
        return f"{round(100 * value)}"

    def unit(self) -> str:
        return {"p": "%", "q": " shots", "i": " bits"}[self.study.view]

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=232, fleet=())
        board = "HARBOR  ·  4 × 4" if self.session.board == "mini" else "OPEN SEA  ·  10 × 10"
        w.header(surf, "AI lab", board, self.app.now, fx.clamp(self.t / .35))
        study = self.study
        now = int(self.app.now * 1000)
        if study is None:
            self.art.draw_sea(surf, now, t.BORDER)
            self.art.draw_grid(surf)
        else:
            overlay = {}
            if not study.done:
                strengths = study.strengths()
                values = study.values()
                rgb = t.INFO if study.view == "i" else t.HEAT
                small = self.config.size > 6
                for c, k in strengths.items():
                    words = None if small and study.view != "p" else self.fmt(values[c])
                    overlay[c] = (rgb, k, words)
            fresh = None
            if self.fresh is not None:
                cell, at, hit = self.fresh
                fresh = (cell, round((self.t - at) * 1000), hit)
            self.art.draw(surf, study.observation.board, study.layout, now,
                          show_ships=self.reveal or study.done, overlay=overlay,
                          target=study.target, fresh=fresh, frame=t.ACCENT)
            self.draw_tooltip(surf)
        self.particles.draw(surf)
        self.popups.draw(surf)
        t.text(surf, self.message, (self.art.rect.centerx, self.art.rect.bottom + 26),
               t.ACCENT if study is not None and study.done else t.MUTED, 15, True, "center")
        self.draw_panel(surf)
        if self.busy is not None:
            self.draw_busy(surf)
        pace = "Stop" if self.auto else "Auto play"
        w.hints(surf, [("SPACE", "Next shot"), ("A", pace), ("1 2 3", "Views"),
                       ("H", "Hide fleet" if self.reveal else "Show fleet"), ("N", "New board"),
                       ("ESC", "Pause")], y=w.H - 38)

    def draw_tooltip(self, surf) -> None:
        study = self.study
        if self.hover is None or study is None or study.done:
            return
        values = study.values()
        if self.hover not in values:
            return
        words = f"{label(self.hover, self.config)}  ·  {self.fmt(values[self.hover])}{self.unit()}"
        img = t.font(13, True).render(words, True, t.TEXT)
        cell = self.art.cells[self.hover]
        box = img.get_rect().inflate(16, 10)
        box.midbottom = (cell.centerx, cell.y - 4)
        box.clamp_ip(surf.get_rect())
        pygame.draw.rect(surf, "#0b141a", box, border_radius=t.RADIUS_SM)
        pygame.draw.rect(surf, t.ACCENT, box, 1, border_radius=t.RADIUS_SM)
        surf.blit(img, img.get_rect(center=box.center))

    def draw_panel(self, surf) -> None:
        x, y, width = 568, 150, 348
        f = self.fighter
        surf.blit(emblem(f.mark, f.family, 64, f.letter), (x, y))
        w.blit_at(surf, w.spaced(f.name, 24, t.TEXT, spacing=.08), "topleft", (x + 80, y + 4))
        w.chip(surf, (x + 80, y + 40), f.kind, FAMILY_COLORS[f.family])
        study = self.study
        y = 238
        t.text(surf, "NEXT SHOT", (x, y), t.FAINT, 11, True)
        if study is not None and study.target is not None:
            cell = label(study.target, self.config)
            t.text(surf, cell, (x, y + 14), t.ACCENT, 34, True)
            values = study.values()
            if study.target in values:
                v = f"{self.fmt(values[study.target])}{self.unit()}"
                t.text(surf, v, (x + 96, y + 30), t.TEXT, 16, True)
        elif study is not None and study.done:
            t.text(surf, "DONE", (x, y + 14), t.MUTED, 34, True)
        self.draw_segments(surf)
        if study is None:
            return
        y = 352
        if study.view == "p" and study.kind == "score / best":
            line = DENSITY_LINE
        elif study.views():
            line = VIEW_LINES[study.view]
        else:
            line = ("Heat maps come from the planners and Density. For this AI, watch "
                    "where it aims.")
        y = w.paragraph(surf, line, (x, y), width, t.MUTED, 13, 1.3)
        ranked = study.ranked(5) if not study.done else []
        if ranked:
            y += 12
            t.text(surf, "TOP SQUARES", (x, y), t.FAINT, 11, True)
            y += 20
            strengths = study.strengths()
            top = max(strengths.values(), default=1) or 1
            for c, v in ranked:
                t.text(surf, label(c, self.config), (x, y + 9), t.TEXT, 14, True, "midleft")
                color = (196, 178, 255) if study.view == "i" else t.ACCENT
                w.bar(surf, pygame.Rect(x + 44, y + 5, 210, 8), max(.04, strengths.get(c, 0) / top), color)
                t.text(surf, f"{self.fmt(v)}{self.unit() if study.view == 'p' else ''}",
                       (x + width, y + 9), t.MUTED, 13, True, "midright")
                y += 24
        others = study.others() if not study.done else {}
        compare = []
        for key, cells in others.items():
            if study.target not in cells and cells:
                names = ", ".join(label(c, self.config) for c in sorted(cells)[:3])
                compare.append(f"{PLANNER_NAMES[key]} would fire {names}")
        if compare:
            y += 8
            for line in compare[:2]:
                t.text(surf, line, (x, y), w.P2, 13, True, width=width)
                y += 20

    def draw_segments(self, surf) -> None:
        study = self.study
        views = study.views() if study is not None else ()
        for view, rect in zip(("p", "q", "i"), self.segments):
            able = view in views
            on = able and study.view == view
            if on:
                pygame.draw.rect(surf, t.ACCENT, rect, border_radius=t.RADIUS_SM)
            else:
                pygame.draw.rect(surf, t.SURFACE, rect, border_radius=t.RADIUS_SM)
                pygame.draw.rect(surf, t.BORDER, rect, 1, border_radius=t.RADIUS_SM)
            color = t.ON_ACCENT if on else (t.TEXT if able else t.FAINT)
            w.blit_at(surf, w.spaced(VIEW_NAMES[view], 11, color, spacing=.18), "center", rect.center)

    def draw_busy(self, surf) -> None:
        kinds = {"load": "LOADING THE AI", "view": "WORKING IT OUT", "new": "NEW BOARD",
                 "step": ""}
        words = kinds.get(self.busy_kind, "")
        if self.study is not None and self.study.needs_solve and self.busy_kind != "step":
            words = "SOLVING THE GAME  ·  ONCE, ABOUT 10 SECONDS"
        if not words:
            return
        rect = self.art.rect
        veil = pygame.Surface(rect.size, pygame.SRCALPHA)
        veil.fill((6, 12, 17, 170))
        surf.blit(veil, rect.topleft)
        cx, cy = rect.center
        for k in range(3):
            phase = (self.t * 1.2 + k / 3) % 1
            r = round(10 + 60 * phase)
            ring = pygame.Surface((r * 2 + 4, r * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(ring, (227, 163, 59, round(200 * (1 - phase))), (r + 2, r + 2), r, 2)
            surf.blit(ring, (cx - r - 2, cy - 30 - r - 2))
        a = self.t * 4
        pygame.draw.line(surf, t.ACCENT, (cx, cy - 30), (cx + 40 * math.cos(a), cy - 30 + 40 * math.sin(a)), 2)
        w.blit_at(surf, w.spaced(words, 13, t.TEXT, spacing=.22), "center", (cx, cy + 60))
