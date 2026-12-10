"""AI Lab: one AI plays a hidden board while you see what it believes.

Four views, keys 1-4 (see ``battleship/analysis.py``): the heat map, what a
learned agent expects (-Q), the exact Q* and the information gain. On 4 x 4
every shot also gets a verdict: was it among the best moves, or how many
expected shots did it cost? For a DQN, S opens every layer of its network
(``battleship/game/network.py``).
"""

from __future__ import annotations

import math

import pygame

from .. import theme as t
from ..analysis import Study
from ..art import BoardArt
from ..config import label
from ..env import Result
from . import fx, gfx, roster
from . import widgets as w
from .app import Loader, Scene
from .battle import Popups, impact_fx
from .emblems import emblem, family_color
from .splash import build_agents

ORDER = ("p", "v", "q", "i")
VIEW_NAMES = {"p": "HEAT MAP", "v": "LEARNED", "q": "EXACT Q*", "i": "INFO GAIN"}
VIEW_KEYS = {pygame.K_1: "p", pygame.K_2: "v", pygame.K_3: "q", pygame.K_4: "i"}
PLANNER_NAMES = {"optimal": "OPTIMAL", "greedy": "BELIEF", "infogain": "INFO GAIN"}


def view_line(study: Study) -> str:
    view = study.view
    if view == "p":
        if study.kind == "score / best":
            return "How many ways the remaining ships fit over each square, against the best."
        if study.kind == "odds":
            return "This AI keeps no odds of its own. These are the exact odds from the shots so far."
        return "Its own odds that each square hides a ship. Brighter is likelier."
    if view == "v":
        what = "network" if study.learned_kind == "network" else "table"
        return f"Its {what}'s guess of shots still needed after firing there (-Q). Lower is better."
    if view == "q":
        return "The exact expected shots still needed, playing perfectly after. Lower is better."
    return "Bits about the hidden fleet each shot would reveal, on average. Higher is better."


class LabScene(Scene):
    MODE, LABEL = "ANALYSIS", "AI LAB  //  INSIDE THE MODEL"
    GRID = 452
    PANEL_X, PANEL_W = 568, 348

    def __init__(self, app, session, seed: int = 0, view: str | None = None, agent=None,
                 config=None):
        super().__init__(app)
        self.session = session
        self.player = session.picks[0]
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
        self.verdict_at = -10.0
        seg_w = (self.PANEL_W - 3 * 6) // 4
        self.segments = [pygame.Rect(self.PANEL_X + i * (seg_w + 6), 304, seg_w, 34) for i in range(4)]

        def load():
            made = agent if agent is not None else build_agents(session.board, [self.player, None])[0]
            study = Study(self.config, made, seed)
            if view:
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
                self.verdict_at = self.t
            elif self.busy_kind == "step" and busy.result is not None:
                self.after_shot(busy.result)
            elif self.busy_kind in ("new", "view"):
                self.verdict_at = self.t
        if self.auto and self.study is not None and self.busy is None and self.t >= self.next_auto:
            if self.study.done:
                self.auto = False
            else:
                self.step()

    def step(self) -> None:
        if self.study is not None and not self.study.done and self.busy is None:
            verdict = self.study.verdict()
            self.run(self.study.step, "step")
            self.last_verdict = verdict
            self.next_auto = self.t + max(.3, self.app.settings.delay * 1.6)

    def after_shot(self, shot) -> None:
        self.fresh = (shot.cell, self.t, shot.result is not Result.MISS)
        self.verdict_at = self.t
        impact_fx(self.particles, self.popups, self.app.shake, self.app.sound,
                  self.art.cells[shot.cell].center, shot.result, shot.sunk_length, self.art.pitch)
        words = {Result.MISS: "miss", Result.HIT: "hit", Result.SUNK: "sunk"}[shot.result]
        self.message = f"Shot {shot.number}: {label(shot.cell, self.config)} {words}"
        verdict = getattr(self, "last_verdict", None)
        if verdict is not None:
            self.message += "  ·  optimal" if verdict[0] == "optimal" else f"  ·  cost {verdict[1]:.2f}"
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
        if self.study is None or view == self.study.view:
            return
        if view not in self.study.views():
            self.app.sound.play("locked")
            return
        self.app.sound.play("move")
        self.run(lambda: self.study.set_view(view), "view")

    def finish(self) -> None:
        if self.busy is not None:                    # a step may still be filling the tables
            self.busy.wait(10)
        if self.study is not None:
            self.study.finish()

    def restart(self) -> None:
        self.new_board()

    # --- input ------------------------------------------------------------------

    def handle(self, event) -> None:
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.art.cell_at(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for view, rect in zip(ORDER, self.segments):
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
                self.app.sound.play("move")
            elif key == pygame.K_h:
                self.reveal = not self.reveal
            elif key in (pygame.K_n, pygame.K_r):
                self.new_board()
            elif key in VIEW_KEYS:
                self.set_view(VIEW_KEYS[key])
            elif key == pygame.K_s:
                self.open_network()

    def open_network(self) -> None:
        """S: every layer of the network, for a DQN (needs PyTorch, as DQNs do)."""
        if self.study is None or self.busy is not None or self.study.learned_kind != "network":
            self.app.sound.play("locked")
            return
        from .network import NetworkScene
        self.app.sound.play("move")
        self.app.push(NetworkScene(self.app, self))

    # --- formatting -------------------------------------------------------------

    def fmt(self, value: float, view: str | None = None) -> str:
        view = view or self.study.view
        return f"{round(100 * value)}" if view == "p" else f"{value:.2f}"

    def unit(self, view: str | None = None) -> str:
        return {"p": "%", "v": " shots", "q": " shots", "i": " bits"}[view or self.study.view]

    # --- drawing ----------------------------------------------------------------

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=232, fleet=())
        board = "HARBOR  ·  4 × 4" if self.config.size <= 6 else "OPEN SEA  ·  10 × 10"
        w.header(surf, "AI lab", board, self.app.now, fx.clamp(self.t / .35))
        study = self.study
        now = int(self.app.now * 1000)
        if study is None:
            self.art.draw_sea(surf, now, t.BORDER)
            self.art.draw_grid(surf)
        else:
            self.draw_board(surf, study, now)
        self.particles.draw(surf)
        self.popups.draw(surf)
        color = t.ACCENT if study is not None and study.done else t.MUTED
        t.text(surf, self.message, (self.art.rect.centerx, self.art.rect.bottom + 26), color, 15,
               True, "center")
        self.draw_panel(surf)
        if self.busy is not None:
            self.draw_busy(surf)
        pace = "Stop" if self.auto else "Auto play"
        hints = [("SPACE", "Next shot"), ("A", pace), ("1-4", "Views"),
                 ("H", "Hide fleet" if self.reveal else "Show fleet"), ("N", "New board"),
                 ("ESC", "Pause")]
        if study is not None and study.learned_kind == "network":
            hints.insert(3, ("S", "Network"))
        w.hints(surf, hints, y=w.H - 38)

    def draw_board(self, surf, study, now) -> None:
        overlay = {}
        if not study.done:
            values = study.values()
            rgb = t.INFO if study.view == "i" else t.HEAT
            small = self.config.size > 6
            for c, k in study.strengths().items():
                words = None if small and study.view != "p" else self.fmt(values[c])
                overlay[c] = (rgb, k, words)
        fresh = None
        if self.fresh is not None:
            cell, at, hit = self.fresh
            fresh = (cell, round((self.t - at) * 1000), hit)
        self.art.draw(surf, study.observation.board, study.layout, now,
                      show_ships=self.reveal or study.done, overlay=overlay,
                      target=None, fresh=fresh, frame=t.ACCENT)
        if not study.done and study.target is not None:      # the aim, breathing
            pulse = .5 + .5 * math.sin(self.t * 5)
            cell = self.art.cells[study.target].inflate(round(4 * pulse), round(4 * pulse))
            gfx.draw.rect(surf, t.SHADOW, cell.inflate(2, 2), 3, border_radius=3)   # shows on bright heat
            gfx.draw.rect(surf, t.ACCENT, cell, 1, border_radius=2)
            self.art.draw_target(surf, study.target)
            best = study.others().get("optimal", [])
            if study.view in ("q", "v") and best and study.target not in best:
                for c in best:                                  # where perfect play would fire
                    self.art.draw_target(surf, c, w.P2)
        self.draw_tooltip(surf, study)

    def draw_tooltip(self, surf, study) -> None:
        if self.hover is None or study.done:
            return
        parts = [label(self.hover, self.config)]
        for view in ("p", "v", "q"):
            if view in study.views():
                values = study.values(view)
                if self.hover in values:
                    name = {"p": "odds", "v": "learned", "q": "exact"}[view]
                    parts.append(f"{name} {self.fmt(values[self.hover], view)}{self.unit(view)}")
        if len(parts) == 1:
            return
        img = t.font(13, True).render("   ".join(parts), True, t.TEXT)
        cell = self.art.cells[self.hover]
        box = img.get_rect().inflate(18, 10)
        box.midbottom = (cell.centerx, cell.y - 4)
        if box.top < self.art.rect.top:                    # keep the column letters clear
            box.midtop = (cell.centerx, cell.bottom + 4)
        box.clamp_ip(surf.get_rect())
        gfx.draw.rect(surf, t.TOOLTIP, box, border_radius=t.RADIUS_SM)
        gfx.draw.rect(surf, t.ACCENT, box, 1, border_radius=t.RADIUS_SM)
        surf.blit(img, img.get_rect(center=box.center))

    def draw_panel(self, surf) -> None:
        x, width = self.PANEL_X, self.PANEL_W
        y = 150
        f = self.player
        surf.blit(emblem(f.mark, f.family, 64, f.letter), (x, y))
        w.blit_at(surf, w.spaced(f.name, 24, t.TEXT, spacing=.08), "topleft", (x + 80, y + 4))
        w.chip(surf, (x + 80, y + 40), f.kind, family_color(f.family))
        study = self.study
        self.draw_next_shot(surf, study, x, 236, width)
        self.draw_segments(surf, study)
        if study is None:
            return
        y = w.paragraph(surf, view_line(study), (x, 352), width, t.MUTED, 13, 1.3)
        if study.done:
            return
        if study.view == "v" and study.learned and not study.learned["seen"]:
            y = w.paragraph(surf, "It never saw this board in training, so every square sits at "
                                  "its starting value and it fires at the first one.",
                            (x, y + 6), width, t.WARN, 13, 1.3)
        ranked = study.ranked(5)
        if ranked:
            y += 12
            t.text(surf, "TOP SQUARES", (x, y), t.FAINT, 11, True)
            y += 20
            strengths = study.strengths()
            top = max(strengths.values(), default=1) or 1
            color = t.INFO if study.view == "i" else t.ACCENT
            for c, v in ranked:
                mine = c == study.target
                t.text(surf, label(c, self.config), (x, y + 9), t.ACCENT if mine else t.TEXT, 14,
                       True, "midleft")
                frac = fx.clamp(strengths.get(c, 0) / top)
                grow = fx.ease_out(fx.clamp((self.t - self.verdict_at) / .4))
                w.bar(surf, pygame.Rect(x + 44, y + 5, 210, 8), max(.04, frac * grow), color)
                t.text(surf, f"{self.fmt(v)}{self.unit() if study.view == 'p' else ''}",
                       (x + width, y + 9), t.MUTED, 13, True, "midright")
                y += 24
        self.draw_compare(surf, study, x, y + 8, width)

    def draw_next_shot(self, surf, study, x, y, width) -> None:
        t.text(surf, "NEXT SHOT", (x, y), t.FAINT, 11, True)
        if study is None:
            return
        if study.done:
            t.text(surf, "DONE", (x, y + 14), t.MUTED, 34, True)
            return
        if study.target is None:
            return
        k = fx.ease_out_back(fx.clamp((self.t - self.verdict_at) / .3), 1.4)
        size = max(10, round(34 * (.6 + .4 * k)))
        rect = t.text(surf, label(study.target, self.config), (x, y + 17 + (34 - size) // 2),
                      t.ACCENT, size, True)
        right = x + width                                    # the value stops short of the chip
        verdict = study.verdict()
        if verdict is not None:
            if verdict[0] == "optimal":
                words, color = "OPTIMAL MOVE", t.GOOD
            else:
                words, color = f"+{verdict[1]:.2f} SHOTS VS BEST", t.WARN
            right = w.chip(surf, (x + width, y + 26), words, color, anchor="topright").left - 10
        values = study.values()
        if study.target in values:
            words = f"{self.fmt(values[study.target])}{self.unit()}"
            f = t.font(16, True)
            if rect.right + 14 + f.size(words)[0] > right:    # wide letters: drop the unit
                words = self.fmt(values[study.target])
            if rect.right + 14 + f.size(words)[0] <= right:
                t.text(surf, words, (rect.right + 14, y + 30), t.TEXT, 16, True)

    def draw_compare(self, surf, study, x, y, width) -> None:
        lines = []
        target = study.target
        if study.learned and study.q is not None and target in study.q["q"]:
            learned = study.learned["est"][target]
            exact = study.q["q"][target]
            lines.append((f"At {label(target, self.config)}: it expects {learned:.2f} shots, "
                          f"the truth is {exact:.2f}", t.TEXT))
        for key, cells in study.others().items():
            if target not in cells and cells:
                names = ", ".join(label(c, self.config) for c in sorted(cells)[:3])
                lines.append((f"{PLANNER_NAMES[key]} would fire {names}", w.P2))
        f = t.font(13, True)
        rows = [(row, color) for words, color in lines[:3] for row in w.wrap(words, f, width)]
        for words, color in rows[:4]:                        # wrapped, never cut off
            t.text(surf, words, (x, y), color, 13, True)
            y += 20

    def draw_segments(self, surf, study) -> None:
        views = study.views() if study is not None else ()
        for view, rect in zip(ORDER, self.segments):
            able = view in views
            on = able and study.view == view
            if on:
                gfx.draw.rect(surf, t.ACCENT, rect, border_radius=t.RADIUS_SM)
            else:
                gfx.draw.rect(surf, t.SURFACE, rect, border_radius=t.RADIUS_SM)
                gfx.draw.rect(surf, t.BORDER, rect, 1, border_radius=t.RADIUS_SM)
            color = t.ON_ACCENT if on else (t.TEXT if able else t.FAINT)
            name = VIEW_NAMES[view]
            label = w.spaced(name, 10, color, spacing=.14)
            if label.get_width() > rect.w - 8:              # wide letters (the arcade look)
                label = w.spaced(name, 10, color, spacing=0)
            if label.get_width() > rect.w - 8:
                label = w.spaced(name.split()[0], 10, color, spacing=0)
            w.blit_at(surf, label, "center", rect.center)

    def draw_busy(self, surf) -> None:
        kinds = {"load": "LOADING THE AI", "view": "WORKING IT OUT", "new": "NEW BOARD",
                 "step": ""}
        words = kinds.get(self.busy_kind, "")
        if self.study is not None and self.study.needs_solve and self.busy_kind != "step":
            words = "SOLVING THE GAME  ·  ONCE, ABOUT 10 SECONDS"
        if not words:
            return
        rect = self.art.rect
        veil = gfx.Surface(rect.size, pygame.SRCALPHA)
        veil.fill((*t.rgb(t.VEIL), 170))
        surf.blit(veil, rect.topleft)
        cx, cy = rect.center
        for k in range(3):
            phase = (self.t * 1.2 + k / 3) % 1
            r = round(10 + 60 * phase)
            ring = gfx.Surface((r * 2 + 4, r * 2 + 4), pygame.SRCALPHA)
            gfx.draw.circle(ring, (*t.rgb(t.ACCENT), round(200 * (1 - phase))), (r + 2, r + 2), r, 2)
            surf.blit(ring, (cx - r - 2, cy - 30 - r - 2))
        a = self.t * 4
        gfx.draw.line(surf, t.ACCENT, (cx, cy - 30),
                         (cx + 40 * math.cos(a), cy - 30 + 40 * math.sin(a)), 2)
        w.blit_at(surf, w.spaced(words, 13, t.TEXT, spacing=.22), "center", (cx, cy + 60))
