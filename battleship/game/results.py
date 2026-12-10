"""After the last ship sinks: who won, how, and what next."""

from __future__ import annotations

import pygame

from .. import theme as t
from . import fx, gfx
from . import widgets as w
from .app import Scene
from .emblems import emblem, family_color
from .match import Series
from .session import VERSUS, intent


class Choices:
    """A row of buttons along the bottom; the first is the brass one."""

    def __init__(self, labels, y=596, width=210, gap=16):
        total = len(labels) * width + (len(labels) - 1) * gap
        x = (w.W - total) // 2
        self.labels = labels
        self.rects = [pygame.Rect(x + i * (width + gap), y, width, 50) for i in range(len(labels))]
        self.focus = 0

    def handle(self, event, sound) -> int | None:
        move = intent(event)
        if event.type == pygame.MOUSEMOTION:
            for i, r in enumerate(self.rects):
                if r.collidepoint(event.pos) and i != self.focus:
                    self.focus = i
                    sound.play("move", .5)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, r in enumerate(self.rects):
                if r.collidepoint(event.pos):
                    return i
        elif move in ("left", "right", "up", "down"):
            step = -1 if move in ("left", "up") else 1
            new = (self.focus + step) % len(self.rects)
            if new != self.focus:
                self.focus = new
                sound.play("move", .6)
        elif move == "ok":
            return self.focus
        return None

    def draw(self, surf, alpha_k: float = 1.0) -> None:
        for i, (rect, words) in enumerate(zip(self.rects, self.labels)):
            r = rect.move(0, round((1 - alpha_k) * 20))
            w.button(surf, r, words, focused=self.focus == i, primary=i == 0)


COUNT_FROM, COUNT_FOR = .35, .7          # the numbers count up over this window


def counting(t: float, start: float = COUNT_FROM, duration: float = COUNT_FOR) -> float:
    return fx.ease_out(fx.progress(t, start, duration))


class Ticker:
    """A soft tick while numbers count up, at most every ``gap`` seconds."""

    def __init__(self, gap: float = .045):
        self.gap, self.last = gap, -1.0

    def update(self, scene, start: float = COUNT_FROM, duration: float = COUNT_FOR) -> None:
        if start <= scene.t <= start + duration and scene.t - self.last >= self.gap:
            self.last = scene.t
            scene.app.sound.play("tick", .35)


def _shots(value: float) -> str:
    return f"{value:.1f}" if value >= 20 else f"{value:.2f}"


class ResultsScene(Scene):
    MODE, LABEL = "DEBRIEF", "AFTER ACTION REPORT"
    def __init__(self, app, session, match, agents):
        super().__init__(app)
        self.session, self.match, self.agents = session, match, agents
        self.picks = list(session.picks)
        self.choices = Choices(["REMATCH", "CHANGE PLAYERS", "MAIN MENU"])
        self.ticker = Ticker()

    def update(self, dt: float) -> None:
        self.ticker.update(self, COUNT_FROM, COUNT_FOR + .3)

    def handle(self, event) -> None:
        picked = self.choices.handle(event, self.app.sound)
        if picked is None and intent(event) == "back":
            picked = 2
        if picked is None:
            return
        self.app.sound.play("select" if picked == 0 else "back")
        if picked == 0:
            from .splash import VersusSplash
            self.app.replace(VersusSplash(self.app, self.session))
        elif picked == 1:
            from .select import PlayerSelectScene
            self.session.series = Series()
            self.app.back_to(PlayerSelectScene)
        else:
            from .title import TitleScene
            self.session.series = Series()
            self.app.back_to(TitleScene)

    def headline(self):
        m = self.match
        if self.session.mode == VERSUS:
            return ("VICTORY", t.ACCENT) if m.human(m.winner) else ("DEFEAT", t.WARN)
        return f"{self.picks[m.winner].name} WINS", t.ACCENT if m.winner == 0 else w.P2

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=215)
        m = self.match
        words, color = self.headline()
        k = fx.ease_out(fx.progress(self.t, 0, .35))
        scale = fx.lerp(1.5, 1.0, k)
        head = w.spaced(words, round(58 * scale), color, spacing=.12)
        w.blit_at(surf, head, "center", (w.W // 2, 96), round(255 * k))
        wins = self.session.series.wins
        winner_shots = m.tally[m.winner].shots
        if self.session.mode == VERSUS:
            how = (f"YOU SANK THEIR FLEET IN {winner_shots} SHOTS" if m.human(m.winner) else
                   f"{self.picks[m.winner].name} SANK YOUR FLEET IN {winner_shots} SHOTS")
        else:
            how = f"FLEET SUNK IN {winner_shots} SHOTS"
        sub = f"{how}   ·   SERIES {wins[0]} – {wins[1]}"
        w.blit_at(surf, w.spaced(sub, 13, t.MUTED, spacing=.22), "center", (w.W // 2, 148),
                  round(255 * fx.clamp(self.t / .5)))
        for seat in (0, 1):
            self.draw_player(surf, seat)
        self.draw_table(surf)
        self.draw_note(surf)
        self.choices.draw(surf, fx.ease_out(fx.progress(self.t, .5, .35)))
        w.hints(surf, [("←→", "Choose"), ("ENTER", "Select"), ("ESC", "Main menu")])

    def draw_player(self, surf, seat) -> None:
        f = self.picks[seat]
        m = self.match
        cx = 170 if seat == 0 else w.W - 170
        k = fx.ease_out_back(fx.progress(self.t, .1 + seat * .08, .5), 1.2)
        cx = round(fx.lerp(cx + (-120 if seat == 0 else 120), cx, k))
        won = m.winner == seat
        color = t.ACCENT if seat == 0 else w.P2
        badge = emblem(f.mark, f.family, 132, f.letter, dim=not won)
        surf.blit(badge, badge.get_rect(center=(cx, 290)))
        if won:
            w.chip(surf, (cx, 206), "Winner", color, anchor="midbottom")
        w.blit_at(surf, w.spaced(f.name, 22, t.TEXT if won else t.MUTED, spacing=.08), "midtop",
                  (cx, 370))
        w.chip(surf, (cx, 404), f.kind, family_color(f.family), anchor="midtop")

    def draw_table(self, surf) -> None:
        m = self.match
        fleet = len(m.config.fleet)
        rows = [("SHOTS", lambda s: m.tally[s].shots, "{}", lambda s: -m.tally[s].shots),
                ("HITS", lambda s: m.tally[s].hits, "{}", lambda s: m.tally[s].hits),
                ("ACCURACY", lambda s: round(100 * m.tally[s].accuracy), "{}%",
                 lambda s: m.tally[s].accuracy),
                ("BEST STREAK", lambda s: m.tally[s].best_streak, "{}",
                 lambda s: m.tally[s].best_streak),
                ("SHIPS SUNK", lambda s: m.tally[s].sunk, "{}/" + str(fleet),
                 lambda s: m.tally[s].sunk)]
        x0, x1, y = 340, w.W - 340, 214
        for i, (label, number, fmt, score) in enumerate(rows):
            k = fx.ease_out(fx.progress(self.t, .25 + i * .07, .3))
            count = counting(self.t, COUNT_FROM + i * .07)
            if k <= 0:
                continue
            yy = y + i * 44
            gfx.draw.line(surf, t.BORDER, (x0, yy + 36), (x1, yy + 36), 1)
            w.blit_at(surf, w.spaced(label, 11, t.FAINT, spacing=.25), "center",
                      (w.W // 2, yy + 18), round(255 * k))
            a, b = score(0), score(1)
            for seat, x, anchor in ((0, x0, "midleft"), (1, x1, "midright")):
                better = (a > b) if seat == 0 else (b > a)
                color = (t.ACCENT if seat == 0 and count >= 1 else
                         w.P2 if count >= 1 else t.TEXT) if better else t.TEXT
                shown = fmt.format(round(number(seat) * count))
                t.text(surf, shown, (x, yy + 18), color, 22, True, anchor)

    def draw_note(self, surf) -> None:
        """How this game compares with each AI's long-run average."""
        notes = []
        for seat in (0, 1):
            f = self.picks[seat]
            if f.shots is not None and self.match.winner == seat:
                took = self.match.tally[seat].shots
                diff = took - f.shots
                if abs(diff) < .5:
                    how = "right on its average"
                elif diff < 0:
                    how = f"{-diff:.1f} shots better than its average"
                else:
                    how = f"{diff:.1f} shots worse than its average"
                notes.append(f"{f.name} averages {_shots(f.shots)} shots here; this game it was {how}.")
        if self.session.mode == VERSUS and not self.match.human(self.match.winner):
            ai = self.picks[1]
            left = self.match.afloat(1)
            notes = [f"{ai.name} got there first. You had {left} of its ships still to find."
                     if left else f"{ai.name} got there first."] + notes
        for i, line in enumerate(notes[:2]):
            t.text(surf, line, (w.W // 2, 498 + i * 24), t.MUTED, 14, False, "center",
                   width=w.W - 120)


class SoloResults(Scene):
    MODE, LABEL = "DEBRIEF", "SOLO HUNT  //  REPORT"
    def __init__(self, app, session, tally, par, env, obs):
        super().__init__(app)
        self.session, self.tally, self.par = session, tally, par
        self.beat = sum(1 for f in par if tally.shots < f.shots)
        self.choices = Choices(["PLAY AGAIN", "CHANGE WATERS", "MAIN MENU"])
        self.ticker = Ticker()
        self.verdict_played = False

    def update(self, dt: float) -> None:
        self.ticker.update(self, .1, .8)
        if not self.verdict_played and self.t >= 1.0:
            self.verdict_played = True
            self.app.sound.play("stamp", .5)

    def handle(self, event) -> None:
        picked = self.choices.handle(event, self.app.sound)
        if picked is None and intent(event) == "back":
            picked = 2
        if picked is None:
            return
        self.app.sound.play("select" if picked == 0 else "back")
        if picked == 0:
            from .battle import SoloScene
            self.app.replace(SoloScene(self.app, self.session))
        elif picked == 1:
            from .select import WatersScene
            self.app.back_to(WatersScene)
        else:
            from .title import TitleScene
            self.app.back_to(TitleScene)

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=215)
        k = fx.ease_out(fx.progress(self.t, 0, .35))
        head = w.spaced("FLEET SUNK", round(54 * fx.lerp(1.4, 1, k)), t.ACCENT, spacing=.12)
        w.blit_at(surf, head, "center", (w.W // 2, 92), round(255 * k))
        shots = self.tally.shots
        count = counting(self.t, .1, .8)
        pop = 1 + .12 * (1 - fx.ease_out(fx.progress(self.t, .9, .25))) if count >= 1 else 1
        big = w.spaced(str(round(shots * count)), round(96 * pop), t.TEXT, spacing=.02)
        w.blit_at(surf, big, "center", (300, 290), round(255 * fx.clamp(self.t / .4)))
        w.blit_at(surf, w.spaced("SHOTS", 16, t.MUTED, spacing=.4), "center", (300, 362))
        acc = round(100 * self.tally.hits / shots) if shots else 0
        t.text(surf, f"{self.tally.hits} hits  ·  {acc}% accuracy", (300, 396), t.MUTED, 14,
               False, "center")
        n = len(self.par)
        verdict = (f"YOU BEAT ALL {n} AIs" if self.beat == n else
                   f"YOU BEAT {self.beat} OF {n} AIs" if self.beat else "THE AIs WIN THIS ONE")
        vk = fx.ease_out_back(fx.progress(self.t, 1.0, .4), 1.4)
        if vk > 0:
            img = w.spaced(verdict, round(18 * fx.lerp(1.6, 1, fx.clamp(vk))),
                           t.ACCENT if self.beat else t.TEXT, spacing=.2)
            w.blit_at(surf, img, "center", (300, 448), round(255 * fx.clamp(vk)))
        t.text(surf, "compared with each AI's average on this board", (300, 474), t.FAINT, 13,
               False, "center")
        self.draw_ladder(surf, 560, 190, 300)
        self.choices.draw(surf, fx.ease_out(fx.progress(self.t, .4, .35)))
        w.hints(surf, [("←→", "Choose"), ("ENTER", "Select"), ("ESC", "Main menu")])

    def draw_ladder(self, surf, x, y, width) -> None:
        rows = list(self.par)
        h = 21 if len(rows) > 10 else 30
        placed = False
        shots = self.tally.shots
        drawn = 0
        for f in rows + [None]:
            if not placed and (f is None or shots < f.shots):
                rect = pygame.Rect(x - 6, y, width + 12, h)
                gfx.draw.rect(surf, t.ACCENT, rect, border_radius=t.RADIUS_SM)
                t.text(surf, "YOU", (x + h + 4, y + h // 2), t.ON_ACCENT, 13, True, "midleft")
                gfx.draw.circle(surf, t.ON_ACCENT, (x + (h - 4) // 2, y + h // 2), (h - 4) // 2)
                surf.blit(emblem("anchor", "you", h - 4), (x, y + 2))
                t.text(surf, str(shots), (x + width, y + h // 2), t.ON_ACCENT, 13, True, "midright")
                y += h
                placed = True
            if f is None:
                break
            beaten = shots < f.shots
            color = t.MUTED if beaten else t.TEXT
            surf.blit(emblem(f.mark, f.family, h - 4, f.letter), (x, y + 2))
            t.text(surf, f.name, (x + h + 4, y + h // 2), color, 13, True, "midleft")
            t.text(surf, _shots(f.shots), (x + width, y + h // 2), color, 13, False, "midright")
            y += h
            drawn += 1
