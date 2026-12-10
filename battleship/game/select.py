"""Choose the waters (board size), then the players."""

from __future__ import annotations

import math
import random

import pygame

from .. import theme as t
from ..art import BoardArt
from ..env import CellState
from ..layout import random_layout
from . import fx, gfx, roster
from . import widgets as w
from .app import Scene
from .emblems import emblem, family_color
from .session import AI_VS_AI, LAB, MODE_NAMES, SOLO, VERSUS, intent

WATERS = [  # (board, name, size line)
    ("mini", "HARBOR", "4 × 4  ·  2 SHIPS"),
    ("classic", "OPEN SEA", "10 × 10  ·  5 SHIPS"),
]
FAMILIES = [("rules", "RULES"), ("planner", "PLANNERS"), ("table", "Q-TABLES"),
            ("network", "NEURAL NETS")]


def seat_color(seat: int):
    return t.ACCENT if seat == 0 else w.P2


class WatersScene(Scene):
    MODE, LABEL = "CHARTING", "SELECT WATERS"
    def __init__(self, app, session):
        super().__init__(app)
        self.session = session
        self.focus = 0 if session.board == "mini" else 1
        self.rects = [pygame.Rect(96 + i * 396, 150, 372, 430) for i in range(2)]
        self.boards = []
        for i, (board, *_rest) in enumerate(WATERS):
            config = roster.board_config(board)
            grid = 220
            r = self.rects[i]
            art = BoardArt(config, r.centerx - grid // 2, r.y + 44, grid)
            layout = random_layout(config, random.Random(11 + i))
            self.boards.append((art, layout, [CellState.UNKNOWN] * config.num_cells))
        self.counts = [sum(1 for f in roster.players(b) if f.available and not f.human)
                       for b, *_ in WATERS]

    def handle(self, event) -> None:
        move = intent(event)
        if event.type == pygame.MOUSEMOTION:
            for i, r in enumerate(self.rects):
                if r.collidepoint(event.pos) and i != self.focus:
                    self.focus = i
                    self.app.sound.play("move", .5)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, r in enumerate(self.rects):
                if r.collidepoint(event.pos):
                    self.focus = i
                    self.choose()
        elif move in ("left", "right"):
            new = 0 if move == "left" else 1
            if new != self.focus:
                self.focus = new
                self.app.sound.play("move", .6)
        elif move == "ok":
            self.choose()
        elif move == "back":
            self.app.sound.play("back")
            self.app.pop()

    def choose(self) -> None:
        board = WATERS[self.focus][0]
        self.session.board = self.app.settings.board = board
        self.app.save_settings()
        self.app.sound.play("select")
        mode = self.session.mode
        if mode == SOLO:
            from .battle import SoloScene
            self.app.push(SoloScene(self.app, self.session))
        else:
            self.app.push(PlayerSelectScene(self.app, self.session))

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=205)
        w.header(surf, "Choose your waters", MODE_NAMES[self.session.mode], self.app.now,
                 fx.clamp(self.t / .35))
        for i, (_board, name, line) in enumerate(WATERS):
            k = fx.ease_out(fx.progress(self.t, .05 + i * .08, .4))
            rect = self.rects[i].move(0, round((1 - k) * 40))
            focused = self.focus == i
            if focused:
                rect = rect.move(0, -4)
            w.panel(surf, rect, 240 if focused else 215, t.ACCENT if focused else t.BORDER)
            if focused:
                w.focus(surf, rect)
            art, layout, board_state = self.boards[i]
            art.rect.topleft = (rect.centerx - art.rect.w // 2, rect.y + 44)
            dx, dy = art.rect.x - art.cells[0].x, art.rect.y - art.cells[0].y
            if dx or dy:
                art.cells = [c.move(dx, dy) for c in art.cells]
            art.draw_sea(surf, int(self.app.now * 1000), t.ACCENT if focused else None)
            art.draw_grid(surf, labels=False)
            art.draw_ships(surf, layout, board_state, True)
            y = art.rect.bottom + 34
            w.blit_at(surf, w.spaced(name, 32, t.TEXT, spacing=.14), "midtop", (rect.centerx, y))
            w.blit_at(surf, w.spaced(line, 13, t.ACCENT if focused else t.MUTED, spacing=.22),
                      "midtop", (rect.centerx, y + 50))
            w.chip(surf, (rect.centerx, y + 84), f"{self.counts[i]} AIs ready", t.MUTED,
                   anchor="midtop")
        w.hints(surf, [("←→", "Choose"), ("ENTER", "Select"), ("ESC", "Back")])


class PlayerSelectScene(Scene):
    MODE, LABEL = "MUSTER", "SELECT PLAYERS"
    GRID_X, GRID_Y = 270, 120
    GRID_BOTTOM = 655                    # the key hints sit below
    CARD_W, CARD_H, CARD_GAP, ROW_GAP, LABEL_H = 78, 86, 8, 10, 18
    PANEL_W = 214

    def __init__(self, app, session):
        super().__init__(app)
        self.session = session
        self.board = session.board
        everyone = [f for f in roster.players(self.board) if not f.human]
        self.rows = [[f for f in everyone if f.family == fam] for fam, _ in FAMILIES]
        self.cards = []                                 # (player, rect, family row), reading order
        # A family with more players than fit before the right panel goes on to a second
        # line, and the cards get a little shorter if every line would not fit otherwise.
        right = w.W - 30 - self.PANEL_W - 12
        per_line = (right - self.GRID_X + self.CARD_GAP) // (self.CARD_W + self.CARD_GAP)
        lines = [(r, row[k:k + per_line]) for r, row in enumerate(self.rows)
                 for k in range(0, len(row), per_line)]
        families = sum(1 for row in self.rows if row)
        room = (self.GRID_BOTTOM - self.GRID_Y - families * self.LABEL_H
                - (len(lines) - 1) * self.ROW_GAP)
        card_h = min(self.CARD_H, room // max(1, len(lines)))
        y = self.GRID_Y
        for n, (r, line) in enumerate(lines):
            if n == 0 or lines[n - 1][0] != r:          # the family's name above its first line
                y += self.LABEL_H
            for c, f in enumerate(line):
                x = self.GRID_X + c * (self.CARD_W + self.CARD_GAP)
                self.cards.append((f, pygame.Rect(x, y, self.CARD_W, card_h), r))
            y += card_h + self.ROW_GAP
        mode = session.mode
        self.seats = [1] if mode == VERSUS else [0] if mode == LAB else [0, 1]
        self.locked: dict[int, roster.Player] = {}
        self.cursor = {s: 0 for s in (0, 1)}
        if mode == VERSUS:
            self.locked[0] = roster.find(self.board, "you")
        previous = [p for p in session.picks]
        for seat in self.seats:                 # come back to the last picks
            start = previous[seat] if previous[seat] is not None and not previous[seat].human \
                else roster.default_ai(self.board)
            self.cursor[seat] = self.index_of(start.key)
        if mode == AI_VS_AI and previous[1] is None:
            self.cursor[1] = self.index_of(roster.default_ai(self.board, avoid="belief").key)
        self.flash: dict[int, float] = {}
        self.denied_at = -10.0
        self.denied_why = ""
        self.ready_at = None

    # --- helpers ----------------------------------------------------------------------

    def index_of(self, key: str) -> int:
        for i, (f, _r, _row) in enumerate(self.cards):
            if f.key == key:
                return i
        return 0

    @property
    def active(self) -> int | None:
        for seat in self.seats:
            if seat not in self.locked:
                return seat
        return None

    @property
    def ready(self) -> bool:
        return self.active is None

    def hovered(self, seat: int) -> roster.Player:
        return self.cards[self.cursor[seat]][0]

    def shown(self, seat: int) -> roster.Player | None:
        if seat in self.locked:
            return self.locked[seat]
        if seat in self.seats:
            return self.hovered(seat)
        return None

    # --- input --------------------------------------------------------------------------

    def handle(self, event) -> None:
        move = intent(event)
        seat = self.active
        if event.type == pygame.MOUSEMOTION and seat is not None:
            for i, (_f, rect, _r) in enumerate(self.cards):
                if rect.collidepoint(event.pos) and i != self.cursor[seat]:
                    self.cursor[seat] = i
                    self.app.sound.play("move", .45)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if seat is None:
                self.start()
                return
            for i, (_f, rect, _r) in enumerate(self.cards):
                if rect.collidepoint(event.pos):
                    self.cursor[seat] = i
                    self.lock(seat)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            self.unlock()
        elif move in ("left", "right", "up", "down") and seat is not None:
            self.move(seat, move)
        elif move == "ok":
            if seat is None:
                self.start()
            else:
                self.lock(seat)
        elif move == "back":
            self.unlock()

    def move(self, seat: int, move: str) -> None:
        i = self.cursor[seat]
        if move in ("left", "right"):               # reading order, on to the next line
            i = (i + (1 if move == "right" else -1)) % len(self.cards)
        else:                                       # the line above or below, same column
            rect = self.cards[i][1]
            col = (rect.x - self.GRID_X) // (self.CARD_W + self.CARD_GAP)
            lines = sorted({c[1].y for c in self.cards})
            k = (lines.index(rect.y) + (1 if move == "down" else -1)) % len(lines)
            other = [j for j, c in enumerate(self.cards) if c[1].y == lines[k]]
            i = other[min(col, len(other) - 1)]
        if i != self.cursor[seat]:
            self.cursor[seat] = i
            self.app.sound.play("move", .6)

    def lock(self, seat: int) -> None:
        f = self.hovered(seat)
        if not f.available:
            self.denied_at = self.t
            self.denied_why = f"{f.name} is locked: {f.lock.lower()}."
            self.app.sound.play("locked")
            return
        if seat == 1 and self.locked.get(0) is not None and self.locked[0].key == f.key:
            self.denied_at = self.t                    # two copies of one agent would share state
            self.denied_why = "Player 1 already has this AI. Pick another."
            self.app.sound.play("locked")
            return
        self.locked[seat] = f
        self.flash[seat] = self.t
        self.app.sound.play("stamp")
        if self.ready:
            self.ready_at = self.t
            self.app.sound.play("select", .8)

    def unlock(self) -> None:
        mine = [s for s in self.seats if s in self.locked]
        if mine:
            seat = mine[-1]
            del self.locked[seat]
            self.ready_at = None
            self.app.sound.play("back")
        else:
            self.app.sound.play("back")
            self.app.pop()

    def start(self) -> None:
        picks = [self.locked.get(0), self.locked.get(1)]
        self.session.picks = picks
        self.app.sound.play("select")
        mode = self.session.mode
        if mode == VERSUS:
            from .placement import PlacementScene
            self.app.push(PlacementScene(self.app, self.session))
        elif mode == AI_VS_AI:
            from .splash import VersusSplash
            self.app.push(VersusSplash(self.app, self.session))
        else:
            from .lab import LabScene
            self.app.push(LabScene(self.app, self.session))

    # --- drawing ----------------------------------------------------------------------

    def title(self) -> str:
        mode = self.session.mode
        if mode == LAB:
            return "Choose an AI to study"
        if mode == VERSUS:
            return "Choose your opponent"
        return "Choose player 2" if self.active == 1 else "Choose player 1" \
            if self.active == 0 else "Ready"

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=215)
        board = "4 × 4" if self.board == "mini" else "10 × 10"
        w.header(surf, self.title(), f"{MODE_NAMES[self.session.mode]}  ·  {board}",
                 self.app.now, fx.clamp(self.t / .35))
        self.draw_grid(surf)
        self.draw_panel(surf, 0, pygame.Rect(30, self.GRID_Y, self.PANEL_W, 450))
        if self.session.mode == LAB:
            self.draw_lab_panel(surf, pygame.Rect(w.W - 30 - self.PANEL_W, self.GRID_Y,
                                                  self.PANEL_W, 450))
        else:
            self.draw_panel(surf, 1, pygame.Rect(w.W - 30 - self.PANEL_W, self.GRID_Y,
                                                 self.PANEL_W, 450))
        self.draw_ready(surf)

    def draw_grid(self, surf) -> None:
        drawn_rows = set()
        for i, (f, rect, row) in enumerate(self.cards):
            k = fx.ease_out(fx.progress(self.t, .04 * row + .01 * (i % 5), .35))
            if k <= 0:
                continue
            if row not in drawn_rows:
                drawn_rows.add(row)
                fam, label = FAMILIES[row]
                color = family_color(fam)
                lbl = w.spaced(label, 11, color, spacing=.25)
                w.blit_at(surf, lbl, "bottomleft", (self.GRID_X, rect.y - 4), round(255 * k))
            r = rect.move(0, round((1 - k) * 18))
            self.draw_card(surf, f, r, i)
        for seat in (0, 1):
            if seat in self.seats and (seat == self.active or seat in self.locked):
                self.draw_cursor(surf, seat)

    def draw_card(self, surf, f, rect, i) -> None:
        hovered_by = [s for s in self.seats if self.cursor[s] == i and
                      (s == self.active or (s in self.locked and self.locked[s].key == f.key))]
        bg = t.SURFACE_HOVER if hovered_by else t.SURFACE
        card = gfx.Surface(rect.size, pygame.SRCALPHA)
        c = pygame.Color(bg)
        card.fill((c.r, c.g, c.b, 235))
        surf.blit(card, rect.topleft)
        gfx.draw.rect(surf, t.BORDER, rect, 1, border_radius=t.RADIUS_SM)
        size = 50
        badge = emblem(f.mark, f.family, size, f.letter, dim=not f.available)
        surf.blit(badge, badge.get_rect(midtop=(rect.centerx, rect.y + 8)))
        name = f.name if len(f.name) <= 9 else \
            f.name.replace("Q-TABLE ", "Q ").replace("OPPONENT-", "OPP. ")   # the panel has it in full
        color = t.TEXT if f.available else t.FAINT
        room = rect.w - 2
        if t.font(11, False).size(name)[0] > room:      # a wide pixel font: close up the space
            name = name.replace(" ", "")
        t.text(surf, name, (rect.centerx, rect.bottom - 12), color, 11, True, "center",
               width=room)
        if not f.available:
            w.lock_glyph(surf, (rect.right - 12, rect.y + 12), t.FAINT, 10)

    def draw_cursor(self, surf, seat: int) -> None:
        i = self.cursor[seat] if seat not in self.locked else self.index_of(self.locked[seat].key)
        rect = self.cards[i][1]
        color = seat_color(seat)
        locked = seat in self.locked
        shake = 0
        if seat == self.active and self.t - self.denied_at < .3:
            shake = round(math.sin((self.t - self.denied_at) * 60) * 4)
        both = (0 in self.seats or 0 in self.locked) and 1 in self.seats and \
            self.shown(0) is not None and self.shown(1) is not None and \
            self.shown(0).key == self.shown(1).key
        inset = 4 if (both and seat == 1) else 0
        frame = rect.inflate(6 - 2 * inset, 6 - 2 * inset).move(shake, 0)
        width = 3 if locked else 2
        if not locked:
            glow = 1 + .5 * math.sin(self.t * 8)
            width = 2 + round(glow)
        gfx.draw.rect(surf, color, frame, width, border_radius=t.RADIUS)
        tag = w.spaced(f"{seat + 1}P", 10, t.ON_ACCENT if seat == 0 else t.BG, spacing=.1)
        tr = tag.get_rect().inflate(8, 4)
        if seat == 0:
            tr.topleft = (frame.x, frame.y)
        else:
            tr.topright = (frame.right, frame.y)
        gfx.draw.rect(surf, color, tr, border_radius=3)
        surf.blit(tag, tag.get_rect(center=tr.center))
        if seat in self.flash:
            k = fx.progress(self.t, self.flash[seat], .35)
            if 0 < k < 1:
                layer = gfx.Surface(rect.size, pygame.SRCALPHA)
                cc = pygame.Color(color)
                layer.fill((cc.r, cc.g, cc.b, round(150 * (1 - k))))
                surf.blit(layer, rect.topleft)

    def draw_panel(self, surf, seat: int, rect) -> None:
        color = seat_color(seat)
        f = self.shown(seat)
        k = fx.ease_out(fx.progress(self.t, .1, .4))
        x_off = round((1 - k) * (-60 if seat == 0 else 60))
        rect = rect.move(x_off, 0)
        w.panel(surf, rect, 225)
        gfx.draw.line(surf, color, (rect.x, rect.y), (rect.right - 1, rect.y), 3)
        label = "PLAYER 1" if seat == 0 else "PLAYER 2"
        w.blit_at(surf, w.spaced(label, 12, color, spacing=.3), "topleft", (rect.x + 16, rect.y + 16))
        locked = seat in self.locked
        status = "LOCKED IN" if locked else ("CHOOSING" if seat == self.active else "WAITING")
        if f is not None and f.human:
            status = "YOU"
        words = w.spaced(status, 10, t.TEXT if locked else t.FAINT, spacing=.2)
        room = rect.w - 32 - w.spaced(label, 12, color, spacing=.3).get_width() - 10
        if words.get_width() > room:                         # wide letters: no tracking
            words = w.spaced(status, 10, t.TEXT if locked else t.FAINT, spacing=0)
        w.blit_at(surf, words, "topright", (rect.right - 16, rect.y + 18))
        cx = rect.centerx
        if f is None:
            gfx.draw.circle(surf, t.BORDER, (cx, rect.y + 120), 60, 2)
            t.text(surf, "?", (cx, rect.y + 120), t.FAINT, 48, True, "center")
            return
        bob = 0 if locked else round(math.sin(self.t * 2.2 + seat) * 3)
        size = 124
        pop = 1.0
        if seat in self.flash:
            kk = fx.progress(self.t, self.flash[seat], .3)
            if kk < 1:
                pop = 1 + .12 * math.sin(kk * math.pi)
        badge = emblem(f.mark, f.family, size, f.letter, dim=not f.available)
        if pop != 1.0:
            badge = gfx.transform.smoothscale(badge, (round(size * pop), round(size * pop)))
        surf.blit(badge, badge.get_rect(center=(cx, rect.y + 116 + bob)))
        y = rect.y + 190
        name = w.spaced(f.name, 24 if len(f.name) <= 9 else 20, t.TEXT, spacing=.08)
        w.blit_at(surf, name, "midtop", (cx, y))
        fam_color = family_color(f.family)
        w.chip(surf, (cx, y + 38), f.kind, fam_color, anchor="midtop")
        y += 76
        if not f.available:
            w.lock_glyph(surf, (cx, y + 8), t.WARN, 14)
            t.text(surf, f.lock, (cx, y + 26), t.WARN, 14, True, "midtop")
            y += 56
        elif f.human:
            return
        else:
            self.draw_stats(surf, f, rect, y)
            y += 92
        w.paragraph(surf, f.about, (rect.x + 16, y), rect.w - 32, t.MUTED, 13, 1.3, most=4)

    def draw_stats(self, surf, f, rect, y) -> None:
        x = rect.x + 16
        t.text(surf, "AVG SHOTS", (x, y), t.FAINT, 11, True)
        t.text(surf, "RANK", (rect.right - 16, y), t.FAINT, 11, True, "topright")
        shots = "—" if f.shots is None else (f"{f.shots:.1f}" if f.shots >= 20 else f"{f.shots:.2f}")
        t.text(surf, shots, (x, y + 17), t.TEXT, 28, True)
        rank = "—" if f.rank is None else f"{f.rank}"
        rr = t.text(surf, rank, (rect.right - 16 - 30, y + 17), t.TEXT, 28, True, "topright")
        t.text(surf, f"/{f.of}", (rr.right + 2, rr.bottom - 6), t.FAINT, 13, False, "bottomleft")
        # how close to the best on this board: fewest shots fills the bar
        pool = [g.shots for g in roster.players(self.board) if g.shots is not None and g.available]
        if f.shots is not None and pool:
            best, worst = min(pool), max(pool)
            frac = 1.0 if worst == best else .12 + .88 * (worst - f.shots) / (worst - best)
            w.bar(surf, pygame.Rect(x, y + 56, rect.w - 32, 6), frac, family_color(f.family))
            t.text(surf, "fewer shots is better", (x, y + 66), t.FAINT, 11)

    def draw_lab_panel(self, surf, rect) -> None:
        k = fx.ease_out(fx.progress(self.t, .1, .4))
        rect = rect.move(round((1 - k) * 60), 0)
        w.panel(surf, rect, 225)
        gfx.draw.line(surf, w.P2, (rect.x, rect.y), (rect.right - 1, rect.y), 3)
        w.blit_at(surf, w.spaced("LAB VIEWS", 12, w.P2, spacing=.3), "topleft",
                  (rect.x + 16, rect.y + 16))
        f = self.shown(0)
        able = f is not None and f.available
        mini = self.board == "mini"
        own = able and (f.family == "planner" or f.key in ("density", "q:belief"))
        learned = able and f.family in ("table", "network")
        rows = [("HEAT MAP", "Its own odds per square." if own or not mini
                 else "The exact odds per square.", able and (own or mini)),
                ("LEARNED", "What its training taught it: shots left per square.", learned),
                ("EXACT Q*", "The true shots left per square, and a verdict on each shot."
                 if mini else "Needs the 4 × 4 board.", able and mini),
                ("INFO GAIN", "Bits each shot would reveal." if mini
                 else "Needs the 4 × 4 board.", able and mini)]
        y = rect.y + 56
        for name, line, on in rows:
            color = t.TEXT if on else t.FAINT
            dot = (rect.x + 22, y + 8)
            if on:
                gfx.draw.circle(surf, w.P2, dot, 5)
            else:
                gfx.draw.circle(surf, t.BORDER, dot, 5, 1)
            w.blit_at(surf, w.spaced(name, 13, color, spacing=.12), "topleft", (rect.x + 36, y))
            y = w.paragraph(surf, line, (rect.x + 36, y + 22), rect.w - 52,
                            t.MUTED if on else t.FAINT, 13, 1.25) + 22

    def draw_ready(self, surf) -> None:
        y = 590
        if not self.ready:
            if self.t - self.denied_at < 1.6:
                a = round(255 * fx.clamp((1.6 - (self.t - self.denied_at)) / .3))
                img = t.font(15, True).render(self.denied_why, True, t.WARN)
                w.blit_at(surf, img, "center", (w.W // 2, 612), a)
            w.hints(surf, [("↑↓←→", "Move"), ("ENTER", "Lock in"), ("ESC", "Back")])
            return
        k = fx.ease_out(fx.progress(self.t, self.ready_at or 0, .35))
        band = pygame.Rect(0, y, w.W, 54)
        band.x = round((1 - k) * -w.W)
        gfx.draw.rect(surf, t.ACCENT, band)
        gfx.draw.line(surf, t.LIP, (band.x, band.bottom - 2), (band.right, band.bottom - 2), 2)
        on = fx.pulse(self.t, .9) > .2
        words = w.spaced("READY  ·  PRESS ENTER", 22, t.ON_ACCENT if on else t.ON_ACCENT_DIM, spacing=.3)
        w.blit_at(surf, words, "center", band.center)
        w.hints(surf, [("ENTER", "Start"), ("ESC", "Change pick")])
