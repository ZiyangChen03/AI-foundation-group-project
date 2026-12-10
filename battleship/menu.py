"""Start menu, in two screens like most games:

    title    the sea with ships under way; Play, Watch an agent, Versus, Quit, and
             the board size
    roster   every player in two columns, each with its average shots (lower is
             better); a panel describes the one you are on; Back and Watch (or
             Start match) at the bottom

    uv run battleship_4x4.py                    # opens the title screen
    uv run python -m battleship.ui --board classic

Watch: click a player to select it, click it again (or Enter, or Watch) to start.
Versus: click a player for Player 1, then one for Player 2, then Start match;
click a seat in the panel to change it. Learned agents load their saved model
when the game starts; nothing is retrained. A player that cannot play on this
board is listed faintly and the panel says why. In a game, M returns here.

Keys: arrows move, Enter picks, Esc goes back (quits on the title screen),
Backspace clears a versus seat, B board size, S agent pace.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pygame

from . import models
from . import theme as t
from .art import sea_band, sea_scene
from .config import CLASSIC, MINI, GameConfig

BOARDS = {"mini": MINI, "classic": CLASSIC}
BOARD_OPTIONS = [("mini", "4 × 4"), ("classic", "10 × 10")]
ITEMS = [("play", "Play", "You take the shots against a hidden fleet."),
         ("watch", "Watch an agent", "Pick an AI player and watch how it hunts."),
         ("versus", "Versus", "Two players race to sink each other's fleet."),
         ("quit", "Quit", "Close the game.")]


@dataclass
class Picked:
    mode: str                                  # "solo" or "versus"
    choices: list[models.Choice]
    agents: list[object | None]                # None where a person plays
    board: str
    step: bool
    names: list[str] = field(default_factory=list)

    @property
    def choice(self) -> models.Choice:
        return self.choices[0]

    @property
    def agent(self):
        return self.agents[0]

    @property
    def config(self) -> GameConfig:
        return BOARDS[self.board]

    @property
    def screen(self) -> str:
        """The menu screen to come back to after this game."""
        return "versus" if self.mode == "versus" else "title" if self.choice.human else "watch"


class Switch:
    """Options set in a row as plain words; the chosen one is underlined in brass."""

    def __init__(self, options, value, x, y):
        self.options, self.value = options, value
        self.parts = {}
        f = t.font(t.LABEL + 1, True)
        for key, words in options:
            w = f.size(words)[0] + 2 * t.S2
            self.parts[key] = pygame.Rect(x, y, w, 32)
            x += w
        self.right = x

    def click(self, pos) -> bool:
        for key, rect in self.parts.items():
            if rect.collidepoint(pos):
                self.value = key
                return True
        return False

    def cycle(self) -> None:
        keys = [k for k, _ in self.options]
        self.value = keys[(keys.index(self.value) + 1) % len(keys)]

    def draw(self, screen, mouse, dim=t.MUTED):
        for key, words in self.options:
            rect, on = self.parts[key], key == self.value
            color = t.TEXT if on or rect.collidepoint(mouse) else dim
            t.text(screen, words, (rect.centerx, rect.y + 6), color, t.LABEL + 1, on, "midtop")
            if on:
                pygame.draw.line(screen, t.ACCENT, (rect.x + t.S2, rect.bottom - 2),
                                 (rect.right - t.S2, rect.bottom - 2), 2)


class MenuApp:
    WIDTH, HEIGHT = 960, 720
    # title screen
    ITEM_X, ITEM_TOP, ITEM_PITCH = 64, 316, 60
    # roster screen: two columns of players, then the panel
    COLS = (40, 300)
    COL_W = 248
    ROSTER_TOP = 128
    ROW_H, HEAD_H = 36, 30
    PANEL = pygame.Rect(568, 128, 352, 464)
    BAR_Y = 616

    def __init__(self, board: str = "mini", step: bool = False, screen: str = "title"):
        pygame.display.init()
        pygame.font.init()
        t.reset()
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("Battleship")
        self.clock = pygame.time.Clock()
        self.view = "versus" if screen == "solo" else screen   # older callers passed a mode
        if self.view not in ("title", "watch", "versus"):
            self.view = "title"
        self.title_board = Switch(BOARD_OPTIONS, board, self.ITEM_X + 56, 632)
        self.roster_board = Switch(BOARD_OPTIONS, board, self.WIDTH - 40 - 170, 30)
        self.pace = Switch([("auto", "Agents play on"), ("step", "One shot at a time")],
                           "step" if step else "auto", 0, self.BAR_Y + 6)
        width = self.pace.right
        self.pace = Switch(self.pace.options, self.pace.value, (self.WIDTH - width) // 2,
                           self.BAR_Y + 6)
        self.back_button = pygame.Rect(40, self.BAR_Y, 120, 44)
        self.go_button = pygame.Rect(self.WIDTH - 40 - 176, self.BAR_Y, 176, 44)
        self.item = 0                              # focused title-screen item
        self.selected = 0                          # selected roster row (keyboard or click)
        self.hover: int | None = None              # roster row under the pointer
        self.slots: list[models.Choice | None] = [None, None]
        self.active_slot = 0
        self.seat_rects = [pygame.Rect(0, 0, 0, 0), pygame.Rect(0, 0, 0, 0)]
        self.status = ""
        self.running = False
        self.picked: Picked | None = None
        self.load_choices()

    # --- state -------------------------------------------------------------------

    @property
    def board(self) -> str:
        return self.title_board.value

    def set_board(self, board: str) -> None:
        if board != self.board:
            self.title_board.value = self.roster_board.value = board
            self.status = ""
            self.load_choices()

    @property
    def versus(self) -> bool:
        return self.view == "versus"

    def load_choices(self) -> None:
        """Lay out the roster for this board and screen (You plays only in versus)."""
        self.choices = [c for c in models.choices(BOARDS[self.board])
                        if self.versus or not c.human]
        left = (models.PLAY, models.HEURISTICS, models.PLANNERS)
        self.rows: list[tuple[pygame.Rect, models.Choice]] = []
        self.heads: list[tuple[str, tuple[int, int]]] = []
        for column, x in enumerate(self.COLS):
            y = self.ROSTER_TOP
            for group in models.GROUPS:
                if (group in left) != (column == 0):
                    continue
                items = [c for c in self.choices if c.group == group]
                if not items:
                    continue
                self.heads.append((group, (x, y)))
                y += self.HEAD_H
                for choice in items:
                    self.rows.append((pygame.Rect(x, y, self.COL_W, self.ROW_H - 4), choice))
                    y += self.ROW_H
                y += 6
        keys = {c.key: c for c in self.choices}       # a board change can drop a seated player
        self.slots = [keys.get(s.key) if s else None for s in self.slots]
        self.slots = [s if s and s.available else None for s in self.slots]
        if not 0 <= self.selected < len(self.rows) or not self.rows[self.selected][1].available:
            self.selected = next((i for i, (_, c) in enumerate(self.rows) if c.available), 0)
        self.hover = None

    def open(self, view: str) -> None:
        self.view, self.status, self.hover = view, "", None
        self.load_choices()

    @property
    def shown(self) -> models.Choice:
        """The player the panel describes: under the pointer, else the selected one."""
        return self.rows[self.hover if self.hover is not None else self.selected][1]

    # --- events --------------------------------------------------------------------

    def handle_event(self, event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            self.key(event.key)
        elif event.type == pygame.MOUSEMOTION:
            if self.view == "title":
                for i in range(len(ITEMS)):
                    if self.item_rect(i).collidepoint(event.pos):
                        self.item = i
            else:
                self.hover = next((i for i, (r, _) in enumerate(self.rows)
                                   if r.collidepoint(event.pos)), None)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            (self.click_title if self.view == "title" else self.click_roster)(event.pos)

    def key(self, key) -> None:
        if key == pygame.K_b:
            self.set_board("classic" if self.board == "mini" else "mini")
            return
        if self.view == "title":
            if key == pygame.K_ESCAPE:
                self.running = False
            elif key in (pygame.K_UP, pygame.K_DOWN):
                self.item = (self.item + (1 if key == pygame.K_DOWN else -1)) % len(ITEMS)
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.choose(ITEMS[self.item][0])
            return
        if key == pygame.K_ESCAPE:
            self.open("title")
        elif key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
            self.move(key)
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if self.versus and all(self.slots):
                self.start()
            else:
                self.pick(self.selected)
        elif key == pygame.K_BACKSPACE and self.versus:
            self.slots[self.active_slot] = None
        elif key == pygame.K_s:
            self.pace.cycle()

    def move(self, key) -> None:
        rect = self.rows[self.selected][0]
        column = [i for i, (r, _) in enumerate(self.rows) if r.x == rect.x]
        if key in (pygame.K_UP, pygame.K_DOWN):
            j = column.index(self.selected) + (1 if key == pygame.K_DOWN else -1)
            self.selected = column[max(0, min(len(column) - 1, j))]
        else:
            other = [i for i, (r, _) in enumerate(self.rows)
                     if (r.x > rect.x if key == pygame.K_RIGHT else r.x < rect.x)]
            if other:
                self.selected = min(other, key=lambda i: abs(self.rows[i][0].y - rect.y))
        self.hover = None

    def item_rect(self, i: int) -> pygame.Rect:
        return pygame.Rect(self.ITEM_X - 8, self.ITEM_TOP + i * self.ITEM_PITCH - 6, 340, 48)

    def click_title(self, pos) -> None:
        before = self.board
        if self.title_board.click(pos):
            board = self.title_board.value
            self.title_board.value = before
            self.set_board(board)
            return
        for i, (key, _, _) in enumerate(ITEMS):
            if self.item_rect(i).collidepoint(pos):
                self.item = i
                self.choose(key)
                return

    def choose(self, key: str) -> None:
        if key == "quit":
            self.running = False
        elif key == "play":
            you = models.find(BOARDS[self.board], "you")
            self.launch([you], "solo")
        else:
            self.open(key)

    def click_roster(self, pos) -> None:
        before = self.board
        if self.roster_board.click(pos):
            board = self.roster_board.value
            self.roster_board.value = before
            self.set_board(board)
            return
        if self.pace.click(pos):
            return
        if self.back_button.collidepoint(pos):
            self.open("title")
            return
        if self.versus:
            for i, rect in enumerate(self.seat_rects):
                if rect.collidepoint(pos):
                    self.active_slot = i
                    return
            if all(self.slots) and self.go_button.collidepoint(pos):
                self.start()
                return
        elif self.go_button.collidepoint(pos):
            self.pick(self.selected)
            return
        for i, (rect, _) in enumerate(self.rows):
            if rect.collidepoint(pos):
                again = i == self.selected
                self.selected = i
                if self.versus or again:               # watch: a second click starts
                    self.pick(i)
                return

    def pick(self, i: int) -> None:
        choice = self.rows[i][1]
        if not choice.available:
            self.status = f"{choice.name} can't play here: {choice.problem}."
            return
        self.status = ""
        if self.versus:
            self.slots[self.active_slot] = choice
            empty = [k for k, s in enumerate(self.slots) if s is None]
            self.active_slot = empty[0] if empty else 1 - self.active_slot
            return
        self.launch([choice], "solo")

    def start(self) -> None:
        if not all(self.slots):
            self.status = "Pick a player for both seats first."
            return
        self.launch(list(self.slots), "versus")

    def launch(self, chosen: list[models.Choice], mode: str) -> None:
        agents = []
        for choice in chosen:
            if choice.human:
                agents.append(None)
                continue
            learned = choice.group in (models.Q_LEARNING, models.DQN)
            self.notice(f"Loading {choice.name}…",
                        ("Reading the saved model" + (". It is a large file, so this takes a "
                                                      "few seconds." if choice.slow else "."))
                        if learned else "")
            try:
                agents.append(choice.make())         # a fresh agent per seat, even if both match
            except Exception as error:               # a broken or mismatched file: say so, stay
                self.status = f"Couldn't load {choice.name}: {error}"
                return
        names = [c.name for c in chosen]
        if len(names) == 2 and names[0] == names[1]:
            names = [f"{names[0]} (1)", f"{names[1]} (2)"]
        self.picked = Picked(mode, chosen, agents, self.board, self.pace.value == "step", names)
        self.running = False

    # --- drawing: title screen -------------------------------------------------------

    def render_title(self, s, mouse) -> None:
        now = pygame.time.get_ticks()
        sea_scene(s, s.get_rect(), now)
        shade = pygame.Surface((440, self.HEIGHT), pygame.SRCALPHA)
        shade.fill((15, 26, 34, 225))                   # steel over the sea, behind the menu
        s.blit(shade, (0, 0))
        t.text(s, "Battleship", (self.ITEM_X, 168), t.TEXT, t.HERO, True)
        t.text(s, "Hunt a hidden fleet, or watch an AI do it.", (self.ITEM_X, 240), t.MUTED,
               t.BODY)
        for i, (_, words, _) in enumerate(ITEMS):
            on = i == self.item
            x = self.ITEM_X + (12 if on else 0)
            y = self.ITEM_TOP + i * self.ITEM_PITCH
            t.text(s, words, (x, y), t.ACCENT if on else t.TEXT, t.TITLE + 7, True)
        hint = ITEMS[self.item][2]
        t.text(s, hint, (self.ITEM_X, self.ITEM_TOP + len(ITEMS) * self.ITEM_PITCH + 8),
               t.MUTED, t.LABEL)
        t.text(s, "Board", (self.ITEM_X, 638), t.MUTED, t.LABEL + 1)
        self.title_board.draw(s, mouse)
        if self.status:
            t.text(s, self.status, (self.ITEM_X, 684), t.WARN, t.LABEL, width=360)
        else:
            t.text(s, "Arrows choose · Enter selects · B board · Esc quits", (self.ITEM_X, 684),
                   t.FAINT, t.CAPTION)

    # --- drawing: roster screen -------------------------------------------------------

    def draw_row(self, s, i, rect, choice) -> None:
        selected = i == self.selected
        if selected or i == self.hover:
            pygame.draw.rect(s, t.SURFACE_HOVER if selected else t.SURFACE, rect,
                             border_radius=t.RADIUS_SM)
        seats = [n + 1 for n, c in enumerate(self.slots)
                 if self.versus and c is not None and c.key == choice.key]
        color = (t.ACCENT if seats else t.TEXT) if choice.available else t.FAINT
        t.text(s, choice.name, (rect.x + t.S3, rect.centery), color, t.BODY, bool(seats),
               "midleft", width=rect.w - 64)
        right = " & ".join(f"P{n}" for n in seats) if seats else (
            f"{choice.shots:.2f}" if choice.shots is not None else "")
        if right:
            t.text(s, right, (rect.right - t.S3, rect.centery), t.ACCENT if seats else t.MUTED,
                   t.LABEL + 1, bool(seats), "midright")

    def draw_panel(self, s, mouse) -> None:
        p = self.PANEL
        pygame.draw.rect(s, t.SURFACE, p, border_radius=t.RADIUS)
        x, y, w = p.x + t.S5, p.y + t.S5, p.w - 2 * t.S5
        if self.versus:
            for i in (0, 1):
                active = i == self.active_slot
                t.text(s, f"Player {i + 1}", (x, y), t.ACCENT if active else t.MUTED, t.LABEL,
                       active)
                seat = self.slots[i]
                name = t.text(s, seat.name if seat else "click a player", (x, y + 20),
                              t.TEXT if seat else t.FAINT, t.BODY, bool(seat), width=w)
                self.seat_rects[i] = pygame.Rect(x - 8, y - 6, w + 16, name.bottom - y + 12)
                y += 56
            pygame.draw.line(s, t.BORDER, (x, y), (x + w, y))
            y += t.S4
        choice = self.shown
        t.text(s, choice.group, (x, y), t.MUTED, t.LABEL)
        y += 22
        for line in wrap(choice.name, t.font(t.TITLE + 5, True), w)[:2]:
            t.text(s, line, (x, y), t.TEXT, t.TITLE + 5, True)
            y += 30
        y += t.S1
        for line in wrap(choice.about, t.font(t.BODY), w)[:4]:
            t.text(s, line, (x, y), t.TEXT, t.BODY)
            y += 23
        y += t.S4
        if choice.problem:
            for line in wrap(f"Can't play on this board: {choice.problem}.", t.font(t.LABEL), w)[:3]:
                t.text(s, line, (x, y), t.WARN, t.LABEL)
                y += 20
            return
        if choice.shots is not None:
            number = t.text(s, f"{choice.shots:.2f}", (x, y), t.TEXT, t.DISPLAY + 6, True)
            t.text(s, "average shots", (number.right + t.S2, number.y + 6), t.MUTED, t.LABEL)
            t.text(s, choice.shots_note, (number.right + t.S2, number.y + 24), t.FAINT, t.CAPTION)
            y = number.bottom + t.S2
        if choice.detail:
            t.text(s, choice.detail, (x, y), t.MUTED, t.LABEL, width=w)
        if choice.shots is not None:
            self.draw_rating(s, choice, x, p.bottom - t.S5 - 56, w)

    def draw_rating(self, s, choice, x, y, w) -> None:
        """Rank among the players on this board, and a bar from the worst to the best."""
        scores = sorted({c.shots for c in self.choices if c.shots is not None})
        if len(scores) < 2:
            return
        rank = 1 + sum(v < choice.shots for v in scores)
        t.text(s, f"Rank {rank} of {len(scores)} on this board", (x, y), t.TEXT, t.LABEL, True)
        best, worst = scores[0], scores[-1]
        bar = pygame.Rect(x, y + 28, w, 6)
        pygame.draw.rect(s, t.SURFACE_HOVER, bar, border_radius=3)
        f = (worst - choice.shots) / (worst - best)            # 1 = the best on this board
        filled = bar.copy()
        filled.w = max(6, round(bar.w * f))
        pygame.draw.rect(s, t.ACCENT, filled, border_radius=3)
        t.text(s, f"worst {worst:.2f}", (bar.x, bar.bottom + 6), t.FAINT, t.CAPTION)
        t.text(s, f"best {best:.2f}", (bar.right, bar.bottom + 6), t.FAINT, t.CAPTION,
               anchor="topright")

    def render_roster(self, s, mouse) -> None:
        sea_band(s, pygame.Rect(0, 0, self.WIDTH, 96), pygame.time.get_ticks())
        title = "Versus" if self.versus else "Watch an agent"
        t.text(s, title, (40, 20), t.TEXT, t.DISPLAY, True)
        t.text(s, "The number is the average shots to sink the fleet. Lower is better.",
               (40, 60), t.TEXT, t.LABEL)
        self.roster_board.draw(s, mouse, dim=t.TEXT)
        for words, position in self.heads:
            t.text(s, words, (position[0] + t.S3, position[1] + 6), t.MUTED, t.LABEL, True)
        for i, (rect, choice) in enumerate(self.rows):
            self.draw_row(s, i, rect, choice)
        self.draw_panel(s, mouse)
        pygame.draw.line(s, t.BORDER, (40, self.BAR_Y - t.S4), (self.WIDTH - 40, self.BAR_Y - t.S4))
        t.button(s, self.back_button, "Back", mouse, secondary=True)
        self.pace.draw(s, mouse)
        if self.versus:
            if all(self.slots):
                t.button(s, self.go_button, "Start match", mouse)
            else:
                seat = self.slots.index(None) + 1
                t.text(s, f"Pick Player {seat}", self.go_button.center, t.MUTED, t.BODY,
                       anchor="center")
        else:
            t.button(s, self.go_button, "Watch", mouse)
        keys = ("Arrows move · Enter picks · Backspace clears a seat · B board · S pace · Esc back"
                if self.versus else
                "Arrows move · Enter or a second click starts · B board · S pace · Esc back")
        t.text(s, self.status or keys, (40, 684), t.WARN if self.status else t.FAINT,
               t.LABEL if self.status else t.CAPTION, width=self.WIDTH - 80)

    def notice(self, title: str, line: str = "") -> None:
        self.render(flip=False)
        shade = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
        shade.fill((15, 26, 34, 230))
        self.screen.blit(shade, (0, 0))
        t.text(self.screen, title, (self.WIDTH // 2, 320), t.TEXT, t.TITLE + 4, True, "center")
        if line:
            t.text(self.screen, line, (self.WIDTH // 2, 356), t.MUTED, t.LABEL, anchor="center")
        pygame.display.flip()
        pygame.event.pump()

    def render(self, flip: bool = True) -> None:
        s, mouse = self.screen, pygame.mouse.get_pos()
        s.fill(t.BG)
        (self.render_title if self.view == "title" else self.render_roster)(s, mouse)
        if flip:
            pygame.display.flip()

    def run(self) -> Picked | None:
        self.running = True
        while self.running:
            for event in pygame.event.get():
                self.handle_event(event)
            if self.running:
                self.render()
                self.clock.tick(60)
        return self.picked


def wrap(words: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in words.split():
        trial = f"{line} {word}".strip()
        if font.size(trial)[0] <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])
