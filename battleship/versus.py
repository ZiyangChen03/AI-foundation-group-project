"""Versus: two players race, each firing at the other's hidden fleet.

Shots alternate; the first to sink the whole fleet wins. The first player
alternates from match to match (as in the round-robin tournament, see
``battleship/tournament.py``), and the window keeps a running score. Each player
may be an agent or a person: on a person's turn, click a square on that
player's board.

Board i shows player i's shots at the other player's fleet. Keys: Space or
Right = next shot (in one-shot mode), A = auto / pause, H = show or hide the
fleets, N = next match, M = start menu, Esc = quit.
"""

from __future__ import annotations

import random

import pygame

from . import theme as t
from .art import BoardArt
from .config import GameConfig, label
from .env import BattleshipEnv, Result
from .runner import GameRecord

class VersusApp:
    WIDTH, HEIGHT = 960, 720
    GRID, GRID_TOP = 352, 210
    LEFTS = (72, 536)

    def __init__(self, config: GameConfig, names, agents, seed: int = 0,
                 step_mode: bool = False, delay_ms: int = 450):
        """``agents[i]`` plays seat i; None means a person clicks."""
        if len(agents) != 2 or (agents[0] is not None and agents[0] is agents[1]):
            raise ValueError("a match needs two separate players")
        pygame.display.init()
        pygame.font.init()
        t.reset()
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption(f"Battleship - {names[0]} vs {names[1]}")
        self.clock = pygame.time.Clock()
        self.config, self.names, self.agents = config, list(names), list(agents)
        self.seed, self.step_mode, self.delay_ms = seed, step_mode, delay_ms
        self.auto = not step_mode
        self.show_ships = False
        self.wins = [0, 0]
        self.match = 0
        self.arts = [BoardArt(config, left, self.GRID_TOP, self.GRID) for left in self.LEFTS]
        self.cells = [art.cells for art in self.arts]
        self.next_button = pygame.Rect(72, 640, 250, 48)
        self.menu_button = pygame.Rect(334, 640, 140, 48)
        self.go_menu = False
        self.running = False
        self.next_auto = 0
        self.new_match()

    # --- game flow ---------------------------------------------------------------

    @property
    def humans(self) -> list[bool]:
        return [a is None for a in self.agents]

    def new_match(self) -> None:
        rng = random.Random(f"versus:{self.seed}:{self.match}")
        self.first = self.match % 2                      # alternate who opens
        self.turn = self.first
        self.envs = [BattleshipEnv(self.config) for _ in range(2)]
        self.obs = [env.reset(seed=rng.getrandbits(64)) for env in self.envs]
        for agent in self.agents:
            if agent is not None:
                agent.new_game(self.config, random.Random(rng.getrandbits(64)))
        self.last = [None, None]
        self.fresh = [None, None]                      # (cell, time, hit) per board
        self.winner = None
        self.message = f"{self.names[self.first]} fires first."
        self.next_auto = pygame.time.get_ticks() + self.delay_ms

    def next_match(self) -> None:
        self.match += 1
        self.new_match()

    @property
    def done(self) -> bool:
        return self.winner is not None

    def step(self) -> None:
        """One agent shot (a person's turn waits for a click)."""
        if self.done or self.humans[self.turn]:
            return
        i = self.turn
        self.fire(i, self.agents[i].select_shot(self.obs[i]))

    def fire(self, i: int, cell: int) -> None:
        if self.done or i != self.turn or cell not in self.envs[i].legal_actions():
            return
        before = self.obs[i]
        result = self.envs[i].step(cell)
        if self.agents[i] is not None:
            self.agents[i].observe(before, cell, result)
        self.obs[i] = result.observation
        self.last[i] = cell
        shot = result.shot
        self.fresh[i] = (cell, pygame.time.get_ticks(), shot.result is not Result.MISS)
        words = {Result.MISS: "miss", Result.HIT: "hit",
                 Result.SUNK: f"sinks a {shot.sunk_length}-ship"}[shot.result]
        self.message = f"{self.names[i]}: {label(cell, self.config)} {words}"
        if result.done:
            self.winner = i
            self.wins[i] += 1
            self.message = (f"{self.names[i]} wins in {self.obs[i].num_shots} shots. "
                            f"Press N for the next match.")
            for agent, env, obs in zip(self.agents, self.envs, self.obs):
                if agent is not None:                      # unfinished games end here too
                    agent.end_game(GameRecord(self.config, env._layout, obs.history, ()))
        else:
            self.turn = 1 - i
        self.next_auto = pygame.time.get_ticks() + self.delay_ms

    # --- events -------------------------------------------------------------------

    def back_to_menu(self) -> None:
        self.go_menu, self.running = True, False

    def handle_event(self, event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_m:
                self.back_to_menu()
            elif event.key in (pygame.K_SPACE, pygame.K_RIGHT):
                self.step()
            elif event.key == pygame.K_a:
                self.auto = not self.auto
            elif event.key == pygame.K_h:
                self.show_ships = not self.show_ships
            elif event.key in (pygame.K_n, pygame.K_r):
                self.next_match()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.menu_button.collidepoint(event.pos):
                self.back_to_menu()
            elif self.next_button.collidepoint(event.pos):
                self.next_match()
            elif self.humans[self.turn]:
                for cell, rect in enumerate(self.cells[self.turn]):
                    if rect.collidepoint(event.pos):
                        self.fire(self.turn, cell)
                        break

    # --- drawing ---------------------------------------------------------------------

    def draw_board(self, i: int, mouse) -> None:
        s, obs = self.screen, self.obs[i]
        left = self.LEFTS[i]
        active = not self.done and self.turn == i
        # header: name, turn, stats
        t.text(s, self.names[i], (left, 120), t.ACCENT if active or self.winner == i else t.TEXT,
               t.TITLE, True, width=self.GRID - 90)
        tag = ("wins" if self.winner == i else "your turn" if active and self.humans[i]
               else "to fire" if active else "")
        if tag:
            t.text(s, tag, (left + self.GRID, 124), t.ACCENT, t.LABEL, True, "topright")
        ships = len(obs.remaining_ship_lengths)
        t.text(s, f"Shot {obs.num_shots}  ·  {ships} of {len(self.config.fleet)} enemy ships afloat",
               (left, 150), t.MUTED, t.LABEL)
        hover = self.arts[i].cell_at(mouse) if active and self.humans[i] else None
        if hover is not None and obs.board[hover].value != "?":
            hover = None
        fresh = None
        if self.fresh[i] is not None:
            cell, fired, hit = self.fresh[i]
            fresh = (cell, pygame.time.get_ticks() - fired, hit)
        self.arts[i].draw(s, obs.board, self.envs[i]._layout, pygame.time.get_ticks(),
                          show_ships=self.show_ships, hover=hover, fresh=fresh,
                          frame=t.ACCENT if active else None, last=self.last[i])

    def render(self) -> None:
        s, mouse = self.screen, pygame.mouse.get_pos()
        s.fill(t.BG)
        t.text(s, "Versus", (72, 26), t.TEXT, t.DISPLAY, True)
        board = f"{self.config.size} × {self.config.size}"
        t.text(s, f"{board}  ·  match {self.match + 1}  ·  {self.names[self.first]} fired first",
               (72, 66), t.MUTED, t.LABEL)
        score = f"Score {self.wins[0]} – {self.wins[1]}"
        t.text(s, score, (self.WIDTH - 72, 30), t.TEXT, t.TITLE, True, "topright")
        for i in (0, 1):
            self.draw_board(i, mouse)
        t.text(s, self.message, (self.WIDTH // 2, 598), t.ACCENT if self.done else t.TEXT, t.BODY,
               anchor="center", width=self.WIDTH - 144)
        t.button(s, self.next_button, "Next match  (N)", mouse)
        t.button(s, self.menu_button, "Menu  (M)", mouse)
        pace = "auto" if self.auto else "paused"
        keys = [f"Space  next shot     A  auto / pause ({pace})",
                f"H  fleets ({'shown' if self.show_ships else 'hidden'})     Esc  quit"]
        if any(self.humans):
            keys[0] = "Your turn: click a square on your board"
        for n, words in enumerate(keys):
            t.text(s, words, (500, 644 + 22 * n), t.FAINT, t.LABEL)
        pygame.display.flip()

    def run(self) -> bool:
        """Play until the window closes (returns False) or M is pressed (True)."""
        self.running = True
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                now = pygame.time.get_ticks()
                agent_turn = not self.done and not self.humans[self.turn]
                # Agents answer a person by themselves; between agents, A / Space pace it.
                if agent_turn and (self.auto or any(self.humans)) and now >= self.next_auto:
                    self.step()
                if self.running:
                    self.render()
                    self.clock.tick(60)
        finally:
            if not self.go_menu:
                pygame.quit()
        return self.go_menu
