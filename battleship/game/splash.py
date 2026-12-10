"""The VS screen before a match. The players' AIs load while it plays."""

from __future__ import annotations

import math

import pygame

from .. import planning
from .. import theme as t
from ..agents.belief import _exact_is_practical
from ..env import BattleshipEnv
from . import fx, roster
from . import widgets as w
from .app import Loader, Scene
from .emblems import FAMILY_COLORS, emblem
from .session import intent

LEFT_TINT, RIGHT_TINT = (58, 42, 16), (16, 48, 60)
SOLVERS = ("optimal", "rollout")


def build_agents(board: str, picks) -> list:
    """Make each seat's agent (None for a person). On 4 x 4 the planners that
    need the solved belief MDP get it here: from .cache/planner/ if an earlier
    launch saved it, or solved now (about 10 s, once) and saved."""
    config = roster.board_config(board)
    agents = [None if f is None or f.human else f.make() for f in picks]
    if any(f is not None and f.key in SOLVERS for f in picks) and _exact_is_practical(config):
        if not planning.solved_size(config) and not planning.load_solved(config):
            import random
            for f, agent in zip(picks, agents):
                if f is not None and f.key in SOLVERS:
                    env = BattleshipEnv(config)
                    agent.new_game(config, random.Random(0))
                    agent.select_shot(env.reset(seed=0))     # the first decision solves it
                    break
            try:
                planning.save_solved(config)
            except OSError:
                pass
    return agents


class VersusSplash(Scene):
    music = "battle"
    MIN_TIME = 2.7

    def __init__(self, app, session):
        super().__init__(app)
        self.session = session
        self.picks = list(session.picks)
        self.first = session.series.played % 2
        self.loader = Loader(lambda: build_agents(session.board, self.picks))
        self.stamped = False
        self.particles = fx.Particles(9)
        self.leaving = False

    def handle(self, event) -> None:
        move = intent(event)
        if move == "back":
            self.app.sound.play("back")
            self.app.pop()
        elif (move == "ok" or (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1)) \
                and self.t > .9:
            self.go()

    def go(self) -> None:
        if self.leaving or not self.loader.done or self.loader.error is not None:
            return
        self.leaving = True
        self.app.sound.play("go", .8)
        from .battle import BattleScene
        self.app.replace(BattleScene(self.app, self.session, self.loader.result, self.first))

    def update(self, dt: float) -> None:
        self.particles.update(dt)
        if not self.stamped and self.t >= .8:
            self.stamped = True
            self.app.shake.kick(12)
            self.app.sound.play("stamp")
            self.app.sound.play("boom", .5)
            for _ in range(2):
                self.particles.burst((w.W // 2, 300), t.ACCENT, 26, (120, 420), (.3, .8), (2, 4),
                                     gravity=200)
        if self.t >= self.MIN_TIME:
            self.go()

    def draw(self, surf) -> None:
        surf.fill("#081118")
        k = fx.ease_out(fx.progress(self.t, 0, .4))
        self.draw_halves(surf, k)
        self.draw_streaks(surf)
        for seat in (0, 1):
            self.draw_side(surf, seat)
        self.draw_vs(surf)
        self.particles.draw(surf)
        self.draw_footer(surf)

    def draw_halves(self, surf, k) -> None:
        slant = 90
        mid = w.W // 2
        shift = round((1 - k) * (mid + slant))
        left = [(-shift, 0), (mid + slant - shift, 0), (mid - slant - shift, w.H), (-shift, w.H)]
        right = [(mid + slant + shift, 0), (w.W + shift, 0), (w.W + shift, w.H),
                 (mid - slant + shift, w.H)]
        pygame.draw.polygon(surf, LEFT_TINT, left)
        pygame.draw.polygon(surf, RIGHT_TINT, right)
        if k >= 1:
            pygame.draw.line(surf, t.ACCENT, (mid + slant, 0), (mid - slant, w.H), 3)

    def draw_streaks(self, surf) -> None:
        layer = pygame.Surface((w.W, w.H), pygame.SRCALPHA)
        for i in range(18):
            seed = (i * 7919) % 97 / 97
            y = 40 + (i * 37) % (w.H - 80)
            speed = 900 + seed * 700
            length = 80 + seed * 160
            x = (self.t * speed + seed * 2000) % (w.W + length * 2) - length
            side = -1 if i % 2 else 1
            if side < 0:
                x = w.W - x
            color = (227, 163, 59, 40) if side > 0 else (124, 196, 216, 40)
            pygame.draw.line(layer, color, (x, y), (x - side * length, y), 2)
        surf.blit(layer, (0, 0))

    def draw_side(self, surf, seat) -> None:
        f = self.picks[seat]
        start = .15 + seat * .08
        k = fx.progress(self.t, start, .55)
        if k <= 0:
            return
        e = fx.ease_out_back(k, 1.3)
        cx_final = 230 if seat == 0 else w.W - 230
        cx = round(fx.lerp(-200 if seat == 0 else w.W + 200, cx_final, e))
        color = t.ACCENT if seat == 0 else w.P2
        label = "PLAYER 1" if seat == 0 else "PLAYER 2"
        w.blit_at(surf, w.spaced(label, 14, color, spacing=.4), "center", (cx, 132))
        bob = round(math.sin(self.t * 2 + seat * 2) * 4) if k >= 1 else 0
        badge = emblem(f.mark, f.family, 220, f.letter)
        surf.blit(badge, badge.get_rect(center=(cx, 290 + bob)))
        name = w.spaced(f.name, 46 if len(f.name) <= 8 else 36, t.TEXT, spacing=.08)
        shadow = w.spaced(f.name, 46 if len(f.name) <= 8 else 36, "#05090c", spacing=.08)
        w.blit_at(surf, shadow, "midtop", (cx + 3, 433))
        w.blit_at(surf, name, "midtop", (cx, 430))
        w.chip(surf, (cx, 494), f.kind, FAMILY_COLORS[f.family], anchor="midtop")
        if f.shots is not None:
            shots = f"{f.shots:.1f}" if f.shots >= 20 else f"{f.shots:.2f}"
            t.text(surf, f"AVG {shots} SHOTS  ·  RANK {f.rank}/{f.of}", (cx, 536), t.MUTED, 13,
                   True, "midtop")
        elif f.human:
            t.text(surf, "YOUR FLEET IS SET", (cx, 536), t.MUTED, 13, True, "midtop")

    def draw_vs(self, surf) -> None:
        k = fx.progress(self.t, .8, .2)
        if k <= 0:
            return
        scale = fx.lerp(3.2, 1.0, fx.ease_out(k))
        alpha = round(255 * fx.clamp(k * 2))
        word = w.spaced("VS", 96, t.ACCENT, spacing=.02)
        dark = w.spaced("VS", 96, "#1a1206", spacing=.02)
        size = (round(word.get_width() * scale), round(word.get_height() * scale))
        for image, off in ((dark, 5), (word, 0)):
            img = pygame.transform.smoothscale(image, size)
            img.set_alpha(alpha)
            surf.blit(img, img.get_rect(center=(w.W // 2 + off, 300 + off)))

    def draw_footer(self, surf) -> None:
        k = fx.progress(self.t, 1.2, .4)
        if k <= 0:
            return
        board = "HARBOR  ·  4 × 4" if self.session.board == "mini" else "OPEN SEA  ·  10 × 10"
        first = self.picks[self.first]
        who = "YOU FIRE FIRST" if first.human else f"{first.name} FIRES FIRST"
        played = self.session.series.played
        match = f"MATCH {played + 1}"
        line = w.spaced(f"{match}   ·   {board}   ·   {who}", 14, t.TEXT, spacing=.22)
        w.blit_at(surf, line, "center", (w.W // 2, 620), round(255 * k))
        if self.loader.error is not None:
            t.text(surf, f"Could not load a player: {self.loader.error}", (w.W // 2, 660), t.WARN,
                   14, True, "center", width=w.W - 80)
            t.text(surf, "Esc to go back", (w.W // 2, 684), t.MUTED, 13, False, "center")
        elif self.t > self.MIN_TIME - .2 and not self.loader.done:
            dots = "." * (1 + int(self.t * 3) % 3)
            t.text(surf, f"PREPARING THE AI{dots}", (w.W // 2, 666), t.MUTED, 13, True, "center")
