"""Inside the network: every layer of a DQN on the position the AI Lab is showing.

Opened with S from the AI Lab when the AI is a DQN. Each tile is one feature map
on the board, brighter = larger; hover or click a tile for its numbers. The
drawing is ``battleship/dqn/netview.py``; this screen only hosts it. Space and N
still play the lab's game, and the layers follow every shot.
"""

from __future__ import annotations

import pygame

from .. import theme as t
from . import fx
from . import widgets as w
from .app import Scene


class NetworkScene(Scene):
    MODE, LABEL = "ANALYSIS", "AI LAB  //  INSIDE THE NETWORK"

    def __init__(self, app, lab):
        super().__init__(app)
        self.lab = lab
        self.view = None
        self.shown = None             # the observation the view was traced from
        self.pick: tuple[int, int] | None = None
        self.hover: tuple[int, int] | None = None
        self.refresh()

    def refresh(self) -> None:
        """Trace the network again whenever the lab's position has changed."""
        study = self.lab.study
        if study is None or study.observation is self.shown:
            return
        from ..dqn.netview import NetworkView, trace
        self.shown = study.observation
        self.view = NetworkView(trace(study.agent.model, study.observation), study.config,
                                pygame.Rect(40, 0, w.W - 80, 0), study.target)

    def update(self, dt: float) -> None:
        self.lab.t += dt              # the lab keeps playing underneath
        self.lab.update(dt)
        self.refresh()

    def handle(self, event) -> None:
        if event.type == pygame.MOUSEMOTION and self.view is not None:
            self.hover = self.view.at(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.view is not None:
            self.pick = self.view.at(event.pos) or self.pick       # picks a map; never fires
        elif event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_ESCAPE, pygame.K_s):
                self.app.sound.play("back")
                self.app.pop()
            elif event.key in (pygame.K_SPACE, pygame.K_RIGHT, pygame.K_RETURN):
                self.lab.step()
            elif event.key in (pygame.K_n, pygame.K_r):
                self.lab.new_board()

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=240, fleet=())
        study = self.lab.study
        shots = study.observation.num_shots if study is not None else 0
        w.header(surf, "Inside the network",
                 f"{self.lab.config.size} × {self.lab.config.size}  ·  shot {shots}",
                 self.app.now, fx.clamp(self.t / .35))
        if self.view is not None:
            stages = len(self.view.trace.stages)
            pick = self.pick if self.pick and self.pick[0] < stages else None
            hover = self.hover if self.hover and self.hover[0] < stages else None
            self.view.draw(surf, pick, hover)
        color = t.ACCENT if study is not None and study.done else t.MUTED
        line = self.lab.message or "Each tile is one feature map, brighter = larger. " \
                                   "Hover or click a tile for its numbers."
        t.text(surf, line, (40, 636), color, t.LABEL, width=w.W - 80)
        w.hints(surf, [("SPACE", "Next shot"), ("N", "New board"), ("S", "Back to the board"),
                       ("ESC", "Back")], y=w.H - 38)
