"""What the player has chosen so far, carried from screen to screen."""

from __future__ import annotations

from dataclasses import dataclass, field

import pygame

from .match import Series

VERSUS, AI_VS_AI, SOLO, LAB = "versus", "aivai", "solo", "lab"
MODE_NAMES = {VERSUS: "You vs AI", AI_VS_AI: "AI vs AI", SOLO: "Solo hunt", LAB: "AI lab"}


@dataclass
class Session:
    mode: str = VERSUS
    board: str = "mini"
    picks: list = field(default_factory=lambda: [None, None])   # Fighter per seat
    layout: object = None              # the person's own fleet, once placed
    series: Series = field(default_factory=Series)
    seed: int = 0

    def next_seed(self) -> int:
        self.seed += 1
        return self.seed


def intent(event) -> str | None:
    """Arrow keys, WASD, Enter and Esc as menu moves."""
    if event.type != pygame.KEYDOWN:
        return None
    return {pygame.K_LEFT: "left", pygame.K_a: "left", pygame.K_RIGHT: "right",
            pygame.K_d: "right", pygame.K_UP: "up", pygame.K_w: "up", pygame.K_DOWN: "down",
            pygame.K_s: "down", pygame.K_RETURN: "ok", pygame.K_KP_ENTER: "ok",
            pygame.K_SPACE: "ok", pygame.K_ESCAPE: "back",
            pygame.K_BACKSPACE: "back"}.get(event.key)
