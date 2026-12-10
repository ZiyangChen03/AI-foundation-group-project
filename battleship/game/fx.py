"""Motion helpers: easing curves, particles and screen shake.

Times are in seconds. Every scene keeps its own clock and asks these curves
where things should be, so nothing depends on the frame rate.
"""

from __future__ import annotations

import math
import random

import pygame

from . import gfx


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def progress(t: float, start: float, duration: float) -> float:
    """0 before ``start``, 1 after ``start + duration``, linear in between."""
    return clamp((t - start) / duration) if duration > 0 else float(t >= start)


def ease_out(x: float) -> float:
    """Fast start, gentle stop (cubic)."""
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in_out(x: float) -> float:
    x = clamp(x)
    return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out_back(x: float, overshoot: float = 1.6) -> float:
    """Overshoots a little and settles: for things that land."""
    x = clamp(x)
    return 1 + (overshoot + 1) * (x - 1) ** 3 + overshoot * (x - 1) ** 2


def lerp(a: float, b: float, x: float) -> float:
    return a + (b - a) * x


def pulse(t: float, period: float = 1.2) -> float:
    """0..1..0 once per ``period``."""
    return .5 - .5 * math.cos(2 * math.pi * t / period)


def mix(c1, c2, x: float):
    """Blend two colors."""
    a, b = pygame.Color(c1), pygame.Color(c2)
    x = clamp(x)
    return (round(lerp(a.r, b.r, x)), round(lerp(a.g, b.g, x)), round(lerp(a.b, b.b, x)))


class Particles:
    """Short-lived dots: splash droplets, sparks, smoke."""

    def __init__(self, seed: int = 0):
        self.items: list[list] = []
        self.rings: list[list] = []      # [x, y, color, radius, age, life, width]
        self.rng = random.Random(seed)

    def ring(self, pos, color, radius: float, life: float = .6, width: int = 2,
             delay: float = 0.0) -> None:
        """A circle that grows to ``radius`` and fades: a ripple or a shock wave."""
        self.rings.append([pos[0], pos[1], pygame.Color(color), radius, -delay, life, width])

    def burst(self, pos, color, count=16, speed=(60, 220), life=(.35, .8), size=(2, 4),
              gravity=420.0, spread=math.tau, angle=-math.pi / 2, drag=0.0):
        x, y = pos
        for _ in range(count):
            a = angle + self.rng.uniform(-spread / 2, spread / 2)
            v = self.rng.uniform(*speed)
            lf = self.rng.uniform(*life)
            self.items.append([x, y, math.cos(a) * v, math.sin(a) * v, lf, lf,
                               pygame.Color(color), self.rng.uniform(*size), gravity, drag])

    def update(self, dt: float) -> None:
        alive = []
        for p in self.items:
            p[4] -= dt
            if p[4] <= 0:
                continue
            damp = 1 - min(1.0, p[9] * dt)
            p[2] *= damp
            p[3] = p[3] * damp + p[8] * dt
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            alive.append(p)
        self.items = alive
        for r in self.rings:
            r[4] += dt
        self.rings = [r for r in self.rings if r[4] < r[5]]

    def draw(self, surf: pygame.Surface, offset=(0, 0)) -> None:
        ox, oy = offset
        for x, y, color, radius, age, life, width in self.rings:
            if age < 0:
                continue
            k = age / life
            r = max(2, round(radius * ease_out(k)))
            layer = gfx.Surface((r * 2 + 4, r * 2 + 4), pygame.SRCALPHA)
            gfx.draw.circle(layer, (color.r, color.g, color.b, round(220 * (1 - k) ** 1.5)),
                               (r + 2, r + 2), r, width)
            surf.blit(layer, (x + ox - r - 2, y + oy - r - 2))
        for x, y, _, _, left, life, color, size, _, _ in self.items:
            k = left / life
            r = max(1, round(size * (.4 + .6 * k)))
            dot = gfx.Surface((r * 2 + 2, r * 2 + 2), pygame.SRCALPHA)
            gfx.draw.circle(dot, (color.r, color.g, color.b, round(255 * min(1, k * 1.4))),
                               (r + 1, r + 1), r)
            surf.blit(dot, (x + ox - r - 1, y + oy - r - 1))

    def __len__(self) -> int:
        return len(self.items) + len(self.rings)


class Shake:
    """Screen shake that dies away."""

    def __init__(self):
        self.strength = 0.0
        self.rng = random.Random(7)

    def kick(self, strength: float) -> None:
        self.strength = max(self.strength, strength)

    def update(self, dt: float) -> None:
        self.strength = max(0.0, self.strength - dt * 40)

    def offset(self) -> tuple[int, int]:
        if self.strength <= 0.2:
            return 0, 0
        s = self.strength
        return round(self.rng.uniform(-s, s)), round(self.rng.uniform(-s, s))
