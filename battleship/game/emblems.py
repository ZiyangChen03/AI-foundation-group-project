"""Each fighter's badge: a round insignia drawn from shapes, no image files.

The ring color says the family (rules, planners, tables, networks, you); the
mark inside says how that player hunts: dice for random, a crosshair for
hunt-target, contour rings for probability density, a radar sweep for the
belief planner, and so on.
"""

from __future__ import annotations

import math
from functools import lru_cache

import pygame

from .. import theme as t

FAMILY_COLORS = {
    "you": t.ACCENT,
    "rules": "#d2b07a",        # sand
    "planner": "#86bdd0",      # sea glass
    "table": "#a9c48e",        # sage
    "network": "#bba1d6",      # lavender
}


def _arc(s, color, center, r, a0, a1, width):
    x, y = center
    pygame.draw.arc(s, color, (x - r, y - r, 2 * r, 2 * r), a0, a1, width)


def _mark(s, mark: str, c, r, color, letter: str):
    x, y = c
    w = max(2, round(r * .1))
    if mark == "anchor":
        pygame.draw.line(s, color, (x, y - r * .5), (x, y + r * .52), w + 1)
        pygame.draw.circle(s, color, (x, round(y - r * .62)), round(r * .13), w)
        pygame.draw.line(s, color, (x - r * .3, y - r * .3), (x + r * .3, y - r * .3), w + 1)
        steps = 28                                # a thick arc from dots: pygame's arc leaves gaps
        for k in range(steps + 1):
            a = math.pi * (1.08 + .84 * k / steps)
            px, py = x + r * .5 * math.cos(a), y + r * .05 - r * .5 * math.sin(a)
            pygame.draw.circle(s, color, (round(px), round(py)), max(1, (w + 1) // 2 + 1))
        for side in (-1, 1):                      # flukes
            tip = (x + side * r * .5 * math.cos(math.pi * .08), y + r * .05 + r * .04)
            pygame.draw.polygon(s, color, [tip, (tip[0] - side * r * .16, tip[1] - r * .14),
                                           (tip[0] + side * r * .06, tip[1] - r * .2)])
    elif mark == "dice":
        for dx, dy in ((-.32, -.32), (.32, -.32), (0, 0), (-.32, .32), (.32, .32)):
            pygame.draw.circle(s, color, (round(x + dx * r), round(y + dy * r)), round(r * .11))
    elif mark in ("crosshair", "crosshair-parity"):
        if mark == "crosshair-parity":
            q = r * .2
            for i in range(-2, 2):
                for j in range(-2, 2):
                    if (i + j) % 2 == 0:
                        pygame.draw.rect(s, (*pygame.Color(color)[:3], 70),
                                         (x + i * q, y + j * q, q, q))
        pygame.draw.circle(s, color, c, round(r * .42), w)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pygame.draw.line(s, color, (x + dx * r * .2, y + dy * r * .2),
                             (x + dx * r * .62, y + dy * r * .62), w)
    elif mark == "contour":
        for k, f in enumerate((.6, .42, .24)):
            pygame.draw.ellipse(s, color, (x - r * f * 1.1 + k * 2, y - r * f * .85, r * f * 2.2, r * f * 1.7), w)
        pygame.draw.circle(s, color, (x + 4, y), round(r * .07) + 1)
    elif mark == "radar":
        rr = r * .6
        for f in (1.0, .66, .33):
            pygame.draw.circle(s, color, c, round(rr * f), max(1, w - (0 if f == 1.0 else 1)))
        a0 = math.pi * .28
        wedge = [c] + [(x + rr * math.cos(a0 + .06 * i), y - rr * math.sin(a0 + .06 * i))
                       for i in range(14)]
        pygame.draw.polygon(s, (*pygame.Color(color)[:3], 110), wedge)
        pygame.draw.line(s, color, c, (x + rr * math.cos(a0), y - rr * math.sin(a0)), w)
        for bx, by in ((-.28, .22), (.2, .3)):     # two contacts
            pygame.draw.circle(s, color, (round(x + bx * r), round(y + by * r)), max(2, round(r * .07)))
    elif mark == "star":
        pts = []
        for i in range(8):
            a = math.pi / 2 + i * math.pi / 4
            rr = r * (.62 if i % 2 == 0 else .2)
            pts.append((x + rr * math.cos(a), y - rr * math.sin(a)))
        pygame.draw.polygon(s, color, pts)
    elif mark == "sonar":
        pygame.draw.circle(s, color, (round(x - r * .38), y), round(r * .1))
        for k in range(1, 4):
            _arc(s, color, (x - r * .38, y), r * .25 * k, -math.pi / 3.2, math.pi / 3.2, w)
    elif mark == "tree":
        nodes = [(x - r * .45, y), (x + r * .05, y - r * .35), (x + r * .05, y + r * .35),
                 (x + r * .5, y - r * .5), (x + r * .5, y - r * .15), (x + r * .5, y + r * .2),
                 (x + r * .5, y + r * .5)]
        for a, b in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
            pygame.draw.line(s, color, nodes[a], nodes[b], w)
        for n in nodes:
            pygame.draw.circle(s, color, (round(n[0]), round(n[1])), round(r * .08) + 1)
    elif mark in ("grid", "grid-belief"):
        q = r * .34
        for i in range(4):
            pygame.draw.line(s, color, (x - 1.5 * q + i * q, y - 1.5 * q), (x - 1.5 * q + i * q, y + 1.5 * q), w)
            pygame.draw.line(s, color, (x - 1.5 * q, y - 1.5 * q + i * q), (x + 1.5 * q, y - 1.5 * q + i * q), w)
        if mark == "grid-belief":
            pygame.draw.rect(s, color, (x - .5 * q, y - .5 * q, q, q))
    elif mark == "network":
        layers = [(-.5, (-.3, .3)), (0, (-.45, 0, .45)), (.5, (-.3, .3))]
        pts = [[(x + lx * r, y + ly * r) for ly in col] for lx, col in layers]
        for a, b in ((0, 1), (1, 2)):
            for p in pts[a]:
                for q2 in pts[b]:
                    pygame.draw.line(s, (*pygame.Color(color)[:3], 150), p, q2, 1)
        for col in pts:
            for p in col:
                pygame.draw.circle(s, color, (round(p[0]), round(p[1])), round(r * .1) + 1)
    if letter:
        f = t.font(max(10, round(r * .34)), True)
        label = f.render(letter, True, t.BG)
        tag = pygame.Rect(0, 0, label.get_width() + 8, label.get_height())
        tag.midbottom = (x, round(y + r * .98))
        pygame.draw.rect(s, color, tag, border_radius=tag.h // 2)
        s.blit(label, label.get_rect(center=tag.center))


@lru_cache(maxsize=256)
def emblem(mark: str, family: str, size: int, letter: str = "", dim: bool = False) -> pygame.Surface:
    """A round badge ``size`` pixels across."""
    color = pygame.Color(FAMILY_COLORS.get(family, t.MUTED))
    if dim:
        color = pygame.Color(t.FAINT)
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    c = (size // 2, size // 2)
    r = size // 2 - 2
    pygame.draw.circle(s, "#0d171e", c, r)
    pygame.draw.circle(s, (color.r, color.g, color.b, 40), c, r)
    pygame.draw.circle(s, color, c, r, max(2, size // 28))
    pygame.draw.circle(s, (color.r, color.g, color.b, 90), c, round(r * .82), 1)
    _mark(s, mark, c, r * .8, color, letter)
    return s
