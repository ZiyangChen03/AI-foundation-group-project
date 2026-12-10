"""Drawing pieces every screen shares: backdrop, headers, key hints, buttons.

Colors and type come from ``battleship/theme.py``. The rules the screens keep:
one brass (primary) action per screen, everything else outlined; titles in
spaced capitals; key hints as small keycaps along the bottom edge.
"""

from __future__ import annotations

import math
from functools import lru_cache

import pygame

from .. import art
from .. import theme as t
from . import fx

W, H = 960, 720
P2 = "#7cc4d8"              # player 2's cursor: sea glass, apart from player 1's brass
P2_DARK = "#173a47"


@lru_cache(maxsize=4)
def _vignette(strength: int) -> pygame.Surface:
    """Darker toward the edges and the bottom, so text over the sea stays readable."""
    surf = pygame.Surface((W, H), pygame.SRCALPHA)
    cx, cy = W / 2, H * .42
    far = math.hypot(cx, H - cy)
    step = 8
    for y in range(0, H, step):
        for x in range(0, W, step):
            d = math.hypot(x + step / 2 - cx, y + step / 2 - cy) / far
            a = strength * (.55 + .45 * min(1.0, d * 1.15))
            surf.fill((6, 12, 17, min(255, round(a))), (x, y, step, step))
    return surf


TITLE_FLEET = ((5, 0.10, 16), (3, 0.52, -11), (4, 0.80, 9))
MENU_FLEET = ((4, 0.86, 10),)          # one ship low down, clear of titles and panels


def backdrop(surf, now: float, dim: int = 170, fleet=MENU_FLEET) -> None:
    """The open sea behind every menu, darkened by ``dim`` (0-255)."""
    art.sea_scene(surf, surf.get_rect(), int(now * 1000), fleet)
    surf.blit(_vignette(dim), (0, 0))


def spaced(words: str, size: int, color=t.TEXT, bold: bool = True, spacing: float = .12):
    """Capitals with letter spacing (pygame has none): one surface."""
    f = t.font(size, bold)
    gap = round(size * spacing)
    glyphs = [f.render(ch, True, color) for ch in words]
    width = sum(g.get_width() for g in glyphs) + gap * max(0, len(glyphs) - 1)
    out = pygame.Surface((max(1, width), f.get_height()), pygame.SRCALPHA)
    x = 0
    for g in glyphs:
        out.blit(g, (x, 0))
        x += g.get_width() + gap
    return out


def blit_at(surf, image, anchor: str, pos, alpha: int = 255) -> pygame.Rect:
    rect = image.get_rect(**{anchor: pos})
    if alpha < 255:
        image = image.copy()
        image.set_alpha(alpha)
    surf.blit(image, rect)
    return rect


def header(surf, title: str, step: str = "", now: float = 0.0, enter: float = 1.0) -> None:
    """Screen title top left, a step marker ("1 / 3") top right. ``enter`` 0..1 slides it in."""
    x = fx.lerp(-40, 48, fx.ease_out(enter))
    alpha = round(255 * fx.clamp(enter * 1.5))
    blit_at(surf, spaced(title.upper(), 30), "topleft", (x, 36), alpha)
    pygame.draw.line(surf, t.ACCENT, (x, 82), (x + 56, 82), 3)
    if step:
        blit_at(surf, spaced(step.upper(), 13, t.MUTED, spacing=.2), "topright", (W - 48, 46), alpha)


ARROWS = {"↑": (0, -1), "↓": (0, 1), "←": (-1, 0), "→": (1, 0)}


def _glyph_keys(key: str) -> bool:
    """Arrow and backspace symbols are drawn: the UI font has no glyphs for them."""
    return bool(key) and all(ch in ARROWS or ch == "⌫" or ch == " " for ch in key)


def _key_width(key: str, f) -> int:
    if _glyph_keys(key):
        return 14 + 12 * len(key.replace(" ", ""))
    return max(24, f.size(key)[0] + 14)


def keycap(surf, x: int, y: int, key: str) -> int:
    """A small key with ``key`` on it; returns its width."""
    f = t.font(12, True)
    w = _key_width(key, f)
    rect = pygame.Rect(x, y, w, 22)
    pygame.draw.rect(surf, "#22323e", rect, border_radius=4)
    pygame.draw.line(surf, "#0a1218", (rect.x + 3, rect.bottom), (rect.right - 4, rect.bottom), 2)
    pygame.draw.rect(surf, "#3a5163", rect, 1, border_radius=4)
    if _glyph_keys(key):
        cx = rect.x + 13
        for ch in key.replace(" ", ""):
            cy = rect.centery
            if ch == "⌫":
                pts = [(cx - 5, cy), (cx - 1, cy - 4), (cx + 5, cy - 4), (cx + 5, cy + 4), (cx - 1, cy + 4)]
                pygame.draw.polygon(surf, t.TEXT, pts, 1)
            else:
                dx, dy = ARROWS[ch]
                tip = (cx + 4 * dx, cy + 4 * dy)
                back = (cx - 3 * dx, cy - 3 * dy)
                side = (4 * dy, 4 * dx)
                pygame.draw.polygon(surf, t.TEXT, [tip, (back[0] + side[0], back[1] + side[1]),
                                                   (back[0] - side[0], back[1] - side[1])])
            cx += 12
    else:
        label = f.render(key, True, t.TEXT)
        surf.blit(label, label.get_rect(center=rect.center))
    return w


def hints(surf, items, y: int = H - 40, align: str = "center") -> None:
    """Key hints: ``items`` is [(key, what it does)]."""
    f = t.font(13)
    gap, inner = 22, 8
    widths = []
    for key, words in items:
        kw = _key_width(key, t.font(12, True))
        widths.append(kw + inner + f.size(words)[0])
    total = sum(widths) + gap * (len(items) - 1)
    x = {"center": (W - total) // 2, "left": 48, "right": W - 48 - total}[align]
    for (key, words), w in zip(items, widths):
        kw = keycap(surf, x, y, key)
        surf.blit(f.render(words, True, t.MUTED), (x + kw + inner, y + 3))
        x += w + gap


def panel(surf, rect, alpha: int = 235, border=t.BORDER) -> None:
    """A steel card."""
    card = pygame.Surface(rect.size, pygame.SRCALPHA)
    c = pygame.Color(t.SURFACE)
    card.fill((c.r, c.g, c.b, alpha))
    surf.blit(card, rect.topleft)
    pygame.draw.rect(surf, border, rect, 1, border_radius=t.RADIUS_SM)


def button(surf, rect, words: str, focused: bool = False, primary: bool = False,
           enabled: bool = True) -> None:
    """Primary = brass, at most one per screen; the rest are outlined steel."""
    if not enabled:
        pygame.draw.rect(surf, t.BORDER, rect, 1, border_radius=t.RADIUS)
        t.text(surf, words, rect.center, t.FAINT, t.BODY, True, "center")
        return
    if primary:
        pygame.draw.rect(surf, t.ACCENT_HOVER if focused else t.ACCENT, rect, border_radius=t.RADIUS)
        pygame.draw.line(surf, "#b07a22", (rect.x + 2, rect.bottom - 2), (rect.right - 3, rect.bottom - 2), 2)
        t.text(surf, words, rect.center, t.ON_ACCENT, t.BODY, True, "center")
    else:
        pygame.draw.rect(surf, t.SURFACE_HOVER if focused else t.BG, rect, border_radius=t.RADIUS)
        pygame.draw.rect(surf, t.ACCENT if focused else t.BORDER, rect, 2 if focused else 1,
                         border_radius=t.RADIUS)
        t.text(surf, words, rect.center, t.TEXT, t.BODY, True, "center")


def chip(surf, pos, words: str, color=t.MUTED, fill=None, anchor="topleft") -> pygame.Rect:
    """A small capsule label (a fighter's class, a board name)."""
    label = spaced(words.upper(), 11, color, spacing=.16)
    rect = label.get_rect()
    rect.inflate_ip(16, 8)
    setattr(rect, anchor, pos)
    if fill:
        pygame.draw.rect(surf, fill, rect, border_radius=rect.h // 2)
    pygame.draw.rect(surf, color, rect, 1, border_radius=rect.h // 2)
    surf.blit(label, label.get_rect(center=rect.center))
    return rect


def bar(surf, rect, fraction: float, color=t.ACCENT, track="#22323e") -> None:
    pygame.draw.rect(surf, track, rect, border_radius=rect.h // 2)
    filled = rect.copy()
    filled.w = max(rect.h, round(rect.w * fx.clamp(fraction)))
    pygame.draw.rect(surf, color, filled, border_radius=rect.h // 2)


def wrap(words: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in words.split():
        trial = f"{line} {word}".strip()
        if font.size(trial)[0] <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def paragraph(surf, words: str, pos, width: int, color=t.MUTED, size=t.BODY, leading=1.35,
              most: int | None = None) -> int:
    """Wrapped text; returns the y below it."""
    f = t.font(size)
    x, y = pos
    lines = wrap(words, f, width)
    if most is not None and len(lines) > most:
        lines = lines[:most]
        lines[-1] = lines[-1].rstrip(".,") + "…"
    for line in lines:
        surf.blit(f.render(line, True, color), (x, y))
        y += round(f.get_height() * leading)
    return y


def lock_glyph(surf, center, color=t.FAINT, size: int = 12) -> None:
    x, y = center
    body = pygame.Rect(0, 0, size, round(size * .8))
    body.midtop = (x, y - size * .1)
    pygame.draw.arc(surf, color, (x - size * .32, y - size * .75, size * .64, size * .9), 0, math.pi, 2)
    pygame.draw.rect(surf, color, body, border_radius=2)


def pips(surf, pos, total: int, alive: int, color=t.TEXT, dead=t.SCORCHED, size: int = 8) -> None:
    """One small hull per ship: filled while afloat."""
    x, y = pos
    for i in range(total):
        rect = pygame.Rect(x + i * (size * 2 + 4), y, size * 2, size)
        pygame.draw.rect(surf, color if i < alive else dead, rect, border_radius=size // 2)
