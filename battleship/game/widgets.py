"""Drawing pieces every screen shares: backdrop, headers, key hints, buttons.

Colors and type come from ``battleship/theme.py``. The rules the screens keep:
one brass (primary) action per screen, everything else outlined; titles in
spaced capitals; key hints as small keycaps along the bottom edge.
"""

from __future__ import annotations

import math

import pygame

from .. import art
from .. import theme as t
from . import fx, gfx, skins

W, H = 960, 720


def __getattr__(name):
    """``w.P2`` and ``w.P2_DARK``: player 2's colors in the current look."""
    if name in ("P2", "P2_DARK"):
        return getattr(t, name)
    raise AttributeError(name)


def _hook(name):
    return skins.hook("w", name)


@gfx.cached(maxsize=4)
def _vignette(strength: int) -> pygame.Surface:
    """Darker toward the edges and the bottom, so text over the sea stays readable.
    Drawn small and smoothed up: an even gradient at any scale."""
    small = pygame.Surface((W // 8, H // 8), pygame.SRCALPHA)
    cx, cy = W / 2, H * .42
    far = math.hypot(cx, H - cy)
    veil = pygame.Color(t.VEIL)
    for y in range(H // 8):
        for x in range(W // 8):
            d = math.hypot(x * 8 + 4 - cx, y * 8 + 4 - cy) / far
            a = strength * (.55 + .45 * min(1.0, d * 1.15))
            small.set_at((x, y), (veil.r, veil.g, veil.b, min(255, round(a))))
    if gfx.native():
        return pygame.transform.smoothscale(small, (W, H))
    raw = pygame.transform.smoothscale(small, (gfx.px(W), gfx.px(H)))
    return gfx.Surface(raw=raw, size=(W, H))


TITLE_FLEET = ((5, 0.10, 16), (3, 0.52, -11), (4, 0.80, 9))
MENU_FLEET = ((4, 0.86, 10),)          # one ship low down, clear of titles and panels


def backdrop(surf, now: float, dim: int = 170, fleet=MENU_FLEET) -> None:
    """The open sea behind every menu, darkened by ``dim`` (0-255)."""
    hook = _hook("backdrop")
    if hook:
        return hook(surf, now, dim, fleet)
    art.sea_scene(surf, pygame.Rect(0, 0, W, H), int(now * 1000), fleet)
    surf.blit(_vignette(dim), (0, 0))


_spaced_cache: dict = {}


def spaced(words: str, size: int, color=None, bold: bool = True, spacing: float = .12,
           role: str = "ui"):
    """Capitals with letter spacing (pygame has none): one surface, cached."""
    color = t.TEXT if color is None else color
    f = t.font(size, bold, role)
    key = (words, size, gfx._color_key(color), bold, spacing, role, gfx.key())
    hit = _spaced_cache.get(key)
    if hit is None:
        if len(_spaced_cache) > 600:
            _spaced_cache.clear()
        hit = gfx.spaced(f, words, color, round(size * spacing * skins.current().tracking))
        _spaced_cache[key] = hit
    return hit.copy() if isinstance(hit, pygame.Surface) else gfx.Surface(
        raw=hit.raw, scale=hit.s, size=(hit.lw, hit.lh), shared=True)


def blit_at(surf, image, anchor: str, pos, alpha: int = 255) -> pygame.Rect:
    rect = image.get_rect(**{anchor: pos})
    if alpha < 255:
        image = image.copy()
        image.set_alpha(alpha)
    surf.blit(image, rect)
    return rect


def header(surf, title: str, step: str = "", now: float = 0.0, enter: float = 1.0) -> None:
    """Screen title top left, a step marker ("1 / 3") top right. ``enter`` 0..1 slides it in."""
    hook = _hook("header")
    if hook:
        return hook(surf, title, step, now, enter)
    x = fx.lerp(-40, 48, fx.ease_out(enter))
    alpha = round(255 * fx.clamp(enter * 1.5))
    blit_at(surf, spaced(title.upper(), 30), "topleft", (x, 36), alpha)
    gfx.draw.line(surf, t.ACCENT, (x, 82), (x + 56, 82), 3)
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
    hook = _hook("keycap")
    if hook:
        hook(surf, rect, key)
        if not _glyph_keys(key):
            return w
    else:
        gfx.draw.rect(surf, t.KEY, rect, border_radius=min(4, t.RADIUS + 1))
        gfx.draw.line(surf, t.SHADOW, (rect.x + 3, rect.bottom), (rect.right - 4, rect.bottom), 2)
        gfx.draw.rect(surf, t.KEY_EDGE, rect, 1, border_radius=min(4, t.RADIUS + 1))
    ink = t.KEY_TEXT if hasattr(t, "KEY_TEXT") else t.TEXT
    if _glyph_keys(key):
        cx = rect.x + 13
        for ch in key.replace(" ", ""):
            cy = rect.centery
            if ch == "⌫":
                pts = [(cx - 5, cy), (cx - 1, cy - 4), (cx + 5, cy - 4), (cx + 5, cy + 4), (cx - 1, cy + 4)]
                gfx.draw.polygon(surf, ink, pts, 1)
            else:
                dx, dy = ARROWS[ch]
                tip = (cx + 4 * dx, cy + 4 * dy)
                back = (cx - 3 * dx, cy - 3 * dy)
                side = (4 * dy, 4 * dx)
                gfx.draw.polygon(surf, ink, [tip, (back[0] + side[0], back[1] + side[1]),
                                                   (back[0] - side[0], back[1] - side[1])])
            cx += 12
    else:
        label = f.render(key, True, ink)
        surf.blit(label, label.get_rect(center=rect.center))
    return w


def hints(surf, items, y: int = H - 40, align: str = "center") -> None:
    """Key hints: ``items`` is [(key, what it does)]."""
    hook = _hook("hints")
    if hook:
        return hook(surf, items, y, align)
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


def panel(surf, rect, alpha: int = 235, border=None) -> None:
    """A steel card."""
    border = t.BORDER if border is None else border
    hook = _hook("panel")
    if hook:
        return hook(surf, rect, alpha, border)
    card = gfx.Surface(rect.size, pygame.SRCALPHA)
    c = pygame.Color(t.SURFACE)
    card.fill((c.r, c.g, c.b, alpha))
    surf.blit(card, rect.topleft)
    gfx.draw.rect(surf, border, rect, 1, border_radius=t.RADIUS_SM)


def button(surf, rect, words: str, focused: bool = False, primary: bool = False,
           enabled: bool = True) -> None:
    """Primary = brass, at most one per screen; the rest are outlined steel."""
    hook = _hook("button")
    if hook:
        return hook(surf, rect, words, focused, primary, enabled)
    if not enabled:
        gfx.draw.rect(surf, t.BORDER, rect, 1, border_radius=t.RADIUS)
        t.text(surf, words, rect.center, t.FAINT, t.BODY, True, "center")
        return
    if primary:
        gfx.draw.rect(surf, t.ACCENT_HOVER if focused else t.ACCENT, rect, border_radius=t.RADIUS)
        gfx.draw.line(surf, t.LIP, (rect.x + 2, rect.bottom - 2), (rect.right - 3, rect.bottom - 2), 2)
        t.text(surf, words, rect.center, t.ON_ACCENT, t.BODY, True, "center")
    else:
        gfx.draw.rect(surf, t.SURFACE_HOVER if focused else t.BG, rect, border_radius=t.RADIUS)
        gfx.draw.rect(surf, t.ACCENT if focused else t.BORDER, rect, 2 if focused else 1,
                         border_radius=t.RADIUS)
        t.text(surf, words, rect.center, t.TEXT, t.BODY, True, "center")


def outline(surf, rect, color=None) -> None:
    """A thin frame round a picture."""
    color = t.BORDER if color is None else color
    hook = _hook("outline")
    if hook:
        return hook(surf, rect, color)
    gfx.draw.rect(surf, color, rect, 1, border_radius=t.RADIUS_SM)


def focus(surf, rect) -> None:
    """The ring round the focused panel of a list, in the panel's own shape."""
    hook = _hook("focus")
    if hook:
        return hook(surf, rect)
    gfx.draw.rect(surf, t.ACCENT, rect, 2, border_radius=t.RADIUS_SM)


def highlight(surf, rect, now: float = 0.0) -> None:
    """The bar behind the focused row of a menu list."""
    hook = _hook("highlight")
    if hook:
        return hook(surf, rect, now)
    layer = _fade_bar(rect.w, rect.h)
    surf.blit(layer, rect.topleft)
    gfx.draw.rect(surf, t.ACCENT, (rect.x, rect.y, 4, rect.h))


@gfx.cached(maxsize=8)
def _fade_bar(width: int, height: int):
    """Brass fading to the right."""
    layer = gfx.Surface((width, height), pygame.SRCALPHA)
    c = t.rgb(t.ACCENT)
    for x in range(0, width, 2):
        a = round(120 * (1 - x / width) ** 1.5)
        gfx.draw.rect(layer, (*c, a), (x, 0, 2, height))
    return layer


def chip(surf, pos, words: str, color=None, fill=None, anchor="topleft") -> pygame.Rect:
    """A small capsule label (a player's class, a board name)."""
    color = t.MUTED if color is None else color
    label = spaced(words.upper(), 11, color, spacing=.16)
    rect = label.get_rect()
    rect.inflate_ip(16, 8)
    setattr(rect, anchor, pos)
    hook = _hook("chip")
    if hook:
        hook(surf, rect, label, color, fill)
        return rect
    if fill:
        gfx.draw.rect(surf, fill, rect, border_radius=rect.h // 2)
    gfx.draw.rect(surf, color, rect, 1, border_radius=rect.h // 2)
    surf.blit(label, label.get_rect(center=rect.center))
    return rect


def bar(surf, rect, fraction: float, color=None, track=None) -> None:
    color = t.ACCENT if color is None else color
    track = t.KEY if track is None else track
    hook = _hook("bar")
    if hook:
        return hook(surf, rect, fraction, color, track)
    gfx.draw.rect(surf, track, rect, border_radius=rect.h // 2)
    filled = rect.copy()
    filled.w = max(rect.h, round(rect.w * fx.clamp(fraction)))
    gfx.draw.rect(surf, color, filled, border_radius=rect.h // 2)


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


def paragraph(surf, words: str, pos, width: int, color=None, size=None, leading=1.35,
              most: int | None = None) -> int:
    """Wrapped text; returns the y below it."""
    color = t.MUTED if color is None else color
    f = t.font(t.BODY if size is None else size)
    x, y = pos
    lines = wrap(words, f, width)
    if most is not None and len(lines) > most:
        lines = lines[:most]
        lines[-1] = lines[-1].rstrip(".,") + "…"
    for line in lines:
        surf.blit(f.render(line, True, color), (x, y))
        y += round(f.get_height() * leading)
    return y


def lock_glyph(surf, center, color=None, size: int = 12) -> None:
    color = t.FAINT if color is None else color
    x, y = center
    body = pygame.Rect(0, 0, size, round(size * .8))
    body.midtop = (x, y - size * .1)
    gfx.draw.arc(surf, color, (x - size * .32, y - size * .75, size * .64, size * .9), 0, math.pi, 2)
    gfx.draw.rect(surf, color, body, border_radius=2)


def pips(surf, pos, total: int, alive: int, color=None, dead=None, size: int = 8) -> None:
    """One small hull per ship: filled while afloat."""
    color = t.TEXT if color is None else color
    dead = t.SCORCHED if dead is None else dead
    hook = _hook("pips")
    if hook:
        return hook(surf, pos, total, alive, color, dead, size)
    x, y = pos
    for i in range(total):
        rect = pygame.Rect(x + i * (size * 2 + 4), y, size * 2, size)
        gfx.draw.rect(surf, color if i < alive else dead, rect, border_radius=min(size // 2, t.RADIUS * 2))
