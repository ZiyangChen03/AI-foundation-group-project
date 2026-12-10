"""Draw in the game's 960 x 720 units at the screen's own resolution.

Every screen lays itself out on a 960 x 720 grid. Stretching a finished
960 x 720 picture to a 1080p screen blurs it, so instead the picture is drawn
at the size it will be shown: a 1.5x screen gets a 1440 x 1080 canvas and
every rectangle, line, circle and letter is drawn 1.5x bigger, sharp.

The screens keep their coordinates. They call ``gfx.Surface``, ``gfx.draw``
and ``gfx.transform`` where they used ``pygame.Surface``, ``pygame.draw`` and
``pygame.transform``; those take 960 x 720 units and draw in screen pixels.
At a scale of 1 (the tests, a 960 x 720 window) they hand back plain pygame
surfaces and call pygame directly, so nothing changes there.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from functools import lru_cache, wraps

import pygame

SCALE = 1.0                 # screen pixels per game unit, for the frame being drawn
SKIN = "default"            # the look; cached pictures are kept per look and scale
PIXEL = False               # a pixel-art look: scaling keeps hard pixels


def use(scale: float, skin: str | None = None, pixel: bool | None = None) -> None:
    """Set the scale (and look) the next frame is drawn at."""
    global SCALE, SKIN, PIXEL
    SCALE = float(scale)
    if skin is not None:
        SKIN = skin
    if pixel is not None:
        PIXEL = pixel


def key() -> tuple:
    """What a cached picture depends on besides its own arguments."""
    return SCALE, SKIN


def native() -> bool:
    """True when game units are screen pixels and plain pygame is used."""
    return SCALE == 1.0


def cached(maxsize: int = 128):
    """``lru_cache`` that also keys on the scale and the look."""
    def wrap(fn):
        @lru_cache(maxsize=maxsize)
        def inner(k, *args, **kwargs):
            return fn(*args, **kwargs)

        @wraps(fn)
        def outer(*args, **kwargs):
            return inner(key(), *args, **kwargs)
        outer.cache_clear = inner.cache_clear
        return outer
    return wrap


# --- numbers -------------------------------------------------------------------------


def px(v: float, s: float | None = None) -> int:
    """A game-unit coordinate in screen pixels."""
    return int(math.floor(v * (SCALE if s is None else s) + .5))


def stroke(width: float, s: float | None = None) -> int:
    """A line width in screen pixels: never thinner than one pixel."""
    if width <= 0:
        return 0
    return max(1, int(width * (SCALE if s is None else s) + .5))


def prect(rect, s: float | None = None) -> pygame.Rect:
    """A game-unit rectangle in screen pixels. Edges are rounded, not sizes, so
    rectangles that touch in game units still touch on screen."""
    s = SCALE if s is None else s
    x, y, w, h = rect
    x0, y0 = px(x, s), px(y, s)
    x1, y1 = px(x + w, s), px(y + h, s)
    return pygame.Rect(x0, y0, max(1 if w > 0 else 0, x1 - x0), max(1 if h > 0 else 0, y1 - y0))


def ppoint(p, s: float | None = None) -> tuple[float, float]:
    s = SCALE if s is None else s
    return p[0] * s, p[1] * s


def _color_key(color):
    if isinstance(color, (str, pygame.Color)):
        return tuple(pygame.Color(color))
    return tuple(color)


# --- surfaces --------------------------------------------------------------------------


class Surface:
    """A picture measured in game units, stored in screen pixels (``raw``)."""

    __slots__ = ("raw", "s", "lw", "lh", "shared")

    def __init__(self, size=None, flags: int = 0, *, raw: pygame.Surface | None = None,
                 scale: float | None = None, shared: bool = False):
        self.s = SCALE if scale is None else scale
        if raw is None:
            w, h = size
            raw = pygame.Surface((max(1, px(w, self.s)), max(1, px(h, self.s))), flags)
            self.lw, self.lh = float(w), float(h)
        elif size is not None:
            self.lw, self.lh = float(size[0]), float(size[1])
        else:
            self.lw, self.lh = raw.get_width() / self.s, raw.get_height() / self.s
        self.raw = raw
        self.shared = shared

    def __new__(cls, size=None, flags: int = 0, **kwargs):
        if not kwargs and SCALE == 1.0:              # plain pygame at a scale of 1
            return pygame.Surface(size, flags)
        return super().__new__(cls)

    # copy on write: text pictures are shared by the font cache
    def _own(self) -> pygame.Surface:
        if self.shared:
            self.raw = self.raw.copy()
            self.shared = False
        return self.raw

    # size
    def get_width(self) -> int:
        return int(self.lw + .5)

    def get_height(self) -> int:
        return int(self.lh + .5)

    def get_size(self) -> tuple[int, int]:
        return self.get_width(), self.get_height()

    def get_rect(self, **where) -> pygame.Rect:
        rect = pygame.Rect(0, 0, self.get_width(), self.get_height())
        for name, value in where.items():
            setattr(rect, name, value)
        return rect

    # drawing on it
    def blit(self, source, dest, area=None, special_flags: int = 0):
        target = self._own()
        if len(dest) == 4 or isinstance(dest, pygame.Rect):
            x, y = dest[0], dest[1]
        else:
            x, y = dest
        if isinstance(source, Surface):
            raw, w, h = source.raw, source.lw, source.lh
        else:                                       # a plain picture: it is in game units
            w, h = source.get_size()
            raw = pygame.transform.smoothscale(source, (max(1, px(w, self.s)), max(1, px(h, self.s))))
        target.blit(raw, (px(x, self.s), px(y, self.s)),
                    None if area is None else prect(area, self.s), special_flags)
        if area is not None:
            w, h = area[2], area[3]
        return pygame.Rect(round(x), round(y), round(w), round(h))

    def fill(self, color, rect=None, special_flags: int = 0):
        self._own().fill(color, None if rect is None else prect(rect, self.s), special_flags)
        return self.get_rect() if rect is None else pygame.Rect(rect)

    def set_at(self, pos, color) -> None:
        self._own().fill(color, prect((pos[0], pos[1], 1, 1), self.s))

    def get_at(self, pos):
        return self.raw.get_at((min(self.raw.get_width() - 1, px(pos[0], self.s)),
                                min(self.raw.get_height() - 1, px(pos[1], self.s))))

    # whole-picture settings
    def set_alpha(self, value, flags: int = 0) -> None:
        self._own().set_alpha(value, flags)

    def get_alpha(self):
        return self.raw.get_alpha()

    def set_colorkey(self, color, flags: int = 0) -> None:
        self._own().set_colorkey(color, flags)

    def set_clip(self, rect=None) -> None:
        self._own().set_clip(None if rect is None else prect(rect, self.s))

    def get_clip(self) -> pygame.Rect:
        c = self.raw.get_clip()
        return pygame.Rect(round(c.x / self.s), round(c.y / self.s), round(c.w / self.s),
                           round(c.h / self.s))

    def get_flags(self) -> int:
        return self.raw.get_flags()

    def copy(self) -> Surface:
        return Surface(raw=self.raw.copy(), scale=self.s, size=(self.lw, self.lh))

    def convert_alpha(self, *args) -> Surface:
        return self

    def convert(self, *args) -> Surface:
        return self

    def subsurface(self, rect) -> Surface:
        r = prect(rect, self.s).clip(self.raw.get_rect())
        return Surface(raw=self._own().subsurface(r), scale=self.s, size=(rect[2], rect[3]))


_scratch: dict = {}


def scratch(size):
    """A cleared see-through layer, reused frame after frame (blit it before asking
    for another of the same size)."""
    k = (tuple(size), SCALE)
    layer = _scratch.get(k)
    if layer is None:
        if len(_scratch) > 24:
            _scratch.clear()
        layer = _scratch[k] = Surface(size, pygame.SRCALPHA)
    else:
        layer.fill((0, 0, 0, 0))
    return layer


def wrap(raw: pygame.Surface, scale: float) -> Surface | pygame.Surface:
    """Treat a screen-pixel picture as drawn at ``scale``."""
    if scale == 1.0:
        return raw
    return Surface(raw=raw, scale=scale)


def frame(surf, color, rect, inset: int = 0) -> None:
    """A line one screen pixel wide round ``rect``, ``inset`` screen pixels inside its
    edge. Insets in game units can round onto the same pixel as the edge and paint
    over it; counted in screen pixels, two nested frames never touch."""
    r = prect(rect, scale_of(surf)).inflate(-2 * inset, -2 * inset)
    if r.w > 0 and r.h > 0:
        target = surf._own() if isinstance(surf, Surface) else surf
        pygame.draw.rect(target, color, r, 1)


def raw(surf) -> pygame.Surface:
    """The screen pixels behind a picture."""
    return surf.raw if isinstance(surf, Surface) else surf


def scale_of(surf) -> float:
    return surf.s if isinstance(surf, Surface) else 1.0


# --- drawing -----------------------------------------------------------------------------


class draw:  # noqa: N801  (stands in for the pygame.draw module)
    """``pygame.draw`` in game units."""

    @staticmethod
    def rect(surf, color, rect, width: int = 0, border_radius: int = 0, **corners):
        if not isinstance(surf, Surface):
            return pygame.draw.rect(surf, color, rect, width, border_radius, **corners)
        s = surf.s
        corners = {k: (px(v, s) if v > 0 else v) for k, v in corners.items()}
        return pygame.draw.rect(surf._own(), color, prect(rect, s), stroke(width, s),
                                px(border_radius, s) if border_radius > 0 else border_radius,
                                **corners)

    @staticmethod
    def circle(surf, color, center, radius, width: int = 0, **quarters):
        if not isinstance(surf, Surface):
            return pygame.draw.circle(surf, color, center, radius, width, **quarters)
        s = surf.s
        return pygame.draw.circle(surf._own(), color, ppoint(center, s), max(.5, radius * s),
                                  stroke(width, s), **quarters)

    @staticmethod
    def line(surf, color, start, end, width: int = 1):
        if not isinstance(surf, Surface):
            return pygame.draw.line(surf, color, start, end, width)
        s = surf.s
        return pygame.draw.line(surf._own(), color, ppoint(start, s), ppoint(end, s), stroke(width, s))

    @staticmethod
    def lines(surf, color, closed, points, width: int = 1):
        if not isinstance(surf, Surface):
            return pygame.draw.lines(surf, color, closed, points, width)
        s = surf.s
        return pygame.draw.lines(surf._own(), color, closed, [ppoint(p, s) for p in points],
                                 stroke(width, s))

    @staticmethod
    def aaline(surf, color, start, end, blend: int = 1):
        if not isinstance(surf, Surface):
            return pygame.draw.aaline(surf, color, start, end, blend)
        s = surf.s
        return pygame.draw.aaline(surf._own(), color, ppoint(start, s), ppoint(end, s), blend)

    @staticmethod
    def aalines(surf, color, closed, points, blend: int = 1):
        if not isinstance(surf, Surface):
            return pygame.draw.aalines(surf, color, closed, points, blend)
        s = surf.s
        return pygame.draw.aalines(surf._own(), color, closed, [ppoint(p, s) for p in points], blend)

    @staticmethod
    def polygon(surf, color, points, width: int = 0):
        if not isinstance(surf, Surface):
            return pygame.draw.polygon(surf, color, points, width)
        s = surf.s
        return pygame.draw.polygon(surf._own(), color, [ppoint(p, s) for p in points], stroke(width, s))

    @staticmethod
    def arc(surf, color, rect, start, stop, width: int = 1):
        if not isinstance(surf, Surface):
            return pygame.draw.arc(surf, color, rect, start, stop, width)
        s = surf.s
        return pygame.draw.arc(surf._own(), color, prect(rect, s), start, stop, stroke(width, s))

    @staticmethod
    def ellipse(surf, color, rect, width: int = 0):
        if not isinstance(surf, Surface):
            return pygame.draw.ellipse(surf, color, rect, width)
        s = surf.s
        return pygame.draw.ellipse(surf._own(), color, prect(rect, s), stroke(width, s))


class transform:  # noqa: N801  (stands in for the pygame.transform module)
    """``pygame.transform`` in game units."""

    @staticmethod
    def smoothscale(surf, size):
        resize = pygame.transform.scale if PIXEL else pygame.transform.smoothscale
        if not isinstance(surf, Surface):
            return resize(surf, size)
        phys = (max(1, px(size[0], surf.s)), max(1, px(size[1], surf.s)))
        return Surface(raw=resize(surf.raw, phys), scale=surf.s, size=size)

    @staticmethod
    def scale(surf, size):
        if not isinstance(surf, Surface):
            return pygame.transform.scale(surf, size)
        phys = (max(1, px(size[0], surf.s)), max(1, px(size[1], surf.s)))
        return Surface(raw=pygame.transform.scale(surf.raw, phys), scale=surf.s, size=size)

    @staticmethod
    def rotate(surf, angle):
        if not isinstance(surf, Surface):
            return pygame.transform.rotate(surf, angle)
        return Surface(raw=pygame.transform.rotate(surf.raw, angle), scale=surf.s)

    @staticmethod
    def rotozoom(surf, angle, zoom):
        if not isinstance(surf, Surface):
            return pygame.transform.rotozoom(surf, angle, zoom)
        return Surface(raw=pygame.transform.rotozoom(surf.raw, angle, zoom), scale=surf.s)

    @staticmethod
    def flip(surf, flip_x, flip_y):
        if not isinstance(surf, Surface):
            return pygame.transform.flip(surf, flip_x, flip_y)
        return Surface(raw=pygame.transform.flip(surf.raw, flip_x, flip_y), scale=surf.s,
                       size=(surf.lw, surf.lh))


# --- type ----------------------------------------------------------------------------------


class Font:
    """A font sized in game units: letters are drawn at the screen's resolution.

    Rendered words are cached (screens redraw the same labels every frame).
    ``antialias`` is fixed for pixel fonts, which must stay hard-edged.
    """

    CACHE = 768

    def __init__(self, font: pygame.font.Font, scale: float, antialias: bool | None = None):
        self.font, self.s, self.antialias = font, scale, antialias
        self._renders: OrderedDict = OrderedDict()

    def render(self, words, antialias, color, background=None):
        aa = antialias if self.antialias is None else self.antialias
        k = (words, aa, _color_key(color), None if background is None else _color_key(background))
        hit = self._renders.get(k)
        if hit is None:
            hit = self.font.render(words, aa, color, background)
            self._renders[k] = hit
            if len(self._renders) > self.CACHE:
                self._renders.popitem(last=False)
        else:
            self._renders.move_to_end(k)
        if self.s == 1.0:
            return hit.copy()
        return Surface(raw=hit, scale=self.s, shared=True)

    def size(self, words) -> tuple[int, int]:
        w, h = self.font.size(words)
        return int(w / self.s + .5), int(h / self.s + .5)

    def width(self, words) -> float:
        """Exact width in game units (``size`` rounds)."""
        return self.font.size(words)[0] / self.s

    def get_height(self) -> int:
        return int(self.font.get_height() / self.s + .5)

    def get_linesize(self) -> int:
        return int(self.font.get_linesize() / self.s + .5)

    def get_ascent(self) -> int:
        return int(self.font.get_ascent() / self.s + .5)

    def get_descent(self) -> int:
        return int(self.font.get_descent() / self.s - .5)


def spaced(font, words: str, color, gap: float, antialias: bool = True):
    """Letters set ``gap`` game units apart, as one picture. Glyphs are placed in
    screen pixels, so the spacing stays even at any scale."""
    s = font.s if isinstance(font, Font) else 1.0
    real = font.font if isinstance(font, Font) else font
    aa = antialias if not isinstance(font, Font) or font.antialias is None else font.antialias
    g = gap * s
    glyphs = [real.render(ch, aa, color) for ch in words]
    width = sum(x.get_width() for x in glyphs) + g * max(0, len(glyphs) - 1)
    out = pygame.Surface((max(1, math.ceil(width)), real.get_height()), pygame.SRCALPHA)
    x = 0.0
    for glyph in glyphs:
        out.blit(glyph, (round(x), 0))
        x += glyph.get_width() + g
    return wrap(out, s)
