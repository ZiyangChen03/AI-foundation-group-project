"""Looks: the same game drawn three ways, picked on the THEME screen.

    default   the chart room: steel, brass and open sea, in a ship's-bridge
              console that fills a wide screen
    cyber     a neon combat net: acid yellow for you and the interface, hot
              red for the enemy and damage, cyan for scans
    retro     an arcade cabinet: 640 x 480 pixels on a curved CRT

A look is a ``Skin``. It sets the colors and shapes (``theme.apply``), picks
the fonts, decides where the game sits in the window and what fills the rest
(``layout`` and ``layers``), and may redraw any shared widget or board layer
(methods named ``w_<widget>`` and ``b_<layer>``; ``widgets.py`` and
``art.py`` ask for them). Screens never ask which look is on.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from pathlib import Path

import pygame

from ... import theme as t
from .. import gfx

FONTS = Path(__file__).resolve().parent.parent / "fonts"
NAMES = ("default", "cyber", "retro")
LABELS = {"default": "STANDARD", "cyber": "CYBER", "retro": "ARCADE"}
WIDTH, HEIGHT = 960, 720


@dataclass
class Layout:
    """Where the game goes in a window of ``window`` pixels."""
    window: tuple[int, int]
    scale: float                 # canvas pixels per game unit
    canvas: tuple[int, int]      # the canvas size in pixels
    dest: pygame.Rect            # where the canvas lands in the window
    zoom: float = 1.0            # window pixels per canvas pixel (the arcade CRT is 2x or 3x)

    @property
    def unit(self) -> float:
        """Window pixels per game unit (mouse positions divide by it)."""
        return self.scale * self.zoom


@dataclass
class Layer:
    """One picture to put in the window, back to front."""
    key: str                     # names a texture slot on the graphics card
    surface: pygame.Surface      # in its own pixels
    dest: pygame.Rect            # window pixels; stretched to fit
    smooth: bool = False         # stretch with a smooth filter (else hard pixels)
    blend: str = "alpha"         # "alpha", "add" or "opaque"
    static: bool = False         # the same picture every frame (uploaded once)


_fonts: dict = {}


def font_file(name: str, size: int) -> pygame.font.Font:
    """A bundled font at ``size`` pixels (``name`` without .ttf)."""
    key = (name, size)
    if key not in _fonts:
        path = FONTS / f"{name}.ttf"
        try:
            _fonts[key] = pygame.font.Font(str(path), size)
        except (OSError, FileNotFoundError, pygame.error):
            _fonts[key] = pygame.font.SysFont(t.FAMILY, size, bold=True)
    return _fonts[key]


def font_sys(family: str, size: int, bold: bool = False) -> pygame.font.Font:
    key = (family, size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.SysFont(family, size, bold=bold)
    return _fonts[key]


def forget_fonts() -> None:
    _fonts.clear()


class Skin:
    name = "default"
    tokens: dict = {}
    pixel = False                # pixel art: no smoothing anywhere
    tracking = 1.0               # how much of the screens' letter-spacing to keep

    # --- type ---------------------------------------------------------------------

    def font(self, size: int, bold: bool, role: str) -> gfx.Font:
        """The UI face at ``size`` game units, drawn at the current scale."""
        return gfx.Font(font_sys(t.FAMILY, max(1, round(size * gfx.SCALE)), bold), gfx.SCALE)

    # --- the window -------------------------------------------------------------------

    def layout(self, window: tuple[int, int]) -> Layout:
        """The biggest 4:3 picture that fits, centred, drawn at that size."""
        w, h = window
        s = min(w / WIDTH, h / HEIGHT)
        size = (max(1, round(WIDTH * s)), max(1, round(HEIGHT * s)))
        dest = pygame.Rect((w - size[0]) // 2, (h - size[1]) // 2, *size)
        return Layout(window, s, size, dest)

    def layers(self, app, layout: Layout, canvas: pygame.Surface, offset) -> list[Layer]:
        """The canvas, moved by screen shake, plus whatever this look puts around it."""
        out = self.frame(app, layout)
        u = layout.unit
        dest = layout.dest.move(round(offset[0] * u), round(offset[1] * u))
        out.append(Layer("canvas", canvas, dest, smooth=layout.zoom % 1 != 0, blend="opaque"))
        return out + self.over(app, layout)

    def frame(self, app, layout: Layout) -> list[Layer]:
        """Pictures behind the canvas (the console around the game)."""
        return []

    def over(self, app, layout: Layout) -> list[Layer]:
        """Pictures over the canvas (CRT glass)."""
        return []

    def post(self, app, canvas) -> None:
        """After the screens have drawn, before the change-of-screen veil (glitches)."""

    # --- moving between screens ---------------------------------------------------------

    def fade(self, canvas, x: float) -> None:
        """Draw the change of screen ``x`` of the way through (0..1; darkest at .5)."""
        veil = gfx.Surface((WIDTH, HEIGHT))
        veil.fill((6, 11, 15))
        veil.set_alpha(round(255 * (1 - abs(2 * x - 1))))
        canvas.blit(veil, (0, 0))


_current: Skin | None = None


def get(name: str) -> Skin:
    if name not in NAMES:
        name = "default"
    module = importlib.import_module(f".{name}", __name__)
    return module.SKIN


def current() -> Skin:
    global _current
    if _current is None:
        _current = get("default")
    return _current


def use(name: str) -> Skin:
    """Switch the look: colors, fonts and every cached picture."""
    global _current
    skin = get(name)
    _current = skin
    t.apply(skin.tokens)
    t.PICKER = skin.font
    gfx.use(gfx.SCALE, skin.name, skin.pixel)
    return skin


def hook(prefix: str, name: str):
    """The look's replacement for a widget or board layer, if it has one."""
    return getattr(current(), f"{prefix}_{name}", None)


# --- small helpers the looks share -----------------------------------------------------------


def lerp_color(a, b, k: float):
    a, b = pygame.Color(a), pygame.Color(b)
    return (round(a.r + (b.r - a.r) * k), round(a.g + (b.g - a.g) * k), round(a.b + (b.b - a.b) * k))


def ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def pulse(now: float, speed: float = 2.0) -> float:
    return .5 + .5 * math.sin(now * speed)
