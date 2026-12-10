"""Design tokens shared by the game screens: colors, type, spacing.

Look: a ship's chart room. Dark steel panels, brass for anything you can
press, the boards drawn as open sea (``battleship/art.py``). Type is
Bahnschrift, Windows' DIN face, which reads like instrument labels.

These are the standard look's values. The other looks (``battleship/game/
skins``) swap them with ``apply``; screens read ``theme.X`` when they draw, so
a swap shows on the next frame.

Contrast (WCAG AA, 4.5:1 for text): TEXT 15.7:1 on BG and 8.2:1 on SEA,
MUTED 8.7:1 on BG and 5.9:1 on SURFACE_HOVER, FAINT 5.7:1 on BG and 4.8:1
on SURFACE, ON_ACCENT 8.4:1 on ACCENT, WARN 7.1:1 on BG. Red pegs are only
2.1:1 against the sea, so they get a pale rim (graphics need 3:1).
"""

import pygame

from .game import gfx

# --- color ---------------------------------------------------------------------
BG = "#0f1a22"               # steel
SURFACE = "#1a2833"          # rows, inactive segments
SURFACE_HOVER = "#24384a"
BORDER = "#33495b"           # outlines of disabled rows, dividers
TEXT = "#eef2f4"
MUTED = "#a9b8c3"
FAINT = "#82959f"            # disabled text, coordinates
ACCENT = "#e3a33b"           # brass
ACCENT_HOVER = "#f0bb5e"
ON_ACCENT = "#1a1206"
WARN = "#f08a5d"
P2 = "#7cc4d8"               # player 2: sea glass, apart from player 1's brass
P2_DARK = "#173a47"
VEIL = (6, 12, 17)           # the dark wash over the sea behind menus
KEY = "#22323e"              # keycaps and empty bars
KEY_EDGE = "#3a5163"
EMBLEM_BG = "#0d171e"
LOGO, LOGO_SHADE = "#eef2f4", "#07121a"   # the title's letters and their drop shadow
ROW_ON = TEXT                # a focused menu row's words
SHADOW = "#05090c"           # drop shadows under words
SHADE = (5, 10, 14)          # veils over a screen (pause, the end of a match)
BAND = (10, 18, 24)          # banners across a screen
STRIP = "#080f14"            # the strip behind key hints over another screen
DEEP = "#081118"             # the VS screen's ground
TOOLTIP = "#0b141a"
GRID_LINE = "#3d7393"        # grid lines on the small menu pictures
SEA_INK = "#0b2233"          # dark ink on a bright wash
ON_ACCENT_DIM = "#5a3d0e"
GOOD = "#a9c48e"             # an optimal shot in the lab
GLINT = (255, 236, 190)      # light running along brass
SHELL, SHELL_TRAIL, SHELL_CORE = (255, 230, 170), (255, 210, 140), (255, 245, 220)
SPLASH, SPLASH_MID, SPLASH_DEEP = (200, 228, 240), (150, 196, 220), (120, 170, 200)
FIRE, EMBER, SMOKE, BLAST = (255, 190, 80), (216, 67, 47), (90, 96, 102), (255, 120, 70)
BURST = (255, 150, 70)       # the ring of a fresh hit
LEFT_TINT, RIGHT_TINT = (58, 42, 16), (16, 48, 60)        # the VS screen's two halves
LIP = "#b07a22"              # the pressed-metal edge under a brass button
FAMILY_RULES, FAMILY_PLANNER = "#d2b07a", "#86bdd0"        # badge rings by family
FAMILY_TABLE, FAMILY_NETWORK = "#a9c48e", "#bba1d6"

# the sea and what is on it
SEA = "#0f4c6e"
SEA_DARK = "#0b3a55"         # board frame
FOAM = (226, 240, 248)
HIT = "#d8432f"
HIT_RIM = "#ffd2c7"
PEG = "#eef3f6"              # white peg for a miss
HULL = "#8f9ca6"
HULL_SHADE = "#66737c"
DECK = "#b4bec5"
SCORCHED = "#4b5257"
HEAT = (228, 242, 250)       # foam wash for probabilities and Q*: brighter = better
INFO = (196, 178, 255)       # lavender wash for information gain

# older names the game screens import
PANEL = SURFACE
CELL = SEA

# --- type ------------------------------------------------------------------------
FAMILY = "bahnschrift,segoeuisemibold,segoeui,helveticaneue,arial"
HERO = 56                    # the game title on the title screen only
DISPLAY, TITLE, BODY, LABEL, CAPTION = 30, 19, 16, 14, 12

# --- spacing and shape -------------------------------------------------------------
S1, S2, S3, S4, S5, S6 = 4, 8, 12, 16, 24, 32
RADIUS_SM, RADIUS = 3, 5     # nearly square: instruments, not app cards
MARGIN = 40

DEFAULTS = {k: v for k, v in dict(globals()).items() if k.isupper()}
PICKER = None                # the look's font chooser: (size, bold, role) -> gfx.Font

_fonts = {}


def apply(tokens: dict) -> None:
    """Switch to another look's colors and shapes (the rest stay standard)."""
    globals().update(DEFAULTS)
    globals().update(tokens)
    _fonts.clear()


def reset() -> None:
    """Forget cached fonts. Screens call it on start: fonts die with pygame.quit()."""
    _fonts.clear()
    from .game import skins                 # the looks keep their own font files open
    skins.forget_fonts()


def rgb(color) -> tuple[int, int, int]:
    """Any color as (r, g, b), to add an alpha."""
    c = pygame.Color(color) if not isinstance(color, pygame.Color) else color
    return c.r, c.g, c.b


def font(size: int, bold: bool = False, role: str = "ui") -> gfx.Font:
    """A cached font ``size`` game units tall. ``role``: "ui", "mono" (figures and
    readouts) or "display" (big words); looks without one use the UI face."""
    if not pygame.font.get_init():
        pygame.font.init()
        reset()
    key = (size, bold, role, gfx.key())
    hit = _fonts.get(key)
    if hit is None:
        if len(_fonts) > 400:
            _fonts.clear()
        if PICKER is not None:
            hit = PICKER(size, bold, role)
        else:
            hit = gfx.Font(pygame.font.SysFont(FAMILY, max(1, round(size * gfx.SCALE)), bold=bold),
                           gfx.SCALE)
        _fonts[key] = hit
    return hit


def mono(size: int, bold: bool = False) -> gfx.Font:
    """Figures and readouts: a monospaced face where the look has one."""
    return font(size, bold, "mono")


def text(screen, words, position, color=None, size=None, bold=False, anchor="topleft",
         width=None, role: str = "ui"):
    """Draw ``words`` to fit ``width``: bold too wide drops to regular, then the end is
    cut with "…". Returns the drawn rect."""
    f = font(BODY if size is None else size, bold, role)
    if width is not None and bold and f.size(words)[0] > width:
        light = font(BODY if size is None else size, False, role)
        if light.size(words)[0] <= width:
            f = light
    if width is not None and f.size(words)[0] > width:
        while words and f.size(words + "…")[0] > width:
            words = words[:-1]
        words += "…"
    surface = f.render(words, True, TEXT if color is None else color)
    rect = surface.get_rect(**{anchor: position})
    screen.blit(surface, rect)
    return rect


def button(screen, rect, words, mouse=None, enabled=True, secondary=False):
    """A brass push button; ``secondary`` is an outlined one (Back)."""
    draw = gfx.draw
    if secondary:
        hover = mouse is not None and rect.collidepoint(mouse)
        draw.rect(screen, SURFACE_HOVER if hover else BG, rect, border_radius=RADIUS)
        draw.rect(screen, BORDER if not hover else MUTED, rect, width=1, border_radius=RADIUS)
        text(screen, words, rect.center, TEXT, BODY, True, "center")
        return
    if enabled:
        hover = mouse is not None and rect.collidepoint(mouse)
        draw.rect(screen, ACCENT_HOVER if hover else ACCENT, rect, border_radius=RADIUS)
        draw.line(screen, "#b07a22", (rect.x + 2, rect.bottom - 2),
                  (rect.right - 3, rect.bottom - 2), 2)        # pressed-metal lip
        color = ON_ACCENT
    else:
        draw.rect(screen, BORDER, rect, width=1, border_radius=RADIUS)
        color = FAINT
    text(screen, words, rect.center, color, BODY, True, "center")
