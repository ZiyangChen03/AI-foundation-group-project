"""Design tokens shared by the game screens: colors, type, spacing.

Look: a ship's chart room. Dark steel panels, brass for anything you can
press, the boards drawn as open sea (``battleship/art.py``). Type is
Bahnschrift, Windows' DIN face, which reads like instrument labels.

Contrast (WCAG AA, 4.5:1 for text): TEXT 15.7:1 on BG and 8.2:1 on SEA,
MUTED 8.7:1 on BG and 5.9:1 on SURFACE_HOVER, FAINT 5.7:1 on BG and 4.8:1
on SURFACE, ON_ACCENT 8.4:1 on ACCENT, WARN 7.1:1 on BG. Red pegs are only
2.1:1 against the sea, so they get a pale rim (graphics need 3:1).
"""

import pygame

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

_fonts = {}


def reset() -> None:
    """Forget cached fonts. Screens call it on start: fonts die with pygame.quit()."""
    _fonts.clear()


def font(size: int, bold: bool = False) -> pygame.font.Font:
    """A cached system font."""
    if not pygame.font.get_init():
        pygame.font.init()
        _fonts.clear()
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.SysFont(FAMILY, size, bold=bold)
    return _fonts[key]


def text(screen, words, position, color=TEXT, size=BODY, bold=False, anchor="topleft",
         width=None):
    """Draw ``words``; cut with "…" to fit ``width``. Returns the drawn rect."""
    f = font(size, bold)
    if width is not None and f.size(words)[0] > width:
        while words and f.size(words + "…")[0] > width:
            words = words[:-1]
        words += "…"
    surface = f.render(words, True, color)
    rect = surface.get_rect(**{anchor: position})
    screen.blit(surface, rect)
    return rect


def button(screen, rect, words, mouse=None, enabled=True, secondary=False):
    """A brass push button; ``secondary`` is an outlined one (Back)."""
    if secondary:
        hover = mouse is not None and rect.collidepoint(mouse)
        pygame.draw.rect(screen, SURFACE_HOVER if hover else BG, rect, border_radius=RADIUS)
        pygame.draw.rect(screen, BORDER if not hover else MUTED, rect, width=1, border_radius=RADIUS)
        text(screen, words, rect.center, TEXT, BODY, True, "center")
        return
    if enabled:
        hover = mouse is not None and rect.collidepoint(mouse)
        pygame.draw.rect(screen, ACCENT_HOVER if hover else ACCENT, rect, border_radius=RADIUS)
        pygame.draw.line(screen, "#b07a22", (rect.x + 2, rect.bottom - 2),
                         (rect.right - 3, rect.bottom - 2), 2)        # pressed-metal lip
        color = ON_ACCENT
    else:
        pygame.draw.rect(screen, BORDER, rect, width=1, border_radius=RADIUS)
        color = FAINT
    text(screen, words, rect.center, color, BODY, True, "center")
