"""Inside the network: every layer of a DQN on the current board (the S key).

``trace(model, obs)`` runs one forward pass and keeps what each layer outputs:

    Input       the planes ``encode`` builds (hit, miss, sunk, on-board, ships
                afloat per length, and the density / parity maps if used)
    Conv k      the 32 feature maps after each convolution and its ReLU
    Head        A, one advantage per square, and V, one number for the board

with Q = V + A - mean of A over untried squares (+ c * density for the residual
network). These are activations: they change with every shot. The weights that
produce them are fixed after training; the view gives each layer's shape and
weight count.

``NetworkView`` draws a trace with pygame: one column per layer, one small
heat map per channel (brighter = larger), and below it the numbers of the map
under the mouse (or the one last clicked; A by default).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pygame
import torch
import torch.nn.functional as F
from torch import nn

from .. import theme as t
from ..game import gfx
from ..config import label
from . import model as qmodel
from .vec_env import MAX_LENGTH, board_codes, remaining_counts


@dataclass
class Stage:
    title: str                    # column heading, e.g. "Conv 2"
    detail: str                   # shape and weights, e.g. "3x3, 32 -> 32, 9,248 weights"
    maps: torch.Tensor            # channels x rows x cols
    names: list[str] = field(default_factory=list)   # one per channel, if they have names


@dataclass
class Trace:
    stages: list[Stage]           # Input, every hidden layer, then A (one map)
    value: float                  # V(s)
    advantage: torch.Tensor       # rows x cols
    q: torch.Tensor               # rows x cols, -inf on fired squares
    a_mean: float                 # mean of A over untried squares
    residual: float               # c of the residual network (0 if none)
    head_weights: int             # weights of the A and V heads


def plane_names(net: qmodel.NetConfig) -> list[str]:
    names = ["hit", "miss", "sunk", "on board"]
    names += [f"ships of length {n} afloat" for n in range(1, MAX_LENGTH + 1)]
    if net.use_density:
        names.append("probability density")
    if net.use_parity:
        names.append("parity squares")
    return names


def _weights(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _conv_detail(conv: nn.Conv2d) -> str:
    k = conv.kernel_size[0]
    stride = f", stride {conv.stride[0]}" if conv.stride[0] > 1 else ""
    return (f"{k}x{k}{stride}, {conv.in_channels} -> {conv.out_channels}, "
            f"{_weights(conv):,} weights")


def _run(layers: nn.Sequential, h: torch.Tensor, stages: list[Stage], title: str,
         first: int = 1) -> tuple[torch.Tensor, int]:
    """Run ``layers`` and record the output of every ReLU, named after the
    convolution before it."""
    conv, n = None, first
    for layer in layers:
        h = layer(h)
        if isinstance(layer, nn.Conv2d):
            conv = layer
        elif isinstance(layer, nn.ReLU):
            stages.append(Stage(f"{title} {n}", _conv_detail(conv), h[0].clone()))
            n += 1
    return h, n


@torch.no_grad()
def trace(model: qmodel.QNet, obs) -> Trace:
    """One forward pass on the board ``obs``, keeping every layer's output."""
    net = model.net
    board, remaining = board_codes(obs)[None], remaining_counts(obs)[None]
    x, legal, dens = qmodel.features(board, remaining, obs.config, net)
    stages = [Stage("Input", f"{x.shape[1]} planes", x[0].clone(), plane_names(net))]
    body = model.body
    if isinstance(body, qmodel.Blocks):
        rows, cols = x.shape[2:]
        h, _ = _run(body.blocks, F.pad(x, (0, cols % 2, 0, rows % 2)), stages, "Block")
        stages[1].title = "Blocks"                   # the stride-2 layer
        for i, s in enumerate(stages[2:], start=1):
            s.title = f"1x1 {i}"
        h = h.repeat_interleave(2, 2).repeat_interleave(2, 3)[:, :, :rows, :cols]
        h = body.mix(torch.cat([h, x], 1))
        stages.append(Stage("Mix", _conv_detail(body.mix[0]) + " (blocks + input)", h[0].clone()))
    else:
        h, _ = _run(body, x, stages, "Conv")
    a = model.advantage(h).flatten(1)
    v = model.value(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1))
    legal_f = legal.float()
    a_mean = (a * legal_f).sum(1) / legal_f.sum(1).clamp(min=1)
    q = model(x, legal, dens)[0]
    size = obs.config.size
    advantage = a[0].view(size, size)
    stages.append(Stage("A", f"1x1, {model.advantage.in_channels} -> 1", advantage[None].clone(),
                        ["advantage A"]))
    return Trace(stages, float(v[0, 0]), advantage, q.view(size, size), float(a_mean[0]),
                 net.residual, _weights(model.advantage) + _weights(model.value))


# --- drawing ---------------------------------------------------------------------

DARK = pygame.Color(t.SEA_DARK)
BRIGHT = pygame.Color(*t.HEAT)
NEGATIVE = pygame.Color(t.HIT)


def _colour(value: float, low: float, high: float) -> pygame.Color:
    """Dark at ``low`` (or zero), foam at ``high``; negative values, which only
    the input and A can have, run toward red."""
    if value < 0 and low < 0:
        return DARK.lerp(NEGATIVE, min(1.0, value / low))
    top = high if high > 0 else 1.0
    return DARK.lerp(BRIGHT, max(0.0, min(1.0, value / top)))


class NetworkView:
    """Lays out and draws one ``Trace`` inside ``area`` (a pygame.Rect)."""

    TOP = 150                 # first row of tiles
    DETAIL_TOP = 418          # the numbers of the selected map
    DETAIL_SIZE = 204         # its width and height in pixels

    def __init__(self, trace: Trace, config, area: pygame.Rect, target: int | None):
        self.trace, self.config, self.area, self.target = trace, config, area, target
        self.tiles: list[tuple[pygame.Rect, int, int]] = []     # rect, stage, channel
        self._layout()
        self._surfaces = [self._render_tile(s, c) for _, s, c in self.tiles]

    # layout: one column per stage; 32 channels in 4 columns of 8, inputs in 3 x 3
    def _layout(self) -> None:
        stages = self.trace.stages
        column = min(140, (self.area.width - 8 * (len(stages) - 1)) // len(stages))
        self.columns = []
        for i, stage in enumerate(stages):
            x = self.area.x + i * (column + 8)
            n = stage.maps.shape[0]
            per_row = 1 if n == 1 else 3 if n <= 12 else 4
            rows = -(-n // per_row)
            gap = 3
            tile = min((column - gap * (per_row - 1)) // per_row,
                       (250 - gap * (rows - 1)) // rows)
            self.columns.append((x, column))
            for c in range(n):
                r, k = divmod(c, per_row)
                self.tiles.append((pygame.Rect(x + k * (tile + gap), self.TOP + r * (tile + gap),
                                               tile, tile), i, c))

    def _range(self, stage: int, channel: int) -> tuple[float, float]:
        maps = self.trace.stages[stage].maps
        if stage == 0:                       # inputs: each plane on its own scale
            m = maps[channel]
            return float(m.min()), float(m.max())
        return float(maps.min()), float(maps.max())    # a layer: one scale for all channels

    def _render_tile(self, stage: int, channel: int) -> pygame.Surface:
        m = self.trace.stages[stage].maps[channel]
        low, high = self._range(stage, channel)
        rows, cols = m.shape
        small = pygame.Surface((cols, rows))
        for r in range(rows):
            for c in range(cols):
                small.set_at((c, r), _colour(float(m[r, c]), low, high))
        return small

    def at(self, pos) -> tuple[int, int] | None:
        """(stage, channel) of the tile at ``pos``, if any."""
        for rect, s, c in self.tiles:
            if rect.collidepoint(pos):
                return s, c
        return None

    def draw(self, screen, selected: tuple[int, int] | None, hover: tuple[int, int] | None) -> None:
        shown = hover or selected or (len(self.trace.stages) - 1, 0)
        for i, (stage, (x, width)) in enumerate(zip(self.trace.stages, self.columns)):
            t.text(screen, stage.title, (x, self.TOP - 52), t.TEXT, t.LABEL, True, width=width)
            shape, _, weights = stage.detail.rpartition(", ")
            for k, words in enumerate((shape, weights) if shape else (stage.detail,)):
                t.text(screen, words, (x, self.TOP - 32 + 14 * k), t.FAINT, t.CAPTION - 1,
                       width=width)
        for (rect, s, c), surface in zip(self.tiles, self._surfaces):
            _blit_tile(screen, surface, rect)
            if (s, c) == shown:
                gfx.draw.rect(screen, t.ACCENT, rect.inflate(4, 4), width=2)
        self._draw_value(screen)
        self._draw_detail(screen, *shown)

    def _draw_value(self, screen) -> None:
        x, width = self.columns[-1]
        tr = self.trace
        y = self.TOP + width + 14
        t.text(screen, "V (whole board)", (x, y), t.TEXT, t.LABEL, True, width=width)
        t.text(screen, f"{tr.value:.2f}", (x, y + 20), t.ACCENT, t.BODY + 3, True)
        t.text(screen, f"pool -> 64 -> 1", (x, y + 46), t.FAINT, t.CAPTION - 2, width=width)
        t.text(screen, f"heads: {tr.head_weights:,} weights", (x, y + 62), t.FAINT,
               t.CAPTION - 2, width=width)

    def _draw_detail(self, screen, stage: int, channel: int) -> None:
        st = self.trace.stages[stage]
        m = st.maps[channel]
        rows, cols = m.shape
        box = self.DETAIL_SIZE
        cell = box // max(rows, cols)
        x0, y0 = self.area.x, self.DETAIL_TOP
        low, high = self._range(stage, channel)
        small = cols <= 6
        digits = 2 if small else 1
        size = t.LABEL if small else 10
        for r in range(rows):
            for c in range(cols):
                rect = pygame.Rect(x0 + c * cell, y0 + r * cell, cell - 1, cell - 1)
                value = float(m[r, c])
                colour = _colour(value, low, high)
                gfx.draw.rect(screen, colour, rect)
                ink = "#0b2233" if colour.r > 150 else t.TEXT
                t.text(screen, f"{value:.{digits}f}", rect.center, ink, size, False, "center")
        on_board = rows == self.config.size
        if on_board and self.target is not None and stage > 0:
            r, c = divmod(self.target, self.config.size)
            gfx.draw.rect(screen, t.ACCENT, pygame.Rect(x0 + c * cell - 1, y0 + r * cell - 1,
                                                           cell + 1, cell + 1), width=2)
        self._draw_notes(screen, st, stage, channel, x0 + box + 24, y0)

    def _draw_notes(self, screen, st: Stage, stage: int, channel: int, x: int, y: int) -> None:
        """Left: the selected map and the next shot's sum. Right: what Q, V, A
        and mean A mean, with this board's numbers."""
        tr = self.trace
        m = st.maps[channel]
        name = st.names[channel] if st.names else f"channel {channel + 1} of {st.maps.shape[0]}"
        split = x + (self.area.right - x) * 46 // 100
        width = split - x - 16
        lines = [(f"{st.title}: {name}", t.TEXT, True),
                 (st.detail, t.MUTED, False)]
        if stage == 0:
            lines.append(("The board as the network sees it", t.MUTED, False))
        elif st.title == "A":
            lines.append(("One advantage per square", t.MUTED, False))
        else:
            active = int((m > 0).sum())
            lines.append((f"{active} of {m.numel()} squares > 0, largest {float(m.max()):.2f}",
                          t.MUTED, False))
            if active == 0:
                lines.append(("All zero: pattern absent here", t.FAINT, False))
        lines.append(("", t.MUTED, False))
        if self.target is not None:
            r, c = divmod(self.target, self.config.size)
            a, q = float(tr.advantage[r, c]), float(tr.q[r, c])
            res = f" + {tr.residual:g} x density" if tr.residual else ""
            lines += [(f"Next shot {label(self.target, self.config)} (ringed)", t.ACCENT, True),
                      (f"Q = V + A - mean A{res}", t.TEXT, False),
                      (f"= {tr.value:.2f} {'+' if a >= 0 else '-'} {abs(a):.2f} "
                       f"{'-' if tr.a_mean >= 0 else '+'} {abs(tr.a_mean):.2f}"
                       + (" + ..." if res else "") + f" = {q:.2f}", t.TEXT, False)]
        for i, (words, colour, bold) in enumerate(lines):
            t.text(screen, words, (x, y + 21 * i), colour, t.LABEL, bold, width=width)
        self._draw_glossary(screen, split, y, self.area.right - split)

    def _draw_glossary(self, screen, x: int, y: int, width: int) -> None:
        """Q, V, A and mean A in words, with the numbers of the next shot."""
        tr = self.trace
        untried = int(torch.isfinite(tr.q).sum())
        gfx.draw.line(screen, t.BORDER, (x - 10, y), (x - 10, y + self.DETAIL_SIZE))
        t.text(screen, "What the numbers mean", (x, y), t.TEXT, t.LABEL, True, width=width)
        if self.target is None:
            entries = [("Q", "minus the shots still needed if the agent fires at a square now. "
                             "It fires at the highest Q.")]
        else:
            r, c = divmod(self.target, self.config.size)
            a, q = float(tr.advantage[r, c]), float(tr.q[r, c])
            square = label(self.target, self.config)
            entries = [
                ("V", f"{tr.value:.2f}: the whole board's value. The network expects about "
                      f"{-tr.value:.1f} more shots here, whichever square it picks."),
                ("A", f"{a:+.2f} at {square}: how much better or worse this square is "
                      "than the others."),
                ("mean A", f"{tr.a_mean:.2f}: the average A over the {untried} untried squares. "
                           "Subtracting it keeps V equal to the average Q."),
                ("Q", f"{q:.2f} at {square}: about {-q:.1f} shots left if it fires there. "
                      "Every square gets a Q; the highest is fired."),
            ]
        line = 16
        row = y + 24
        f = t.font(t.CAPTION)
        for key, words in entries:
            t.text(screen, key, (x, row), t.ACCENT, t.CAPTION, True)
            indent = 58
            for part in _wrap(words, f, width - indent):
                t.text(screen, part, (x + indent, row), t.MUTED, t.CAPTION)
                row += line
            row += 4


def _blit_tile(screen, small: pygame.Surface, rect: pygame.Rect) -> None:
    """One feature map, one hard-edged block per square. The game canvas may be a
    ``gfx.Surface`` drawn at the screen's own resolution, so the map is enlarged to
    screen pixels here; a plain blit would smooth it into a blur."""
    s = gfx.scale_of(screen)
    big = pygame.transform.scale(small, (max(1, gfx.px(rect.w, s)), max(1, gfx.px(rect.h, s))))
    screen.blit(gfx.wrap(big, s), rect.topleft)


def _wrap(words: str, font: pygame.font.Font, width: int) -> list[str]:
    """Split ``words`` into lines no wider than ``width`` pixels."""
    lines, current = [], ""
    for word in words.split():
        trial = f"{current} {word}".strip()
        if current and font.size(trial)[0] > width:
            lines.append(current)
            current = word
        else:
            current = trial
    return lines + ([current] if current else [])
