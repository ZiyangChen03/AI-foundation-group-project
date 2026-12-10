"""The Q-network and the board encoding.

Input planes (one 10x10 image each): hit, miss, sunk, on-board (all ones, so
zero padding marks the edge), one plane per ship length 1..5 holding how many
ships of that length are still afloat, and, when ``use_density`` is set, the
normalized probability-density map. With ``use_parity`` a parity plane follows:
1 on the untried cells where (row + column) is a multiple of the shortest ship
still afloat (every untried cell if none is), the cells hunt-target with
parity hunts on (``HuntTargetAgent._hunt_cells``). Every ship covers at least
one of them, so only they need to be searched before the first hit.

The network is fully convolutional (the same 3x3 filters at every cell) with a
dueling split:

    Q(s, a) = V(s) + A(s, a) - mean over legal a of A(s, a)

V is the number of shots still needed, a quantity of the whole board, so it is
read from global pooling; A ranks cells and comes from the local filters.
With ``residual`` > 0 the agent adds ``residual * density`` to Q, and A's last
layer starts at zero, so an untrained agent plays like probability density.

Window options (report/dqn_proposal.tex):

* ``kernel=3`` (default): 3x3 convolutions, each widening the view by one cell
  on every side.
* ``kernel=2``: 2x2 convolutions that alternate direction. Odd layers pad right
  and bottom (they look right and down), even layers pad left and top, so the
  map keeps the board's size and an even number of layers sees a centred
  (layers + 1) x (layers + 1) area.
* ``blocks=True``: non-overlapping 2x2 blocks. One stride-2 2x2 convolution,
  ``layers - 1`` 1x1 convolutions on the block grid, nearest upsampling back to
  the board, then the input planes are concatenated and mixed by one 1x1
  convolution. Squares in one block share everything but their own input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..config import GameConfig
from .vec_env import HIT, MAX_LENGTH, MISS, SUNK, normalized_density


@dataclass(frozen=True)
class NetConfig:
    channels: int = 32
    layers: int = 4
    use_density: bool = False
    residual: float = 0.0       # weight c of the density added to Q (0 = off)
    use_parity: bool = False    # add the parity plane (see the module docstring)
    kernel: int = 3             # 3: 3x3 windows; 2: alternating 2x2 windows
    blocks: bool = False        # non-overlapping 2x2 blocks (ignores ``kernel``)

    def __post_init__(self):
        if self.kernel not in (2, 3):
            raise ValueError("kernel must be 2 or 3")
        if self.layers < 1:
            raise ValueError("layers must be at least 1")

    @property
    def needs_density(self) -> bool:
        return self.use_density or self.residual > 0

    @property
    def in_planes(self) -> int:
        return 4 + MAX_LENGTH + self.use_density + self.use_parity


class Blocks(nn.Module):
    """Non-overlapping 2x2 blocks, upsampled back to one feature map per square."""

    def __init__(self, net: NetConfig):
        super().__init__()
        layers = [nn.Conv2d(net.in_planes, net.channels, 2, stride=2), nn.ReLU()]
        for _ in range(net.layers - 1):
            layers += [nn.Conv2d(net.channels, net.channels, 1), nn.ReLU()]
        self.blocks = nn.Sequential(*layers)
        self.mix = nn.Sequential(nn.Conv2d(net.channels + net.in_planes, net.channels, 1),
                                 nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows, cols = x.shape[2:]
        h = self.blocks(F.pad(x, (0, cols % 2, 0, rows % 2)))   # odd sides: pad to even
        h = h.repeat_interleave(2, 2).repeat_interleave(2, 3)[:, :, :rows, :cols]
        return self.mix(torch.cat([h, x], 1))


def body(net: NetConfig) -> nn.Module:
    """The convolutional layers, mapping the input planes to ``channels`` per square."""
    if net.blocks:
        return Blocks(net)
    layers, width = [], net.in_planes
    for i in range(net.layers):
        if net.kernel == 3:
            layers.append(nn.Conv2d(width, net.channels, 3, padding=1))
        else:
            # (left, right, top, bottom): odd layers look right/down, even ones left/up
            pad = (0, 1, 0, 1) if i % 2 == 0 else (1, 0, 1, 0)
            layers += [nn.ZeroPad2d(pad), nn.Conv2d(width, net.channels, 2)]
        layers.append(nn.ReLU())
        width = net.channels
    return nn.Sequential(*layers)


class QNet(nn.Module):
    def __init__(self, net: NetConfig):
        super().__init__()
        self.net = net
        width = net.channels
        self.body = body(net)
        self.advantage = nn.Conv2d(width, 1, 1)
        self.value = nn.Sequential(nn.Linear(2 * width, 64), nn.ReLU(), nn.Linear(64, 1))
        if net.residual > 0:
            nn.init.zeros_(self.advantage.weight)
            nn.init.zeros_(self.advantage.bias)

    def forward(self, x: torch.Tensor, legal: torch.Tensor,
                dens: torch.Tensor | None = None) -> torch.Tensor:
        """Q for every cell; illegal cells are -inf."""
        h = self.body(x)
        a = self.advantage(h).flatten(1)
        v = self.value(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1))
        legal_f = legal.float()
        a_mean = (a * legal_f).sum(1, keepdim=True) / legal_f.sum(1, keepdim=True).clamp(min=1)
        q = v + a - a_mean
        if self.net.residual > 0:
            q = q + self.net.residual * dens
        return q.masked_fill(~legal, float("-inf"))


def parity_map(board: torch.Tensor, remaining: torch.Tensor, config: GameConfig) -> torch.Tensor:
    """1 on the untried cells with (row + col) a multiple of the shortest ship
    afloat, or on every untried cell when none qualifies; 0 elsewhere."""
    size, device = config.size, board.device
    lengths = torch.arange(1, MAX_LENGTH + 1, device=device)
    afloat = remaining.to(device) > 0
    spacing = torch.where(afloat, lengths, MAX_LENGTH + 1).amin(1).clamp(max=MAX_LENGTH)
    cells = torch.arange(config.num_cells, device=device)
    diagonal = cells // size + cells % size
    untried = board == 0
    on = untried & (diagonal[None, :] % spacing[:, None] == 0)
    on |= untried & ~on.any(1, keepdim=True)        # fall back to every untried cell
    return on.float()


def encode(board: torch.Tensor, remaining: torch.Tensor, config: GameConfig,
           dens: torch.Tensor | None = None, parity: bool = False) -> torch.Tensor:
    """Input planes for a batch of boards (``board``: n x cells int codes)."""
    n, size = board.shape[0], config.size
    grid = board.view(n, 1, size, size)
    planes = [grid == HIT, grid == MISS, grid == SUNK, torch.ones_like(grid, dtype=torch.bool)]
    planes = [p.float() for p in planes]
    planes.append(remaining.float().view(n, MAX_LENGTH, 1, 1).expand(n, MAX_LENGTH, size, size))
    if dens is not None:
        planes.append(dens.view(n, 1, size, size))
    if parity:
        planes.append(parity_map(board, remaining, config).view(n, 1, size, size))
    return torch.cat(planes, 1)


def features(board, remaining, config: GameConfig, net: NetConfig, device="cpu"):
    """(input planes, legal mask, density or None), all on ``device``."""
    dens = normalized_density(board, remaining, config) if net.needs_density else None
    x = encode(board, remaining, config, dens if net.use_density else None, net.use_parity)
    legal = board == 0
    dens = None if dens is None else dens.to(device)
    return x.to(device), legal.to(device), dens


def save(path, model: QNet, config: GameConfig, info: dict | None = None) -> None:
    torch.save({"net": asdict(model.net), "state_dict": model.state_dict(),
                "config": {"size": config.size, "fleet": list(config.fleet),
                           "reveal_sunk_cells": config.reveal_sunk_cells},
                "info": info or {}}, path)


def load(path, device="cpu") -> tuple[QNet, GameConfig, dict]:
    data = torch.load(path, map_location=device, weights_only=True)
    model = QNet(NetConfig(**data["net"])).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()
    c = data["config"]
    return model, GameConfig(c["size"], tuple(c["fleet"]), c["reveal_sunk_cells"]), data["info"]
