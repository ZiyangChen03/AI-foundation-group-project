"""Sounds for the cyber look: dark synths and digital zaps.

Detuned saw waves through a sweeping low-pass, FM blips for the interface,
crushed noise for impacts.
"""

from __future__ import annotations

import numpy as np

from .sound import RATE, _note


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(RATE * seconds)) / RATE


def _lowpass(x: np.ndarray, cutoff) -> np.ndarray:
    """A one-pole low-pass; ``cutoff`` (Hz) may change over time (an array)."""
    cutoff = np.broadcast_to(np.asarray(cutoff, dtype=float), x.shape)
    a = 1 - np.exp(-2 * np.pi * cutoff / RATE)
    out = np.empty_like(x)
    y = 0.0
    for i in range(len(x)):
        y += a[i] * (x[i] - y)
        out[i] = y
    return out


def saw(freq, seconds, volume=.3, decay=3.0, detune=.006, cutoff=(4000, 600), attack=.004):
    tt = _t(seconds)
    wave = np.zeros_like(tt)
    for d in (-detune, 0, detune):
        wave += 2 * ((freq * (1 + d) * tt) % 1) - 1
    wave /= 3
    sweep = np.geomspace(cutoff[0], cutoff[1], len(tt)) if len(tt) else tt
    env = np.minimum(1, tt / attack) * np.exp(-decay * tt)
    return volume * env * _lowpass(wave, sweep)


def fm(f0, f1, seconds, volume=.25, ratio=2.0, index=3.0, decay=10.0):
    """A frequency-modulated blip sliding from ``f0`` to ``f1``."""
    tt = _t(seconds)
    freq = np.linspace(f0, f1, len(tt))
    ph = np.cumsum(freq) / RATE
    mod = index * np.exp(-decay * .5 * tt) * np.sin(2 * np.pi * ratio * ph)
    return volume * np.sin(2 * np.pi * ph + mod) * np.exp(-decay * tt) * np.minimum(1, tt / .002)


def crushed(seconds, volume=.4, decay=8.0, bits=4, hold=6, seed=1):
    """Noise with fewer levels and held samples: a digital crunch."""
    n = int(RATE * seconds)
    rng = np.random.default_rng(seed)
    x = np.repeat(rng.uniform(-1, 1, n // hold + 1), hold)[:n]
    q = 2 ** bits
    x = np.round(x * q) / q
    return volume * x * np.exp(-decay * np.arange(n) / RATE)


def kick(volume=.6):
    tt = _t(.35)
    freq = 45 + 120 * np.exp(-30 * tt)
    return volume * np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.exp(-7 * tt)


def _mix(*parts, offsets=None) -> np.ndarray:
    offsets = offsets or [0.0] * len(parts)
    n = max(int(o * RATE) + len(p) for p, o in zip(parts, offsets))
    out = np.zeros(n)
    for p, o in zip(parts, offsets):
        s = int(o * RATE)
        out[s:s + len(p)] += p
    return out


def _limit(effects: dict) -> dict:
    """Keep every effect under full scale, with a few milliseconds of fade at the end."""
    out = {}
    for k, v in effects.items():
        v = np.asarray(v, dtype=float).copy()
        tail = min(len(v), int(RATE * .004))
        v[len(v) - tail:] *= np.linspace(1, 0, tail)
        peak = float(np.max(np.abs(v))) or 1.0
        out[k] = v * (.9 / peak) if peak > .9 else v
    return out


def recipes() -> dict:
    return _limit({
        "move": fm(1800, 1700, .035, .12, 3, 1.5, 70),
        "select": _mix(fm(880, 880, .08, .18, 2, 2, 25), fm(1320, 1760, .12, .16, 2, 2, 18), offsets=[0, .05]),
        "back": _mix(fm(1200, 800, .07, .16, 2, 2, 30), fm(700, 500, .1, .14, 2, 2, 22), offsets=[0, .04]),
        "locked": _mix(saw(73, .18, .3, 10, cutoff=(900, 300)), crushed(.08, .12, 30, 3, 12, 2)),
        "whistle": fm(2400, 300, .32, .09, 1.5, 4, 2),
        "splash": _mix(crushed(.35, .35, 9, 5, 3, 3), fm(600, 200, .2, .12, 3, 5, 12)),
        "boom": _mix(kick(.7), crushed(.6, .55, 6, 4, 9, 5), saw(55, .5, .3, 5, cutoff=(1500, 100))),
        "sunk": _mix(kick(.7), crushed(1.0, .5, 3.5, 3, 14, 6), saw(41, .9, .35, 3, cutoff=(2500, 80)),
                     fm(900, 90, .7, .15, 1.5, 6, 4), offsets=[0, 0, 0, .1]),
        "stamp": _mix(kick(.6), crushed(.2, .4, 15, 3, 8, 9)),
        "swoosh": _mix(crushed(.3, .14, 5, 6, 2, 10), fm(200, 2200, .3, .06, 1, 1, 6)),
        "win": _mix(*[saw(_note(n), .6, .16, 3, cutoff=(5000, 1500)) for n in ("A4", "C5", "E5", "A5")],
                    offsets=[0, .1, .2, .3]),
        "lose": _mix(*[saw(_note(n), .6, .16, 3, cutoff=(2500, 400)) for n in ("E4", "D4", "C4", "A3")],
                     offsets=[0, .15, .3, .45]),
        "ping": _mix(fm(1760, 1760, .8, .14, 3.5, 1.2, 4.5), fm(1760, 1760, .5, .05, 3.5, 1.2, 6),
                     offsets=[0, .3]),
        "tick": fm(3000, 2600, .02, .1, 2, 1, 120),
        "rotate": _mix(crushed(.06, .2, 40, 4, 4, 11), fm(500, 900, .07, .12, 2, 2, 30)),
        "go": _mix(fm(440, 440, .15, .16, 2, 2, 10), saw(_note("A4"), .45, .18, 4, cutoff=(6000, 1200)),
                   offsets=[0, .1]),
    })
