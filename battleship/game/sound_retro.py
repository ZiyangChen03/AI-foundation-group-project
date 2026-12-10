"""Sounds for the arcade look: a chip sound chip's voices.

Square and pulse waves, a triangle bass and stepped noise, every note with
a hard start and a short decay, the way 8-bit hardware played them. The
loops are built like the standard ones (``sound._wrap_add``), so they have no
seam.
"""

from __future__ import annotations

import numpy as np

from .sound import RATE, _note, _wrap_add


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(RATE * seconds)) / RATE


def _release(x: np.ndarray) -> np.ndarray:
    """A 3 ms fade at the end of a note: no click when it stops."""
    tail = min(len(x), int(RATE * .003))
    if tail:
        x[len(x) - tail:] *= np.linspace(1, 0, tail)
    return x


def _phase(f0: float, f1: float, seconds: float) -> np.ndarray:
    n = int(RATE * seconds)
    freq = np.linspace(f0, f1, max(1, n))
    return np.cumsum(freq) / RATE


def square(f0, f1, seconds, volume=.3, duty=.5, decay=8.0, steps=0) -> np.ndarray:
    """A square (or pulse) wave sliding from ``f0`` to ``f1``; ``steps`` quantizes
    the slide into notes, as a sound chip's arpeggios do."""
    if steps:
        n = int(RATE * seconds)
        idx = np.minimum(steps - 1, (np.arange(n) * steps) // max(1, n))
        freq = f0 * (f1 / f0) ** (idx / max(1, steps - 1))
        ph = np.cumsum(freq) / RATE
    else:
        ph = _phase(f0, f1, seconds)
    wave = np.where((ph % 1) < duty, 1.0, -1.0)
    tt = np.arange(len(wave)) / RATE
    return _release(volume * wave * np.exp(-decay * tt))


def triangle(freq, seconds, volume=.4, decay=3.0) -> np.ndarray:
    tt = _t(seconds)
    ph = (freq * tt) % 1
    wave = 4 * np.abs(ph - .5) - 1
    wave = np.round(wave * 7) / 7                       # 4-bit steps, like the real chip
    return _release(volume * wave * np.exp(-decay * tt))


def noise(seconds, volume=.4, decay=10.0, rate=8000, seed=1) -> np.ndarray:
    """Stepped noise: a new random level ``rate`` times a second."""
    n = int(RATE * seconds)
    rng = np.random.default_rng(seed)
    hold = max(1, RATE // rate)
    levels = rng.choice([-1.0, 1.0], size=n // hold + 1)
    wave = np.repeat(levels, hold)[:n]
    return volume * wave * np.exp(-decay * np.arange(n) / RATE)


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
        "move": square(880, 880, .04, .14, .25, 40),
        "select": square(523, 1046, .12, .18, .5, 10, steps=3),
        "back": square(784, 392, .1, .16, .5, 14, steps=2),
        "locked": square(110, 98, .16, .2, .5, 8),
        "whistle": square(1400, 380, .32, .07, .25, 1.5),
        "splash": _mix(noise(.35, .4, 9, 6000, 3), noise(.15, .2, 20, 12000, 4)),
        "boom": _mix(noise(.55, .55, 6, 2500, 5), square(140, 40, .45, .3, .5, 5)),
        "sunk": _mix(noise(.9, .55, 3.5, 1800, 6), square(392, 98, .7, .22, .5, 3, steps=6),
                     offsets=[0, .05]),
        "stamp": _mix(noise(.22, .5, 14, 3000, 9), square(110, 55, .2, .3, .5, 12)),
        "swoosh": noise(.3, .18, 6, 16000, 10),
        "win": _mix(*[square(_note(n), _note(n), .3, .16, .5, 5) for n in ("C5", "E5", "G5", "C6")],
                    square(_note("C6"), _note("C6"), .6, .14, .25, 3),
                    offsets=[0, .09, .18, .27, .36]),
        "lose": _mix(*[square(_note(n), _note(n), .32, .15, .5, 5) for n in ("G4", "F4", "E4", "C4")],
                     offsets=[0, .16, .32, .48]),
        "ping": _mix(square(1318, 1318, .4, .12, .125, 7), square(1318, 1318, .3, .04, .125, 9),
                     offsets=[0, .25]),
        "tick": square(2000, 2000, .02, .1, .5, 100),
        "rotate": square(440, 880, .07, .12, .25, 20, steps=2),
        "go": _mix(square(392, 392, .12, .16, .5, 10), square(784, 784, .3, .18, .5, 6), offsets=[0, .1]),
    })


def _calm() -> np.ndarray:
    """8 s at 120 bpm: a pulse-wave tune over a triangle bass and soft arpeggios."""
    beat = .5
    track = np.zeros(int(RATE * beat * 16))
    bass = ["A2", "A2", "F2", "F2", "C3", "C3", "G2", "G2"]
    for i, n in enumerate(bass):
        _wrap_add(track, triangle(_note(n), beat * 2, .32, 1.2), int(RATE * i * beat * 2))
    chords = [("A3", "C4", "E4"), ("F3", "A3", "C4"), ("C4", "E4", "G4"), ("G3", "B3", "D4")]
    for bar, chord in enumerate(chords):
        for k in range(16):                                  # fast arpeggio, quiet
            n = chord[k % 3]
            _wrap_add(track, square(_note(n), _note(n), beat / 4, .035, .25, 18),
                      int(RATE * (bar * beat * 4 + k * beat / 4)))
    tune = ["E5", None, "C5", "D5", "E5", None, "A4", None, "F5", "E5", "C5", None, "D5", None, "B4", None]
    for i, n in enumerate(tune):
        if n:
            _wrap_add(track, square(_note(n), _note(n), beat * .9, .07, .5, 3.5), int(RATE * i * beat))
    return track


def _battle() -> np.ndarray:
    """8 s at 150 bpm: a driving bass, noise drums and a short square riff."""
    beat = .4
    bars = 5
    track = np.zeros(int(RATE * beat * 4 * bars))
    roots = ["A2", "A2", "F2", "G2", "E2"]
    for bar, root in enumerate(roots):
        for k in range(8):
            octave = 2 if k % 2 else 1
            _wrap_add(track, triangle(_note(root) * octave, beat / 2, .34, 6),
                      int(RATE * (bar * beat * 4 + k * beat / 2)))
        for k in range(4):
            at = int(RATE * (bar * beat * 4 + k * beat))
            if k % 2 == 0:
                _wrap_add(track, square(160, 50, .12, .3, .5, 20), at)            # kick
            else:
                _wrap_add(track, noise(.12, .22, 22, 7000, bar * 4 + k), at)       # snare
            _wrap_add(track, noise(.03, .07, 80, 16000, k), at + int(RATE * beat / 2))
    riff = ["A4", "C5", "E5", "D5", "C5", "A4", "G4", "A4"]
    for bar in (1, 3):
        for k, n in enumerate(riff):
            _wrap_add(track, square(_note(n), _note(n), beat / 2, .06, .25, 7),
                      int(RATE * (bar * beat * 4 + k * beat / 2)))
    return track


def music() -> dict:
    out = {}
    for name, track in (("calm", _calm()), ("battle", _battle())):
        peak = float(np.max(np.abs(track))) or 1.0
        out[name] = track * (.72 / peak)
    return out
