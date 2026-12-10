"""Sound effects, synthesized at start-up: no audio files to ship.

Every effect is a few hundred milliseconds of 16-bit samples built from sine
tones and filtered noise. If the machine has no audio device, or the player
turns sound off, ``play`` does nothing.
"""

from __future__ import annotations

import math
import random
from array import array

import pygame

RATE = 22050


def _tone(freq0, freq1, seconds, volume=.5, decay=6.0, harmonics=(1.0,), attack=.004):
    """A sine sweep from ``freq0`` to ``freq1`` with an exponential fade."""
    n = int(RATE * seconds)
    out, phase = [], 0.0
    for i in range(n):
        t = i / RATE
        f = freq0 + (freq1 - freq0) * (i / n)
        phase += 2 * math.pi * f / RATE
        env = min(1.0, t / attack) * math.exp(-decay * t)
        out.append(volume * env * sum(a * math.sin(phase * (k + 1)) for k, a in enumerate(harmonics))
                   / sum(harmonics))
    return out


def _noise(seconds, volume=.5, decay=5.0, smooth=.0, seed=1, attack=.002):
    """White noise through a one-pole low-pass (``smooth`` near 1 = darker)."""
    rng = random.Random(seed)
    n = int(RATE * seconds)
    out, y = [], 0.0
    for i in range(n):
        t = i / RATE
        y = smooth * y + (1 - smooth) * rng.uniform(-1, 1)
        out.append(volume * min(1.0, t / attack) * math.exp(-decay * t) * y)
    return out


def _add(*tracks, offsets=None):
    offsets = offsets or [0.0] * len(tracks)
    n = max(int(o * RATE) + len(t) for t, o in zip(tracks, offsets))
    out = [0.0] * n
    for track, offset in zip(tracks, offsets):
        start = int(offset * RATE)
        for i, v in enumerate(track):
            out[start + i] += v
    return out


def _recipes():
    return {
        "move": _tone(1250, 1250, .045, .18, 60),
        "select": _add(_tone(660, 660, .07, .25, 25), _tone(990, 990, .12, .25, 18), offsets=[0, .06]),
        "back": _add(_tone(700, 700, .06, .22, 30), _tone(470, 470, .1, .22, 22), offsets=[0, .05]),
        "locked": _tone(180, 160, .12, .3, 14, (1, .5)),
        "whistle": _tone(1500, 520, .32, .10, 2.5),
        "splash": _add(_noise(.45, .55, 7, .55, 3), _noise(.2, .25, 18, .1, 4)),
        "boom": _add(_noise(.7, .9, 5.5, .86, 5), _tone(70, 38, .5, .6, 6)),
        "sunk": _add(_noise(1.1, .9, 3.2, .9, 6), _tone(55, 30, .9, .7, 3.5), _noise(.4, .5, 9, .6, 8),
                     offsets=[0, 0, .18]),
        "stamp": _add(_noise(.3, .8, 12, .7, 9), _tone(90, 45, .3, .8, 10)),
        "swoosh": _noise(.35, .3, 4, .35, 10, attack=.12),
        "win": _add(*[_tone(f, f, .5, .22, 4, (1, .35, .12)) for f in (523, 659, 784, 1047)],
                    offsets=[0, .11, .22, .33]),
        "lose": _add(*[_tone(f, f, .55, .22, 4, (1, .3)) for f in (392, 349, 311, 262)],
                     offsets=[0, .14, .28, .42]),
    }


class Sound:
    """The effects, ready to play. ``enabled=False`` keeps it silent; the
    samples are only synthesized the first time a sound plays."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self.ready = False
        self.failed = False
        self._building = None

    def warm(self) -> None:
        """Synthesize the samples in the background, so the first effect does not stall a frame."""
        if self.enabled and not self.ready and self._building is None:
            import threading
            self._building = threading.Thread(target=self._build, daemon=True)
            self._building.start()

    def _build(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(RATE, -16, 2, 512)
            freq, _size, channels = pygame.mixer.get_init()
            repeat = max(1, round(freq / RATE))       # the mixer may run at 44.1 kHz
            for name, samples in _recipes().items():
                data = array("h", (max(-32767, min(32767, int(v * 32767))) for v in samples
                                   for _ in range(repeat * channels)))
                self.sounds[name] = pygame.mixer.Sound(buffer=data.tobytes())
            self.ready = True
        except (pygame.error, OSError):        # no audio device: play silently
            self.sounds, self.failed = {}, True

    def play(self, name: str, volume: float = 1.0) -> None:
        if not self.enabled or self.failed:
            return
        if not self.ready:
            if self._building is None:
                self.warm()
            return                              # still synthesizing: skip this one
        if name in self.sounds:
            sound = self.sounds[name]
            sound.set_volume(volume)
            sound.play()
