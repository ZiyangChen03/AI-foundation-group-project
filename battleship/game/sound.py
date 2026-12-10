"""Sound effects and music, synthesized at start-up: no audio files to ship.

Every effect is a few hundred milliseconds of 16-bit samples built from sine
tones and filtered noise. The two music loops (a calm one for the menus, a
tense one for battle) are built the same way with numpy. If the machine has
no audio device, or the player turns sound off, ``play`` does nothing.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pygame

RATE = 22050
MUSIC_VOLUME = .32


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
        "ping": _add(_tone(1320, 1310, .9, .16, 4.5, (1, .2)), _tone(1320, 1310, .6, .05, 6),
                     offsets=[0, .32]),                              # sonar, with an echo
        "tick": _tone(2100, 1900, .02, .12, 120),
        "rotate": _add(_noise(.08, .25, 30, .4, 11), _tone(520, 760, .07, .14, 30)),
        "go": _add(_tone(392, 392, .18, .16, 10, (1, .4, .2)), _tone(587, 587, .4, .2, 5, (1, .4, .2)),
                   offsets=[0, .12]),
    }


# --- music ----------------------------------------------------------------------------

def _note(name: str) -> float:
    """'A2' -> 110.0 Hz."""
    steps = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}
    return 440.0 * 2 ** ((steps[name[0]] + 12 * (int(name[-1]) - 4)) / 12)


def _wrap_add(track, sound, at: int) -> None:
    """Add ``sound`` into the loop starting at sample ``at``; what runs past the
    end comes round to the start, so the loop has no seam."""
    idx = (at + np.arange(len(sound))) % len(track)
    np.add.at(track, idx, sound)


def _pad(freqs, seconds: float, volume: float) -> np.ndarray:
    """A soft chord: detuned sines that swell in and out (raised cosine)."""
    n = int(RATE * seconds)
    tt = np.arange(n) / RATE
    env = np.sin(np.pi * np.arange(n) / n) ** 2
    out = np.zeros(n)
    for f in freqs:
        for detune in (-.0025, .0025):
            out += np.sin(2 * np.pi * f * (1 + detune) * tt) + .18 * np.sin(4 * np.pi * f * tt)
    return volume * env * out / (2.36 * len(freqs))


def _pluck(freq: float, seconds: float, volume: float, decay: float) -> np.ndarray:
    tt = np.arange(int(RATE * seconds)) / RATE
    wave = np.sin(2 * np.pi * freq * tt) + .45 * np.sin(4 * np.pi * freq * tt) \
        + .2 * np.sin(6 * np.pi * freq * tt)
    return volume * np.minimum(1, tt / .005) * np.exp(-decay * tt) * wave / 1.65


def _calm() -> np.ndarray:
    """16 s: four slow chords under a sonar ping every other bar."""
    bar = 4.0
    track = np.zeros(int(RATE * bar * 4))
    chords = (("A2", "E3", "A3", "C4"), ("F2", "C3", "E3", "A3"),
              ("C3", "G3", "C4", "E4"), ("G2", "D3", "G3", "B3"))
    for i, chord in enumerate(chords):          # each swell overlaps the next by half a bar
        _wrap_add(track, _pad([_note(n) for n in chord], bar * 1.5, .5), int(RATE * (i * bar - bar * .25)))
    tt = np.arange(int(RATE * 2.5)) / RATE
    ping = np.sin(2 * np.pi * 1318.5 * tt) * np.exp(-3.2 * tt) * np.minimum(1, tt / .004)
    for start in (0.5, 8.5):
        _wrap_add(track, .07 * ping, int(RATE * start))
        _wrap_add(track, .025 * ping, int(RATE * (start + .45)))
    return track


def _battle() -> np.ndarray:
    """8 s at 120 beats a minute: a low pulse on the eighths, a quiet tick on
    the off-beats and a drone that turns over every two bars."""
    beat = .5
    track = np.zeros(int(RATE * beat * 16))
    roots = ("A1", "A1", "F1", "G1")
    for i in range(32):                                   # eighth notes
        root = _note(roots[i // 8])
        accent = .5 if i % 4 == 0 else .3
        _wrap_add(track, _pluck(root, .3, accent, 14), int(RATE * i * beat / 2))
        if i % 2:
            rng = np.random.default_rng(i)
            hiss = rng.uniform(-1, 1, int(RATE * .04)) * np.exp(-90 * np.arange(int(RATE * .04)) / RATE)
            _wrap_add(track, .05 * hiss, int(RATE * i * beat / 2))
    for i, chord in enumerate((("A2", "E3", "C4"), ("F2", "C3", "A3"), ("G2", "D3", "B3"), ("E2", "B2", "G#3"))):
        notes = [_note(n.replace("#", "")) * (2 ** (1 / 12) if "#" in n else 1) for n in chord]
        _wrap_add(track, _pad(notes, beat * 6, .35), int(RATE * (i * beat * 4 - beat)))
    return track


def _music():
    out = {}
    for name, track in (("calm", _calm()), ("battle", _battle())):
        peak = float(np.max(np.abs(track))) or 1.0
        out[name] = track * (.8 / peak)
    return out


def bank(theme: str):
    """The effects and loops of one look: (effects, loops) as float samples."""
    if theme == "retro":
        from . import sound_retro
        return sound_retro.recipes(), sound_retro.music()
    if theme == "cyber":
        from . import sound_cyber
        return sound_cyber.recipes(), sound_cyber.music()
    return _recipes(), _music()


class Sound:
    """The effects, ready to play. ``enabled=False`` keeps it silent; the
    samples are synthesized in the background the first time they are needed.
    Each look has its own set (``bank``); switching builds the new one while
    the old one keeps playing."""

    def __init__(self, enabled: bool = True, music: bool = True, theme: str = "default"):
        self.enabled = enabled
        self.music_on = music
        self.theme = theme
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self.loops: dict[str, pygame.mixer.Sound] = {}
        self.banks: dict[str, tuple[dict, dict]] = {}
        self.playing: str | None = None            # the music loop on now
        self.channel = None
        self.ready = False
        self.failed = False
        self.level = 0.0                           # how loud the last effect was, fading
        self._building = None
        self._fresh: str | None = None             # a bank whose music is ready to start

    def warm(self) -> None:
        """Synthesize the samples in the background, so the first effect does not stall a frame."""
        busy = self._building is not None and self._building.is_alive()
        if self.enabled and not self.ready and not self.failed and not busy:
            import threading
            self._building = threading.Thread(target=self._build, args=(self.theme,), daemon=True)
            self._building.start()

    def set_theme(self, theme: str) -> None:
        """Use another look's sounds (built now if they are new)."""
        if theme == self.theme:
            return
        self.theme = theme
        if theme in self.banks:
            self._swap(theme)
            return
        self.ready = False                         # built now, or by warm() once sound is on
        if self.enabled and not self.failed:
            import threading
            self._building = threading.Thread(target=self._build, args=(theme,), daemon=True)
            self._building.start()

    def _swap(self, theme: str) -> None:
        self.sounds, self.loops = self.banks[theme]
        playing, self.playing = self.playing, None
        self.music(playing)                         # the same screen's loop, in the new style

    def _build(self, theme: str) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(RATE, -16, 2, 512)
            freq, _size, channels = pygame.mixer.get_init()
            repeat = max(1, round(freq / RATE))       # the mixer may run at 44.1 kHz
            effects, loops = bank(theme)
            sounds = {}
            for name, samples in effects.items():
                data = np.repeat(np.clip(np.asarray(samples, dtype=np.float64) * 32767, -32767, 32767)
                                 .astype(np.int16), repeat * channels)
                sounds[name] = pygame.mixer.Sound(buffer=data.tobytes())
            pygame.mixer.set_reserved(2)              # two channels for music, to crossfade
            built = {}
            self.banks[theme] = (sounds, built)
            if theme == self.theme:
                self.sounds, self.loops = sounds, built
                self.ready = True                     # effects first; music takes a moment more
            for name, samples in loops.items():
                data = np.repeat(np.clip(samples * 32767, -32767, 32767).astype(np.int16),
                                 repeat * channels)
                built[name] = pygame.mixer.Sound(buffer=data.tobytes())
            if theme == self.theme and self.sounds is sounds:
                self._fresh = theme                   # music() starts it, on the main thread
        except (pygame.error, OSError):        # no audio device: play silently
            self.sounds, self.failed = {}, True

    def music(self, name: str | None) -> None:
        """Crossfade to the loop ``name`` (None: silence). Cheap to call every frame."""
        fresh, self._fresh = self._fresh, None
        if fresh is not None and fresh == self.theme and fresh in self.banks:
            self.sounds, self.loops = self.banks[fresh]
            self.playing = None                    # the same screen's loop, in the new style
        if not (self.enabled and self.music_on) or self.failed:
            name = None
        if name == self.playing or (name is not None and name not in self.loops):
            return
        try:
            if self.channel is not None:
                self.channel.fadeout(700)
            self.channel = None
            if name is not None:
                spare = [pygame.mixer.Channel(i) for i in (0, 1)]
                self.channel = next((c for c in spare if not c.get_busy()), spare[0])
                self.channel.set_volume(MUSIC_VOLUME)
                self.channel.play(self.loops[name], loops=-1, fade_ms=900)
        except pygame.error:
            self.failed = True
        self.playing = name

    def play(self, name: str, volume: float = 1.0) -> None:
        self.level = max(self.level, min(1.0, volume))
        if not self.enabled or self.failed:
            return
        if not self.ready:
            self.warm()
            return                              # still synthesizing: skip this one
        if name in self.sounds:
            sound = self.sounds[name]
            sound.set_volume(volume)
            sound.play()
