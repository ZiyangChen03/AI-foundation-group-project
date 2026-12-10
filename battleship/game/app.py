"""The game window: one 960 x 720 canvas, a stack of scenes, transitions.

A scene draws itself onto the canvas and handles its own input. The app owns
everything shared: the window, the clock, sound, settings, screen shake and
the fade between scenes. Screens never open their own window, so the game
looks like one program from the title to the results.

``GameApp.frame(events, dt)`` runs one frame; tests drive the game with it
and the dummy video driver, without a window.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import pygame

from .. import theme as t
from . import fx, gfx, skins
from .sound import Sound

WIDTH, HEIGHT = 960, 720
BACKDROP = (6, 11, 15)                 # the letterbox bars and the fade
SETTINGS_FILE = Path(__file__).resolve().parents[2] / ".cache" / "settings.json"


@dataclass
class Settings:
    sound: bool = True
    music: bool = True
    speed: str = "normal"            # how fast agents fire: slow, normal, fast
    board: str = "mini"              # last board chosen, offered first next time
    theme: str = "default"           # the look: default, cyber or retro (``skins``)

    @property
    def delay(self) -> float:
        """Seconds between agent shots."""
        return {"slow": .9, "normal": .45, "fast": .12}[self.speed]

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "Settings":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            out = cls()
            if isinstance(data.get("sound"), bool):
                out.sound = data["sound"]
            if isinstance(data.get("music"), bool):
                out.music = data["music"]
            if data.get("speed") in ("slow", "normal", "fast"):
                out.speed = data["speed"]
            if data.get("board") in ("mini", "classic"):
                out.board = data["board"]
            if data.get("theme") in skins.NAMES:
                out.theme = data["theme"]
            return out
        except (OSError, ValueError, AttributeError):
            return cls()

    def save(self, path: Path = SETTINGS_FILE, keep: dict | None = None) -> None:
        """Write the settings; ``keep`` holds values to write instead of the ones in use
        (a ``--mute`` or ``--delay`` for this run only)."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({**asdict(self), **(keep or {})}), encoding="utf-8")
        except OSError:                                  # read-only folder: keep them in memory
            pass


class Loader:
    """Runs slow work (loading a model, solving a planner) off the frame loop,
    so the screen keeps moving while it happens. While any is running the game
    draws at 30 frames a second: a busy frame loop holds Python's lock and can
    make a load such as PyTorch's import take several times longer."""

    live: set = set()                              # the ones working now

    def __init__(self, work):
        Loader.live.add(self)
        self.result = None
        self.error: BaseException | None = None
        self.done = False
        self._thread = threading.Thread(target=self._run, args=(work,), daemon=True)
        self._thread.start()

    def _run(self, work) -> None:
        try:
            self.result = work()
        except BaseException as error:                 # shown on screen, not lost in a thread
            self.error = error
        finally:
            Loader.live.discard(self)
        self.done = True

    def wait(self, seconds: float | None = None) -> bool:
        self._thread.join(seconds)
        return self.done


def _warm_networks() -> None:
    """Import PyTorch while the title plays (a few seconds the first time), so a
    neural-net player loads at once when it is picked."""
    from importlib.util import find_spec
    if find_spec("torch") is not None:
        import battleship.dqn  # noqa: F401


class Scene:
    """One screen. ``overlay`` scenes (pause) draw on top of the one below."""

    overlay = False
    music: str | None = "calm"      # the loop that plays under this screen
    MODE = "STANDBY"                # what the console around the game calls this screen
    LABEL = ""                      # a longer name, for looks with room for one

    def __init__(self, app: GameApp):
        self.app = app
        self.t = 0.0                  # seconds since the scene opened

    def enter(self) -> None:
        """Called each time the scene becomes the top one."""

    def status(self) -> dict:
        """For the console around the game: the screen's name, live numbers."""
        return {"mode": self.MODE, "label": self.LABEL or self.MODE}

    def handle(self, event) -> None:
        pass

    def update(self, dt: float) -> None:
        pass

    def draw(self, surf: pygame.Surface) -> None:
        pass


class _Fade:
    """Fade to the backdrop color, swap scenes at the darkest point, fade back."""

    def __init__(self, action, duration: float = .38):
        self.action, self.duration, self.age, self.done_action = action, duration, 0.0, False

    def update(self, dt: float) -> bool:
        self.age += dt
        if not self.done_action and self.age >= self.duration / 2:
            self.done_action = True
            self.action()
        return self.age < self.duration

    def alpha(self) -> int:
        x = self.age / self.duration
        return round(255 * (1 - abs(2 * x - 1)))


def _window_request() -> tuple[int, int] | None:
    """``BATTLESHIP_WINDOW=1920x1080`` sizes the window (screenshots of the wide frames)."""
    words = os.environ.get("BATTLESHIP_WINDOW", "")
    try:
        w, h = (int(v) for v in words.lower().split("x"))
        return (w, h) if w >= 320 and h >= 240 else None
    except ValueError:
        return None


class _Screen:
    """The real window. Scenes draw on a canvas the size the game is shown at;
    the look (``skins``) says where it goes and what fills the rest, as a list
    of layers. The base screen puts them together itself (tests, the dummy
    driver, screenshots)."""

    def __init__(self):
        self.window = pygame.display.set_mode(_window_request() or (WIDTH, HEIGHT))
        pygame.display.set_caption("Battleship")
        self.dest = pygame.Rect(0, 0, WIDTH, HEIGHT)    # the game, in window pixels
        self.scale = 1.0                                 # window pixels per game unit
        self._stretched = {}

    @property
    def size(self) -> tuple[int, int]:
        return self.window.get_size()

    def present(self, layers) -> None:
        out = self.window
        out.fill(BACKDROP)
        for layer in layers:
            image = layer.surface
            if image.get_size() != layer.dest.size:
                key = (layer.key, id(image), layer.dest.size)
                image = self._stretched.get(key) if layer.static else None
                if image is None:
                    resize = pygame.transform.smoothscale if layer.smooth else pygame.transform.scale
                    image = resize(layer.surface.convert_alpha() if layer.surface.get_bitsize() == 8
                                   else layer.surface, layer.dest.size)
                    if layer.static:
                        if len(self._stretched) > 16:
                            self._stretched.clear()
                        self._stretched[key] = image
            flags = pygame.BLEND_RGB_ADD if layer.blend == "add" else 0
            out.blit(image, layer.dest.topleft, special_flags=flags)

    def flip(self) -> None:
        pygame.display.flip()

    def to_canvas(self, event):
        """Mouse positions come in window pixels; scenes want game units."""
        if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) \
                and hasattr(event, "pos"):
            if self.scale == 1.0 and self.dest.topleft == (0, 0):
                return event
            x, y = event.pos
            pos = (int((x - self.dest.x) / self.scale), int((y - self.dest.y) / self.scale))
            data = dict(event.dict, pos=pos)
            if "rel" in data:
                data["rel"] = tuple(int(v / self.scale) for v in data["rel"])
            return pygame.event.Event(event.type, data)
        return event

    def toggle_fullscreen(self) -> bool:
        return False


def _texture(renderer, size, quality: str, **kind):
    """SDL reads the filter hint when a texture is made, so set it first."""
    from pygame._sdl2.video import Texture
    os.environ["SDL_RENDER_SCALE_QUALITY"] = quality
    return Texture(renderer, size, **kind)


BLEND_MODES = {"opaque": 0, "alpha": 1, "add": 2}


class _GpuScreen(_Screen):
    """A resizable window drawn by the graphics card.

    The canvas is already the size it is shown at, so it goes up pixel for
    pixel: sharp at any window size. Layers that do stretch (the arcade CRT, a
    blurred glow) are stretched by the card, with hard or smooth pixels as the
    layer asks. Pictures that never change are uploaded once.
    """

    def __init__(self):
        from pygame._sdl2.video import Renderer, Window
        self.win = Window("Battleship", size=_window_request() or self._window_size(), resizable=True)
        try:
            self.renderer = Renderer(self.win)
        except Exception:                            # no renderer: close this window, use a plain one
            self.win.destroy()
            raise
        self.textures = {}
        self.dest = pygame.Rect(0, 0, WIDTH, HEIGHT)
        self.scale = 1.0
        self.fullscreen = False

    @staticmethod
    def _window_size() -> tuple[int, int]:
        """A 16:9 window most of the desktop's height (the looks fill the sides)."""
        try:
            dw, dh = pygame.display.get_desktop_sizes()[0]
        except (pygame.error, IndexError):
            return WIDTH, HEIGHT
        h = round(min(dh * .85, dw * .92 * 9 / 16))
        return max(WIDTH, round(h * 16 / 9)), max(HEIGHT, h)

    @property
    def size(self) -> tuple[int, int]:
        return tuple(self.win.size)

    def _texture_for(self, layer):
        from pygame._sdl2.video import Texture
        entry = self.textures.get(layer.key)
        size = layer.surface.get_size()
        if entry is None or entry[1] != size or entry[2] != layer.smooth:
            os.environ["SDL_RENDER_SCALE_QUALITY"] = "linear" if layer.smooth else "nearest"
            texture = Texture.from_surface(self.renderer, layer.surface)
            texture.blend_mode = BLEND_MODES.get(layer.blend, 1)
            self.textures[layer.key] = (texture, size, layer.smooth, id(layer.surface))
            return texture
        texture, _, _, made_from = entry
        if not layer.static or made_from != id(layer.surface):
            texture.update(layer.surface)
            self.textures[layer.key] = (texture, size, layer.smooth, id(layer.surface))
        return texture

    def present(self, layers) -> None:
        r = self.renderer
        r.draw_color = (*BACKDROP, 255)
        r.clear()
        for layer in layers:
            self._texture_for(layer).draw(dstrect=layer.dest)

    def flip(self) -> None:
        self.renderer.present()

    def toggle_fullscreen(self) -> bool:
        if self.fullscreen:
            self.win.set_windowed()
        else:
            self.win.restore()                      # leaving fullscreen comes back to a normal window
            self.win.set_fullscreen(desktop=True)
        self.fullscreen = not self.fullscreen
        return self.fullscreen


def _open_screen() -> _Screen:
    if pygame.display.get_driver() in ("dummy", "offscreen"):
        return _Screen()
    try:
        return _GpuScreen()
    except Exception:                                # no renderer: a plain window
        return _Screen()


class GameApp:
    def __init__(self, settings: Settings | None = None, sound: bool | None = None,
                 persist: bool = False):
        os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")   # no OS blur
        pygame.display.init()
        pygame.font.init()
        t.reset()
        self.persist = persist                     # tests leave the settings file alone
        self.settings = settings or (Settings.load() if persist else Settings())
        self.screen = _open_screen()
        self.skin = skins.use(self.settings.theme)
        self.layout = None
        self.canvas = None
        self._fit()
        self.clock = pygame.time.Clock()
        self.keep: dict = {}                        # settings saved as they were, not as this run has them
        if sound is not None and sound != self.settings.sound:
            self.keep["sound"] = self.settings.sound
            self.settings.sound = sound
        self.sound = Sound(self.settings.sound, self.settings.music, self.settings.theme)
        self.sound.warm()
        if persist:                                 # the real game, not a test
            Loader(_warm_networks)
        self.shake = fx.Shake()
        self.stack: list[Scene] = []
        self.fade: _Fade | None = None
        self.running = False
        self.now = 0.0                              # seconds since start
        self.fullscreen = False

    # --- scene stack ----------------------------------------------------------------

    @property
    def top(self) -> Scene | None:
        return self.stack[-1] if self.stack else None

    def _switch(self, action, fade: bool) -> None:
        def run():
            action()
            if self.top:
                self.top.enter()
        if fade and self.stack:
            self.fade = _Fade(run)
        else:
            run()

    def push(self, scene: Scene, fade: bool = True) -> None:
        self._switch(lambda: self.stack.append(scene), fade and not scene.overlay)

    def pop(self, fade: bool = True) -> None:
        overlay = self.top.overlay if self.top else False
        self._switch(lambda: self.stack.pop() if self.stack else None, fade and not overlay)

    def replace(self, scene: Scene, fade: bool = True) -> None:
        def swap():
            if self.stack:
                self.stack.pop()
            self.stack.append(scene)
        self._switch(swap, fade)

    def reset_to(self, scene: Scene, fade: bool = True) -> None:
        def swap():
            self.stack.clear()
            self.stack.append(scene)
        self._switch(swap, fade)

    def back_to(self, kind: type) -> None:
        """Pop scenes until one of type ``kind`` is on top."""
        def unwind():
            while len(self.stack) > 1 and not isinstance(self.stack[-1], kind):
                self.stack.pop()
        self._switch(unwind, True)

    def quit(self) -> None:
        self.running = False

    def toggle_fullscreen(self) -> None:
        try:
            self.fullscreen = self.screen.toggle_fullscreen()
        except pygame.error:
            pass

    def set_theme(self, name: str) -> None:
        """Switch the look now: every screen draws in it from the next frame."""
        self.settings.theme = name
        self.skin = skins.use(name)
        skins.forget_fonts()
        self.layout = None
        self._fit()
        self.sound.set_theme(name)
        self.save_settings()

    def _fit(self) -> None:
        """Size the canvas for the window and the look (the window may have changed)."""
        w, h = self.screen.size                     # a window dragged down to nothing still lays out
        layout = self.skin.layout((max(w, 320), max(h, 180)))
        if self.layout is None or layout != self.layout:
            self.layout = layout
            self.canvas = gfx.wrap(pygame.Surface(layout.canvas), layout.scale)
        gfx.use(layout.scale, self.skin.name, self.skin.pixel)
        self.screen.dest, self.screen.scale = layout.dest, layout.unit

    def status(self) -> dict:
        """What the console around the game shows: from the screen underneath."""
        below = next((s for s in reversed(self.stack) if not s.overlay), None)
        report = getattr(below, "status", None)
        out = {"mode": "STANDBY"}
        if callable(report):
            out.update(report())
        return out

    def save_settings(self) -> None:
        self.sound.enabled = self.settings.sound
        self.sound.music_on = self.settings.music
        self.sound.warm()
        if self.persist:
            self.settings.save(keep=self.keep)

    # --- frames ---------------------------------------------------------------------

    def frame(self, events, dt: float) -> None:
        self.now += dt
        self._fit()
        self.sound.level = max(0.0, self.sound.level - dt * 2.2)
        self.shake.update(dt)
        if self.fade and not self.fade.update(dt):
            self.fade = None
        top = self.top
        for event in events:
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN and (
                    event.key == pygame.K_F11
                    or (event.key == pygame.K_RETURN and event.mod & pygame.KMOD_ALT)):
                self.toggle_fullscreen()                 # F11 or Alt+Enter, on any screen
            elif event.type == pygame.WINDOWMAXIMIZED and not self.fullscreen:
                self.toggle_fullscreen()                 # the maximize button goes fullscreen
            elif top is not None and self.fade is None:
                top.handle(event)
                top = self.top
        if top is not None:
            top.t += dt
            top.update(dt)
        below = next((s for s in reversed(self.stack) if not s.overlay), None)
        self.sound.music(below.music if below is not None else None)
        self.draw()

    def draw(self) -> None:
        first = len(self.stack) - 1
        while first > 0 and self.stack[first].overlay:
            first -= 1
        self.canvas.fill(t.BG)
        for scene in self.stack[first:]:
            scene.draw(self.canvas)
        self.skin.post(self, self.canvas)
        if self.fade:
            self.skin.fade(self.canvas, min(1.0, self.fade.age / self.fade.duration))
        layers = self.skin.layers(self, self.layout, gfx.raw(self.canvas), self.shake.offset())
        self.screen.present(layers)

    def run(self, first: Scene) -> None:
        self.stack = [first]
        self.run_stack()

    def run_stack(self) -> None:
        """Run with the scenes already on the stack (the top one plays)."""
        self.top.enter()
        self.running = True
        while self.running:
            dt = min(self.clock.tick(30 if Loader.live else 60) / 1000, 1 / 20)
            self.frame([self.screen.to_canvas(e) for e in pygame.event.get()], dt)
            self.screen.flip()
        for scene in self.stack:                    # e.g. the lab saves a solved planner
            if hasattr(scene, "finish"):
                scene.finish()
        self.sound.music(None)
        pygame.quit()
