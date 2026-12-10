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
import math
import os
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import pygame

from .. import theme as t
from . import fx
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
            return out
        except (OSError, ValueError, AttributeError):
            return cls()

    def save(self, path: Path = SETTINGS_FILE) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(asdict(self)), encoding="utf-8")
        except OSError:                                  # read-only folder: keep them in memory
            pass


class Loader:
    """Runs slow work (loading a model, solving a planner) off the frame loop,
    so the screen keeps moving while it happens."""

    def __init__(self, work):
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
        self.done = True

    def wait(self, seconds: float | None = None) -> bool:
        self._thread.join(seconds)
        return self.done


class Scene:
    """One screen. ``overlay`` scenes (pause) draw on top of the one below."""

    overlay = False
    music: str | None = "calm"      # the loop that plays under this screen

    def __init__(self, app: GameApp):
        self.app = app
        self.t = 0.0                  # seconds since the scene opened

    def enter(self) -> None:
        """Called each time the scene becomes the top one."""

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


class _Screen:
    """The real window. The game always draws on a 960 x 720 canvas; this puts
    it on screen. The base one is a plain window the canvas size (tests and the
    dummy driver use it)."""

    def __init__(self):
        self.window = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Battleship")

    def present(self, canvas: pygame.Surface, offset) -> None:
        self.window.fill(BACKDROP)
        self.window.blit(canvas, offset)

    def flip(self) -> None:
        pygame.display.flip()

    def to_canvas(self, event):
        return event

    def toggle_fullscreen(self) -> bool:
        return False


def _texture(renderer, size, quality: str, **kind):
    """SDL reads the filter hint when a texture is made, so set it first."""
    from pygame._sdl2.video import Texture
    os.environ["SDL_RENDER_SCALE_QUALITY"] = quality
    return Texture(renderer, size, **kind)


class _GpuScreen(_Screen):
    """A resizable window drawn by the graphics card, sharp at any size.

    Stretching 960 x 720 to a 1080p screen is a 1.5x scale: a smooth filter
    blurs every edge and a nearest-pixel filter makes strokes uneven. So the
    canvas goes up by the next whole number with nearest pixels (2x, crisp) and
    that comes down to the screen size with the smooth filter, which only has
    to blend a little ("sharp bilinear"). The picture keeps its 4:3 shape with
    dark bars at the sides.
    """

    def __init__(self):
        from pygame._sdl2.video import Renderer, Window
        self.win = Window("Battleship", size=self._window_size(), resizable=True)
        self.renderer = Renderer(self.win)
        self.source = _texture(self.renderer, (WIDTH, HEIGHT), "nearest", streaming=True)
        self.smooth = _texture(self.renderer, (WIDTH, HEIGHT), "linear", streaming=True)
        self.big = None
        self.factor = 1
        self.dest = pygame.Rect(0, 0, WIDTH, HEIGHT)
        self.scale = 1.0
        self.fullscreen = False

    @staticmethod
    def _window_size() -> tuple[int, int]:
        """The canvas size times the screen's text scale (a 150 % laptop gets
        a 1.5x window), kept inside the desktop."""
        scale = 1.0
        if sys.platform == "win32":
            try:
                import ctypes
                scale = ctypes.windll.user32.GetDpiForSystem() / 96
            except (AttributeError, OSError):
                pass
        try:
            dw, dh = pygame.display.get_desktop_sizes()[0]
            scale = min(scale, dw * .92 / WIDTH, dh * .86 / HEIGHT)
        except (pygame.error, IndexError):
            pass
        scale = max(1.0, scale)
        return round(WIDTH * scale), round(HEIGHT * scale)

    def _fit(self) -> None:
        w, h = self.win.size
        self.scale = max(.1, min(w / WIDTH, h / HEIGHT))
        size = (round(WIDTH * self.scale), round(HEIGHT * self.scale))
        self.dest = pygame.Rect((0, 0), size)
        self.dest.center = (w // 2, h // 2)

    def present(self, canvas: pygame.Surface, offset) -> None:
        self._fit()
        dest = self.dest.move(round(offset[0] * self.scale), round(offset[1] * self.scale))
        r = self.renderer
        r.draw_color = (*BACKDROP, 255)
        r.clear()
        whole = abs(self.scale - round(self.scale)) < .01
        if self.scale < 1 or whole:                 # smaller, or an exact 1x / 2x / 3x
            texture = self.source if whole else self.smooth
            texture.update(canvas)
            texture.draw(dstrect=dest)
            return
        factor = math.ceil(self.scale)
        if factor != self.factor or self.big is None:
            self.factor = factor
            self.big = _texture(r, (WIDTH * factor, HEIGHT * factor), "linear", target=True)
        self.source.update(canvas)
        r.target = self.big
        self.source.draw(dstrect=(0, 0, WIDTH * factor, HEIGHT * factor))
        r.target = None
        self.big.draw(dstrect=dest)

    def flip(self) -> None:
        self.renderer.present()

    def to_canvas(self, event):
        """Mouse positions come in window pixels; scenes want canvas pixels."""
        if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) \
                and hasattr(event, "pos"):
            x, y = event.pos
            pos = (int((x - self.dest.x) / self.scale), int((y - self.dest.y) / self.scale))
            data = dict(event.dict, pos=pos)
            if "rel" in data:
                data["rel"] = tuple(int(v / self.scale) for v in data["rel"])
            return pygame.event.Event(event.type, data)
        return event

    def toggle_fullscreen(self) -> bool:
        if self.fullscreen:
            self.win.set_windowed()
        else:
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
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.sound = Sound(self.settings.sound if sound is None else sound, self.settings.music)
        self.sound.warm()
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

    def save_settings(self) -> None:
        self.sound.enabled = self.settings.sound
        self.sound.music_on = self.settings.music
        self.sound.warm()
        if self.persist:
            self.settings.save()

    # --- frames ---------------------------------------------------------------------

    def frame(self, events, dt: float) -> None:
        self.now += dt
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
        if self.fade:
            veil = pygame.Surface((WIDTH, HEIGHT))
            veil.fill(BACKDROP)
            veil.set_alpha(self.fade.alpha())
            self.canvas.blit(veil, (0, 0))
        self.screen.present(self.canvas, self.shake.offset())

    def run(self, first: Scene) -> None:
        self.stack = [first]
        self.run_stack()

    def run_stack(self) -> None:
        """Run with the scenes already on the stack (the top one plays)."""
        self.top.enter()
        self.running = True
        while self.running:
            dt = min(self.clock.tick(60) / 1000, 1 / 20)
            self.frame([self.screen.to_canvas(e) for e in pygame.event.get()], dt)
            self.screen.flip()
        for scene in self.stack:                    # e.g. the lab saves a solved planner
            if hasattr(scene, "finish"):
                scene.finish()
        self.sound.music(None)
        pygame.quit()
