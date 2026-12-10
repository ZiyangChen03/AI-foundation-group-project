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
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import pygame

from .. import theme as t
from . import fx
from .sound import Sound

WIDTH, HEIGHT = 960, 720
SETTINGS_FILE = Path(__file__).resolve().parents[2] / ".cache" / "settings.json"


@dataclass
class Settings:
    sound: bool = True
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
    music = None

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


class GameApp:
    def __init__(self, settings: Settings | None = None, sound: bool | None = None,
                 persist: bool = False):
        pygame.display.init()
        pygame.font.init()
        t.reset()
        self.persist = persist                     # tests leave the settings file alone
        self.settings = settings or (Settings.load() if persist else Settings())
        headless = pygame.display.get_driver() in ("dummy", "offscreen")
        flags = 0 if headless else pygame.SCALED     # scale the window to the screen
        try:
            self.window = pygame.display.set_mode((WIDTH, HEIGHT), flags)
        except pygame.error:                       # drivers without scaling (dummy)
            self.window = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Battleship")
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.sound = Sound(self.settings.sound if sound is None else sound)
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
            pygame.display.toggle_fullscreen()
            self.fullscreen = not self.fullscreen
        except pygame.error:                        # the dummy driver cannot
            pass

    def save_settings(self) -> None:
        self.sound.enabled = self.settings.sound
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
            elif top is not None and self.fade is None:
                top.handle(event)
                top = self.top
        if top is not None:
            top.t += dt
            top.update(dt)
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
            veil.fill("#060b0f")
            veil.set_alpha(self.fade.alpha())
            self.canvas.blit(veil, (0, 0))
        self.window.fill("#060b0f")
        self.window.blit(self.canvas, self.shake.offset())

    def run(self, first: Scene) -> None:
        self.stack = [first]
        self.run_stack()

    def run_stack(self) -> None:
        """Run with the scenes already on the stack (the top one plays)."""
        self.top.enter()
        self.running = True
        while self.running:
            dt = min(self.clock.tick(60) / 1000, 1 / 20)
            self.frame(pygame.event.get(), dt)
            pygame.display.flip()
        for scene in self.stack:                    # e.g. the lab saves a solved planner
            if hasattr(scene, "finish"):
                scene.finish()
        pygame.quit()
