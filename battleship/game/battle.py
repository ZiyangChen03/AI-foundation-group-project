"""The battle: two boards, shells in flight, splashes and fire. Also Solo hunt."""

from __future__ import annotations

import random

import pygame

from .. import theme as t
from ..art import BoardArt
from ..env import BattleshipEnv, CellState, Result
from . import fx, gfx, roster
from . import widgets as w
from .app import Loader, Scene
from .emblems import emblem
from .match import Match, Tally
from .session import VERSUS

SHIP_NAMES = {5: "CARRIER", 4: "BATTLESHIP", 3: "CRUISER", 2: "DESTROYER"}
FLIGHT = .32                    # seconds a shell is in the air
AFTER = .28                     # pause after an impact before the next turn


class Popups:
    """Words that pop up over the board and drift away ("SUNK!")."""

    def __init__(self):
        self.items = []

    def add(self, words, pos, color=t.TEXT, size=30, life=1.3):
        self.items.append([words, pos, 0.0, color, size, life])

    def update(self, dt):
        for p in self.items:
            p[2] += dt
        self.items = [p for p in self.items if p[2] < p[5]]

    def draw(self, surf):
        for words, (x, y), age, color, size, life in self.items:
            k = age / life
            scale = 1.0 + .6 * (1 - fx.ease_out(fx.clamp(age / .18)))
            alpha = round(255 * (1 - fx.clamp((k - .7) / .3)))
            img = w.spaced(words, round(size * scale), color, spacing=.1)
            back = w.spaced(words, round(size * scale), t.SHADOW, spacing=.1)
            dy = -26 * fx.ease_out(k)
            half = img.get_width() // 2 + 12
            x = min(max(x, half), w.W - half)            # keep the words on screen
            w.blit_at(surf, back, "center", (x + 3, y + dy + 3), alpha)
            w.blit_at(surf, img, "center", (x, y + dy), alpha)


def impact_fx(particles, popups, shake, sound, center, result, sunk_length, pitch):
    """Splash for a miss, fire for a hit, a big blast and a banner for a sinking."""
    if result is Result.MISS:
        sound.play("splash", .8)
        particles.ring(center, t.SPLASH, pitch * .55, .7)
        particles.ring(center, t.SPLASH_MID, pitch * .35, .9, delay=.12)
        particles.burst(center, t.SPLASH, 18, (60, 200), (.3, .7), (1.5, 3.5), gravity=520)
        particles.burst(center, t.SPLASH_DEEP, 10, (20, 80), (.4, .8), (2, 4), gravity=60)
        return
    big = result is Result.SUNK
    sound.play("sunk" if big else "boom", 1.0 if big else .8)
    shake.kick(14 if big else 6)
    particles.burst(center, t.FIRE, 34 if big else 20, (80, 320 if big else 240),
                    (.3, .9), (2, 4.5), gravity=260)
    particles.burst(center, t.EMBER, 16 if big else 8, (40, 160), (.4, 1.0), (2, 5),
                    gravity=200)
    particles.burst(center, t.SMOKE, 10 if big else 5, (10, 50), (.8, 1.4), (4, 8),
                    gravity=-40, drag=1.5)
    particles.ring(center, t.FIRE, pitch * (1.3 if big else .6), .45, width=3)
    if big:
        particles.ring(center, t.BLAST, pitch * 2.2, .8, width=2, delay=.08)
        popups.add(f"SUNK!  {SHIP_NAMES.get(sunk_length, '')}".strip(), center, t.HIT_RIM, 30)
    elif pitch >= 60:
        popups.add("HIT", center, t.HIT_RIM, 22, .8)


class BattleScene(Scene):
    music = "battle"
    MODE = "BATTLE STATIONS"
    GRID, TOP = 368, 212
    LEFTS = (56, 536)

    def __init__(self, app, session, agents, first: int = 0):
        super().__init__(app)
        self.session = session
        self.picks = list(session.picks)
        self.agents = agents
        self.config = roster.board_config(session.board)
        self.first = first
        layouts = (session.layout, None) if session.mode == VERSUS else (None, None)
        self.match = Match(self.config, agents, session.next_seed(), first, layouts)
        self.arts = [BoardArt(self.config, x, self.TOP, self.GRID) for x in self.LEFTS]
        self.particles = fx.Particles(5)
        self.popups = Popups()
        self.phase = "turn"
        self.phase_t = 0.0
        self.pending = None                # (seat, cell) in flight
        self.loader: Loader | None = None
        self.fresh = [None, None]          # (cell, scene time, hit)
        self.hover = None
        self.paused = False                # AI vs AI: Space pauses
        self.reveal = False
        self.banner_at = 0.0
        self.end_at = None
        self.log: list[str] = []           # recent shots, for the console's ticker
        self.begin_turn()

    def status(self) -> dict:
        board = "4×4 HARBOR" if self.session.board == "mini" else "10×10 OPEN SEA"
        out = {"mode": self.MODE, "label": f"ENGAGEMENT  //  {board}",
               "contacts": len(self.match.obs[0].remaining_ship_lengths)}
        if self.log:
            out["ticker"] = "  //  ".join(reversed(self.log))
        return out

    @property
    def versus(self) -> bool:
        return self.session.mode == VERSUS

    # --- turns ---------------------------------------------------------------------

    def begin_turn(self) -> None:
        seat = self.match.turn
        self.phase, self.phase_t = "turn", 0.0
        self.banner_at = self.t
        if not self.match.human(seat):
            self.loader = Loader(lambda: self.match.choose(seat))

    def launch(self, seat: int, cell: int) -> None:
        if not self.match.legal(seat, cell):
            return
        self.pending = (seat, cell)
        self.phase, self.phase_t = "flight", 0.0
        self.loader = None
        self.app.sound.play("whistle", .6)

    def land(self) -> None:
        seat, cell = self.pending
        self.pending = None
        fired = self.match.fire(seat, cell)
        if fired is None:
            self.begin_turn()
            return
        art = self.arts[seat]
        self.fresh[seat] = (cell, self.t, fired.result is not Result.MISS)
        n = self.config.size
        where = f"{chr(65 + cell % n)}{cell // n + 1}"
        self.log = (self.log + [f"{self.picks[seat].name} FIRES {where}: {fired.result.name}"])[-6:]
        impact_fx(self.particles, self.popups, self.app.shake, self.app.sound,
                  art.cells[cell].center, fired.result, fired.sunk_length, art.pitch)
        self.phase, self.phase_t = "after", 0.0
        if fired.won:
            self.phase = "won"
            self.end_at = self.t
            series = self.session.series
            series.wins[seat] += 1
            series.played += 1
            human_won = self.match.human(seat)
            human_lost = any(self.match.human(s) for s in (0, 1)) and not human_won
            self.app.sound.play("lose" if human_lost else "win", .9)

    def update(self, dt: float) -> None:
        self.particles.update(dt)
        self.popups.update(dt)
        self.phase_t += dt
        seat = self.match.turn
        if self.phase == "turn" and not self.match.human(seat):
            wait = self.app.settings.delay
            if self.loader is not None and self.loader.done and not self.paused \
                    and self.phase_t >= wait:
                if self.loader.error is not None:
                    raise self.loader.error
                self.launch(seat, self.loader.result)
        elif self.phase == "flight" and self.phase_t >= FLIGHT:
            self.land()
        elif self.phase == "after" and self.phase_t >= AFTER:
            self.begin_turn()
        elif self.phase == "won" and self.t - self.end_at >= 2.1:
            self.phase = "gone"
            from .results import ResultsScene
            self.app.replace(ResultsScene(self.app, self.session, self.match, self.agents))

    # --- input ---------------------------------------------------------------------

    def handle(self, event) -> None:
        seat = self.match.turn
        human_turn = self.phase == "turn" and self.match.human(seat)
        if event.type == pygame.MOUSEMOTION:
            cell = self.arts[seat].cell_at(event.pos) if human_turn else None
            self.hover = cell if cell is not None and self.match.legal(seat, cell) else None
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and human_turn:
            cell = self.arts[seat].cell_at(event.pos)
            if cell is not None and self.match.legal(seat, cell):
                self.hover = None
                self.launch(seat, cell)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE and self.phase not in ("won", "gone"):
                from .menus import PauseScene
                self.app.sound.play("back")
                self.app.push(PauseScene(self.app, self))
            elif human_turn and event.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP,
                                              pygame.K_DOWN, pygame.K_RETURN, pygame.K_SPACE):
                self.key_aim(seat, event.key)
            elif not self.versus and event.key == pygame.K_SPACE:
                self.paused = not self.paused
                self.app.sound.play("move")
            elif not self.versus and event.key == pygame.K_h:
                self.reveal = not self.reveal
            elif event.key == pygame.K_TAB:
                speeds = ["slow", "normal", "fast"]
                s = self.app.settings
                s.speed = speeds[(speeds.index(s.speed) + 1) % 3]
                self.app.save_settings()
                self.app.sound.play("move")

    def key_aim(self, seat: int, key) -> None:
        n = self.config.size
        cell = self.hover
        if cell is None:
            cell = self.match.last[seat] if self.match.last[seat] is not None else (n // 2) * n + n // 2
        r, c = divmod(cell, n)
        if key == pygame.K_LEFT:
            c = max(0, c - 1)
        elif key == pygame.K_RIGHT:
            c = min(n - 1, c + 1)
        elif key == pygame.K_UP:
            r = max(0, r - 1)
        elif key == pygame.K_DOWN:
            r = min(n - 1, r + 1)
        else:
            if self.hover is not None and self.match.legal(seat, self.hover):
                target, self.hover = self.hover, None
                self.launch(seat, target)
            return
        self.hover = r * n + c

    # --- drawing -------------------------------------------------------------------

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=232, fleet=())
        self.draw_top(surf)
        self.draw_banner(surf)
        for seat in (0, 1):
            self.draw_board(surf, seat)
        self.draw_shell(surf)
        self.particles.draw(surf)
        self.popups.draw(surf)
        self.draw_end(surf)
        self.draw_hints(surf)

    def draw_top(self, surf) -> None:
        for seat in (0, 1):
            f = self.picks[seat]
            color = t.ACCENT if seat == 0 else w.P2
            badge = emblem(f.mark, f.family, 60, f.letter)
            if seat == 0:
                surf.blit(badge, (36, 22))
                x, anchor = 108, "topleft"
            else:
                surf.blit(badge, (w.W - 36 - 60, 22))
                x, anchor = w.W - 108, "topright"
            tag = w.blit_at(surf, w.spaced("PLAYER 1" if seat == 0 else "PLAYER 2", 10, color,
                                            spacing=.3), anchor, (x, 26))
            w.blit_at(surf, w.spaced(f.name, 22, t.TEXT, spacing=.08), anchor,
                      (x, max(42, tag.bottom + 6)))
            total = len(self.config.fleet)
            afloat = self.match.afloat(seat)
            pip_w = total * 20 - 4
            px = x if seat == 0 else x - pip_w
            w.pips(surf, (px, 76), total, afloat, t.TEXT, t.SCORCHED, 8)
        played = self.session.series.played
        number = played if self.match.done else played + 1
        w.blit_at(surf, w.spaced(f"MATCH {number}", 11, t.MUTED, spacing=.3), "midtop",
                  (w.W // 2, 24))
        wins = self.session.series.wins
        score = w.spaced(f"{wins[0]}  –  {wins[1]}", 30, t.TEXT, spacing=.05)
        w.blit_at(surf, score, "midtop", (w.W // 2, 42))

    def turn_words(self) -> tuple[str, object]:
        m = self.match
        if m.done:
            return "", t.TEXT
        seat = m.turn
        f = self.picks[seat]
        color = t.ACCENT if seat == 0 else w.P2
        if m.human(seat):
            return ("YOUR TURN  ·  FIRE AT THE ENEMY FLEET" if self.phase == "turn" else "FIRING"), color
        if self.paused:
            return "PAUSED  ·  SPACE TO RESUME", t.MUTED
        dots = "." * (1 + int(self.t * 3) % 3)
        return (f"{f.name} IS AIMING{dots}" if self.phase == "turn" else f"{f.name} FIRES"), color

    def draw_banner(self, surf) -> None:
        words, color = self.turn_words()
        if not words:
            return
        k = fx.ease_out(fx.clamp((self.t - self.banner_at) / .25))
        img = w.spaced(words, 15, color, spacing=.25)
        y = 128
        rect = img.get_rect(center=(w.W // 2, y))
        band = rect.inflate(44, 16)
        layer = gfx.Surface(band.size, pygame.SRCALPHA)
        layer.fill((*t.rgb(t.BAND), round(200 * k)))
        surf.blit(layer, band.topleft)
        gfx.draw.line(surf, color, (band.x, band.bottom), (band.x + round(band.w * k), band.bottom), 2)
        w.blit_at(surf, img, "center", (w.W // 2, y), round(255 * k))

    def board_label(self, seat: int) -> str:
        if self.versus:
            return "ENEMY FLEET" if seat == 0 else "YOUR FLEET"
        return f"TARGET  ·  {self.picks[1 - seat].name}"

    def draw_board(self, surf, seat: int) -> None:
        art, m = self.arts[seat], self.match
        obs = m.obs[seat]
        active = not m.done and m.turn == seat
        color = t.ACCENT if seat == 0 else w.P2
        frame = color if active else None
        if m.done and m.winner == seat:
            frame = color
        w.blit_at(surf, w.spaced(self.board_label(seat), 12, t.TEXT if active else t.MUTED,
                                 spacing=.25), "topleft", (art.rect.x, 166))
        fresh = None
        if self.fresh[seat] is not None:
            cell, at, hit = self.fresh[seat]
            fresh = (cell, round((self.t - at) * 1000), hit)
        own = self.versus and seat == 1                   # your fleet: you see your ships
        show = own or self.reveal or m.done
        hover = self.hover if active and m.human(seat) else None
        target = None
        if self.pending is not None and self.pending[0] == seat:
            target = self.pending[1]
        elif active and not m.human(seat) and self.loader is not None and self.loader.done \
                and self.loader.error is None:
            target = self.loader.result if self.phase_t > .12 else None
        aim = target if target is not None else hover
        art.draw(surf, obs.board, m.envs[seat]._layout, int(self.app.now * 1000),
                 show_ships=show and not own, hover=hover, fresh=fresh, frame=frame,
                 last=m.last[seat], target=aim)
        if own:                                            # your own ships, solid
            self.draw_own_fleet(surf, seat)
            if fresh:
                art.draw_fresh(surf, *fresh)
            art.draw_target(surf, aim, w.P2)
        tally = m.tally[seat]
        y = art.rect.bottom + 18
        stats = f"SHOTS {tally.shots}     HITS {tally.hits}     ACCURACY {round(100 * tally.accuracy)}%"
        t.text(surf, stats, (art.rect.x, y), t.MUTED, 12, True)

    def draw_own_fleet(self, surf, seat: int) -> None:
        from ..art import ship_surface
        art, obs = self.arts[seat], self.match.obs[seat]
        p = round(art.pitch)
        for ship in self.match.envs[seat]._layout:
            cells = sorted(ship.cells)
            if all(obs.board[c] is CellState.SUNK for c in cells):
                continue
            image = ship_surface(len(cells), p)
            if len(cells) > 1 and cells[1] - cells[0] != 1:
                image = gfx.transform.rotate(image, -90)
            surf.blit(image, art.cells[cells[0]].topleft)
        art.draw_pegs(surf, obs.board, int(self.app.now * 1000))

    def draw_shell(self, surf) -> None:
        """A shell dropping onto its target: a shrinking shadow ring and a falling spark."""
        if self.pending is None or self.phase != "flight":
            return
        seat, cell = self.pending
        art = self.arts[seat]
        cx, cy = art.cells[cell].center
        k = fx.clamp(self.phase_t / FLIGHT)
        r = round(fx.lerp(art.pitch * .55, 3, k))
        layer = gfx.scratch((w.W, w.H))
        gfx.draw.circle(layer, (*t.rgb(t.SHADE), round(60 + 120 * k)), (cx, cy), max(2, r))
        gfx.draw.circle(layer, (*t.rgb(t.SHELL), round(200 * k)), (cx, cy), max(2, r), 2)
        sx = cx - (1 - k) * 90 * (1 if seat == 0 else -1)
        sy = cy - (1 - k) * 220
        for j in range(6):
            kk = max(0.0, k - j * .04)
            tx = cx - (1 - kk) * 90 * (1 if seat == 0 else -1)
            ty = cy - (1 - kk) * 220
            gfx.draw.circle(layer, (*t.rgb(t.SHELL_TRAIL), 160 - j * 25), (round(tx), round(ty)), max(1, 4 - j // 2))
        gfx.draw.circle(layer, (*t.rgb(t.SHELL_CORE), 255), (round(sx), round(sy)), 4)
        surf.blit(layer, (0, 0))

    def end_words(self):
        m = self.match
        winner = self.picks[m.winner]
        if self.versus:
            return ("VICTORY", t.ACCENT) if m.human(m.winner) else ("DEFEAT", t.WARN)
        return f"{winner.name} WINS", t.ACCENT if m.winner == 0 else w.P2

    def draw_end(self, surf) -> None:
        if self.phase not in ("won", "gone"):
            return
        age = self.t - self.end_at - .5
        if age <= 0:
            return
        k = fx.ease_out(fx.clamp(age / .3))
        veil = gfx.scratch((w.W, w.H))
        veil.fill((*t.rgb(t.SHADE), round(150 * k)))
        surf.blit(veil, (0, 0))
        words, color = self.end_words()
        band = pygame.Rect(0, 300, w.W, 120)
        band.w = round(w.W * k)
        layer = gfx.Surface(band.size, pygame.SRCALPHA) if band.w else None
        if layer:
            layer.fill((*t.rgb(t.BAND), 235))
            surf.blit(layer, band.topleft)
            gfx.draw.line(surf, color, (0, band.y), (band.w, band.y), 3)
            gfx.draw.line(surf, color, (w.W - band.w, band.bottom), (w.W, band.bottom), 3)
        scale = fx.lerp(1.8, 1.0, fx.ease_out(fx.clamp(age / .25)))
        img = w.spaced(words, round(64 * scale), color, spacing=.12)
        w.blit_at(surf, img, "center", (w.W // 2, 360), round(255 * k))

    def draw_hints(self, surf) -> None:
        speed = self.app.settings.speed.upper()
        if self.versus:
            items = [("CLICK", "Fire"), ("↑↓←→", "Aim"), ("ENTER", "Fire"), ("TAB", f"AI speed: {speed}"),
                     ("ESC", "Pause")]
        else:
            items = [("SPACE", "Resume" if self.paused else "Pause"),
                     ("H", "Hide fleets" if self.reveal else "Show fleets"),
                     ("TAB", f"Speed: {speed}"), ("ESC", "Menu")]
        w.hints(surf, items, y=w.H - 38)

    def restart(self) -> None:
        """Pause menu: the same players, a new match (counts as forfeited only if done)."""
        from .splash import VersusSplash
        self.app.replace(VersusSplash(self.app, self.session))


class SoloScene(Scene):
    music = "battle"
    MODE, LABEL = "HUNTING", "SOLO HUNT  //  FIND THE FLEET"
    """Find a hidden fleet in as few shots as you can, against the AIs' averages."""
    GRID = 456

    def __init__(self, app, session):
        super().__init__(app)
        self.session = session
        self.config = roster.board_config(session.board)
        self.env = BattleshipEnv(self.config)
        self.obs = self.env.reset(seed=random.Random().getrandbits(48))
        self.art = BoardArt(self.config, 84, 168, self.GRID)
        self.tally = Tally()
        self.particles = fx.Particles(2)
        self.popups = Popups()
        self.fresh = None
        self.hover = None
        self.pending = None
        self.flight_t = 0.0
        self.end_at = None
        self.par = sorted((f for f in roster.players(session.board)
                           if f.available and not f.human and f.shots is not None),
                          key=lambda f: f.shots)
        self.last = None

    @property
    def done(self) -> bool:
        return self.env.done

    def status(self) -> dict:
        return {"mode": self.MODE, "label": self.LABEL,
                "contacts": len(self.obs.remaining_ship_lengths)}

    def handle(self, event) -> None:
        if event.type == pygame.MOUSEMOTION:
            cell = self.art.cell_at(event.pos)
            self.hover = cell if cell is not None and cell in self.env.legal_actions() else None
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            cell = self.art.cell_at(event.pos)
            if cell is not None:
                self.fire(cell)
        elif event.type == pygame.KEYDOWN:
            n = self.config.size
            if event.key == pygame.K_ESCAPE and self.end_at is None:
                from .menus import PauseScene
                self.app.sound.play("back")
                self.app.push(PauseScene(self.app, self))
                return
            cell = self.hover if self.hover is not None else (
                self.last if self.last is not None else (n // 2) * n + n // 2)
            r, c = divmod(cell, n)
            if event.key == pygame.K_LEFT:
                c = max(0, c - 1)
            elif event.key == pygame.K_RIGHT:
                c = min(n - 1, c + 1)
            elif event.key == pygame.K_UP:
                r = max(0, r - 1)
            elif event.key == pygame.K_DOWN:
                r = min(n - 1, r + 1)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE) and self.hover is not None:
                self.fire(self.hover)
                return
            else:
                return
            self.hover = r * n + c

    def fire(self, cell: int) -> None:
        if self.pending is not None or self.done or cell not in self.env.legal_actions():
            return
        self.pending = cell
        self.flight_t = 0.0
        self.app.sound.play("whistle", .6)

    def update(self, dt: float) -> None:
        self.particles.update(dt)
        self.popups.update(dt)
        if self.pending is not None:
            self.flight_t += dt
            if self.flight_t >= FLIGHT:
                self.land()
        if self.end_at is not None and self.t - self.end_at > 2.0:
            self.end_at = float("inf")
            from .results import SoloResults
            self.app.replace(SoloResults(self.app, self.session, self.tally, self.par,
                                         self.env, self.obs))

    def land(self) -> None:
        cell, self.pending = self.pending, None
        result = self.env.step(cell)
        self.obs = result.observation
        self.last = cell
        shot = result.shot
        self.tally.shots += 1
        if shot.result is not Result.MISS:
            self.tally.hits += 1
        if shot.result is Result.SUNK:
            self.tally.sunk += 1
        self.fresh = (cell, self.t, shot.result is not Result.MISS)
        impact_fx(self.particles, self.popups, self.app.shake, self.app.sound,
                  self.art.cells[cell].center, shot.result, shot.sunk_length, self.art.pitch)
        if result.done:
            self.end_at = self.t
            self.app.sound.play("win", .9)
        if self.hover is not None and self.hover not in self.env.legal_actions():
            self.hover = None

    def restart(self) -> None:
        self.app.replace(SoloScene(self.app, self.session))

    def draw(self, surf) -> None:
        w.backdrop(surf, self.app.now, dim=232, fleet=())
        board = "HARBOR  ·  4 × 4" if self.session.board == "mini" else "OPEN SEA  ·  10 × 10"
        w.header(surf, "Solo hunt", board, self.app.now, fx.clamp(self.t / .35))
        fresh = None
        if self.fresh is not None:
            cell, at, hit = self.fresh
            fresh = (cell, round((self.t - at) * 1000), hit)
        target = self.pending if self.pending is not None else self.hover
        self.art.draw(surf, self.obs.board, self.env._layout, int(self.app.now * 1000),
                      show_ships=self.done, hover=self.hover, fresh=fresh, frame=t.ACCENT,
                      last=self.last, target=target)
        if self.pending is not None:
            cx, cy = self.art.cells[self.pending].center
            k = fx.clamp(self.flight_t / FLIGHT)
            gfx.draw.circle(surf, t.SHELL, (cx, round(cy - (1 - k) * 200)), 4)
        self.particles.draw(surf)
        self.popups.draw(surf)
        self.draw_side(surf)
        w.hints(surf, [("CLICK", "Fire"), ("↑↓←→", "Aim"), ("ENTER", "Fire"), ("ESC", "Pause")],
                y=w.H - 38)

    def draw_side(self, surf) -> None:
        x, y, width = 600, 132, 300
        t.text(surf, "SHOTS", (x, y), t.FAINT, 11, True)
        t.text(surf, str(self.tally.shots), (x, y + 14), t.TEXT, 44, True)
        t.text(surf, "SHIPS LEFT", (x + 150, y), t.FAINT, 11, True)
        total = len(self.config.fleet)
        afloat = len(self.obs.remaining_ship_lengths)
        w.pips(surf, (x + 150, y + 34), total, afloat, t.TEXT, t.SCORCHED, 10)
        y += 86
        w.blit_at(surf, w.spaced("PAR  ·  AI AVERAGES", 12, t.ACCENT, spacing=.25), "topleft", (x, y))
        y += 26
        shots = self.tally.shots
        rows = list(self.par)
        row_h = 22 if len(rows) > 10 else 28
        you_drawn = False
        for f in rows:
            if not you_drawn and shots <= f.shots:
                self.you_row(surf, x, y, width, row_h, shots)
                y += row_h
                you_drawn = True
            ahead = shots <= f.shots
            color = t.TEXT if ahead else t.FAINT
            badge = emblem(f.mark, f.family, row_h - 4, f.letter, dim=not ahead)
            surf.blit(badge, (x, y + 1))
            t.text(surf, f.name, (x + row_h + 6, y + row_h // 2), color, 13, True, "midleft")
            value = f"{f.shots:.1f}" if f.shots >= 20 else f"{f.shots:.2f}"
            t.text(surf, value, (x + width, y + row_h // 2), color, 13, False, "midright")
            y += row_h
        if not you_drawn:
            self.you_row(surf, x, y, width, row_h, shots)

    def you_row(self, surf, x, y, width, h, shots) -> None:
        rect = pygame.Rect(x - 6, y, width + 12, h)
        gfx.draw.rect(surf, t.ACCENT, rect, border_radius=t.RADIUS_SM)
        t.text(surf, "YOU", (x + h + 6, y + h // 2), t.ON_ACCENT, 13, True, "midleft")
        badge = emblem("anchor", "you", h - 4)
        surf.blit(badge, (x, y + 1))
        t.text(surf, f"{shots} so far" if not self.done else f"{shots}", (x + width, y + h // 2),
               t.ON_ACCENT, 13, True, "midright")
