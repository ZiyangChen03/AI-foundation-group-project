"""Watch an agent play, with its belief drawn on the board.

    uv run python -m battleship.watch                          # POMDP agent on 4 x 4
    uv run python -m battleship.watch --agent optimal          # exact optimal policy
    uv run python -m battleship.watch --agent density --no-reveal
    uv run python -m battleship.watch --board classic --seed 7
    uv run python -m battleship.watch --agent optimal --show q   # Q* on every square
    uv run python -m battleship.watch --agent infogain --show i  # information gain (bits)

Each untried square is shaded by the agent's P(ship at square), with the
percentage written on it (relative scores for probability density). The ring
marks where the agent will fire next.

With --show q (or the Q key), the POMDP agents on 4 x 4 show Q*(b, a) instead:
the expected number of shots still needed if the agent fires at that square now
and plays optimally afterwards. The optimal agent fires at the smallest. The
panel splits the chosen square's Q* into ship cells still unhit + chance of a
miss now + misses expected later, and names greedy's pick when it differs.

With --show i (or the I key) they show each square's expected information gain
instead: how many bits of uncertainty about the layout the shot removes on
average, log2(layouts now) - E[log2(layouts left)]. The infogain agent fires at
the largest, among squares that could still hold a ship. The panel also gives
that square's Q*, so the two rules can be compared.

It plays by itself (one shot every --delay ms), or with --step one shot at a
time: each Space, Right or click on the board fires the next shot, and new
games stay in step mode. --show q and --show i start in step mode (A plays on
by itself). Keys: Space or Right = fire one shot, A = pause / play, H =
show/hide the hidden ships, Q = Q* view, I = information-gain view (press again
for P(ship)), N = new game, M = back to the start menu, Esc = quit.

A DQN (from the start menu, or --model PATH) shows its own estimate on the Q key,
on 4 x 4 and 10 x 10: -Q(s, a), the shots the network expects to still need if it
fires there now. It fires at the smallest. These are the network's live outputs,
recomputed after every shot; nothing is solved or looked up.

The S key (DQN only) switches to the inside of the network: the input planes,
every hidden layer's feature maps and the A and V heads on the current board,
with the numbers of the map under the mouse. Space keeps firing; S goes back.

    uv run --extra dqn python -m battleship.watch --model results/dqn/classic_density_s0/best.pt --show q
    uv run --extra dqn python -m battleship.watch --model results/windows_4x4/C_s0/final.pt --show q

The optimal and rollout agents solve the belief-state MDP on their first move
(about 10 s on 4 x 4). The solved table is saved in .cache/planner/ and read
back on the next launch, so that wait happens only once per machine.
"""

import argparse
import random
from math import log2

import pygame

from . import planning
from .agents import BeliefAgent, HuntTargetAgent, ProbabilityDensityAgent, RandomAgent
from .agents.belief import _exact_is_practical
from .belief import Belief
from .config import CLASSIC, MINI, GameConfig, label
from .env import BattleshipEnv, CellState, Result
from .planning import planner
from . import theme
from .ui import ACCENT, BG, MUTED, TEXT, BoardApp

AGENTS = {
    "belief": lambda: BeliefAgent(),
    "rollout": lambda: BeliefAgent(planner="rollout"),
    "optimal": lambda: BeliefAgent(planner="optimal"),
    "infogain": lambda: BeliefAgent(planner="infogain"),
    "density": ProbabilityDensityAgent,
    "hunt": lambda: HuntTargetAgent(parity=True),
    "random": RandomAgent,
}


class WatchApp(BoardApp):
    WIDTH = 900

    def __init__(self, config: GameConfig, agent_name: str, seed: int, auto: bool = True,
                 show: str = "p", step_mode: bool = False, agent=None):
        """``agent``: an agent already built (the start menu loads saved models);
        by default it is made from ``AGENTS[agent_name]``."""
        super().__init__(config)
        pygame.display.set_caption(f"Battleship - watching {agent_name} - "
                                   f"{config.size} x {config.size}")
        self.agent_name = agent_name
        if agent is None:                     # a command-line key: show the menu's name for it
            from . import models
            try:
                self.agent_name = models.find(config, agent_name).name
            except KeyError:
                pass
        self.agent = agent if agent is not None else AGENTS[agent_name]()
        # A solved planner table saved by an earlier launch replaces the solve.
        self.exact = _exact_is_practical(config)
        self.solved = self.exact and planning.load_solved(config)
        # Beliefs already on disk; anything solved beyond them is saved on exit.
        self.saved_size = planning.solved_size(config) if self.solved else 0
        self.seed = seed
        self.step_mode = step_mode            # one shot per key press or click
        self.auto = auto and not step_mode
        self.show_ships = False
        self.next_auto = 0
        self.target = self.heat = self.kind = None
        self.show = show
        self.q = None                     # Q*(b, a) per square, in the Q* and info views
        self.info = None                  # information gain per square, in the info view
        self.network = False              # the S view: inside the DQN
        self.net_view = None              # its layout, rebuilt after every shot
        self.net_pick = None              # (layer, channel) clicked in the S view
        self.new_game(seed)

    # --- game flow -------------------------------------------------------------

    def new_game(self, seed: int) -> None:
        self.seed = seed
        self.observation = self.game.reset(seed=seed)
        self.fresh = None
        self.agent.new_game(self.config, random.Random(f"agent:{seed}"))
        self.last = ("Space or click the board: next shot" if self.step_mode
                     else "Space: one shot   A: pause / play")
        solves = (getattr(self.agent, "planner", "greedy") in ("optimal", "rollout")
                  or (self.show != "p" and not self.is_dqn()))
        if solves and not self.solved:
            self.solving_notice()
        self.plan_next()
        if solves and self.exact and not self.solved:
            self.solved = True
            self.save_solved()

    def solving_notice(self) -> None:
        # The first optimal decision solves the belief-state MDP, which takes a
        # while; say so instead of showing a frozen window.
        if self.solved:
            return
        self.screen.fill(BG)
        self.label("Solving the belief-state MDP...", (40, 300), font=self.title_font)
        self.label("about 10 seconds, once: it is saved for the next launch", (40, 350), MUTED)
        pygame.display.flip()
        pygame.event.pump()

    def save_solved(self) -> None:
        """Write the planner's table to disk if this session solved new beliefs."""
        if self.exact and planning.solved_size(self.config) > self.saved_size:
            try:
                planning.save_solved(self.config)
                self.saved_size = planning.solved_size(self.config)
            except OSError:                  # read-only folder: just solve again next time
                pass

    def plan_next(self) -> None:
        """Ask the agent for its next shot and read its belief for display."""
        if self.game.done:
            self.target, self.heat, self.kind, self.q, self.info = None, None, None, None, None
            self.net_view = self.read_network() if self.network else None
            return
        self.target = self.agent.select_shot(self.observation)
        self.heat, self.kind = self.read_belief()
        self.q = self.read_q() if self.show in ("q", "i") else None
        self.info = self.read_info() if self.show == "i" else None
        self.net_view = self.read_network() if self.network else None

    def read_network(self):
        """Every layer of the DQN on the current board, laid out for drawing."""
        from .dqn.netview import NetworkView, trace
        return NetworkView(trace(self.agent.model, self.observation), self.config,
                           pygame.Rect(40, 0, self.WIDTH - 80, 0), self.target)

    def toggle_network(self) -> None:
        """S: switch between the board and the inside of the network (DQN only)."""
        if not self.is_dqn():
            return
        self.network = not self.network
        self.net_view = self.read_network() if self.network else None

    def is_dqn(self) -> bool:
        """A trained DQN, which computes its own Q for every square on any board."""
        return callable(getattr(self.agent, "q_values", None)) and hasattr(self.agent, "model")

    def can_show_q(self) -> bool:
        """Q* needs the exact belief, which the POMDP agents keep on 4 x 4; a DQN
        has its own Q on every board."""
        return self.is_dqn() or (isinstance(self.agent, BeliefAgent)
                                 and isinstance(self.agent.belief, Belief))

    def can_show_info(self) -> bool:
        """Information gain comes from the exact planner, so POMDP agents on 4 x 4 only."""
        return self.can_show_q() and not self.is_dqn()

    def read_q(self):
        """Q*(b, a) for every untried square, from the planner the agent uses.
        It only reads the planner's values; the agent chooses as before."""
        if not self.can_show_q():
            return None
        if self.is_dqn():
            values = self.agent.q_values(self.observation)
            q = {cell: -float(values[cell]) for cell in self.observation.legal_actions}
            return {"q": q, "dqn": True, "best": min(q.values()), "worst": max(q.values())}
        plan = planner(self.config)
        layouts, fired = plan.state(self.agent.belief)
        q = {cell: plan._q(layouts, fired, cell, plan.optimal_value)
             for cell in self.observation.legal_actions}
        unhit = plan.total - (plan._ship_cells(layouts) & fired).bit_count()
        return {"q": q, "unhit": unhit, "best": min(q.values()), "worst": max(q.values())}

    def read_info(self):
        """Expected information gain per square, from the planner's own
        ``expected_entropy`` (what the infogain agent maximizes). Squares no
        remaining layout covers are left out, as the infogain planner does."""
        if not self.can_show_info():
            return None
        plan = planner(self.config)
        layouts, fired = plan.state(self.agent.belief)
        n = layouts.bit_count()
        candidates = plan.hit_counts(layouts, fired)
        bits = {cell: max(0.0, log2(n) - plan.expected_entropy(layouts, fired, cell))
                for cell in candidates}
        picks = plan.info_gain_shots(layouts, fired)
        return {"bits": bits, "n": n, "picks": picks,
                "best": max(bits.values()), "worst": min(bits.values())}

    def toggle_view(self, kind: str = "q") -> None:
        """Switch to the Q* view (kind "q") or the information-gain view ("i");
        pressing the same key again goes back to P(ship)."""
        if self.show == kind:
            self.show, self.q, self.info = "p", None, None
        elif self.is_dqn() and kind == "q":
            self.show = kind
            if not self.game.done:
                self.q = self.read_q()               # the network's output: nothing to solve
        elif self.can_show_info() or (kind == "q" and self.can_show_q()):
            self.show = kind
            if not self.game.done:
                self.solving_notice()
                self.q = self.read_q()
                self.solved = self.solved or self.exact
                self.info = self.read_info() if kind == "i" else None

    def read_belief(self):
        if isinstance(self.agent, BeliefAgent):
            return self.agent.belief.occupancy(), "P(ship)"
        if isinstance(self.agent, ProbabilityDensityAgent):
            scores = self.agent.density(self.observation)
            top = max(scores) or 1
            return [s / top for s in scores], "score / best"
        return None, None

    def step(self) -> None:
        if self.game.done:
            return
        before = self.observation
        result = self.game.step(self.target)
        self.agent.observe(before, self.target, result)
        self.observation = result.observation
        shot = result.shot
        self.fresh = (shot.cell, pygame.time.get_ticks(), shot.result is not Result.MISS)
        words = {Result.MISS: "miss", Result.HIT: "hit",
                 Result.SUNK: f"sunk a {shot.sunk_length}-ship"}
        self.last = f"Shot {self.observation.num_shots}: {label(shot.cell, self.config)} {words[shot.result]}"
        if result.done:
            self.last = f"All ships sunk in {self.observation.num_shots} shots.  N: new game"
            self.auto = False
        self.plan_next()

    # --- events -----------------------------------------------------------------

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key in (pygame.K_SPACE, pygame.K_RIGHT):
                self.step()
            elif event.key == pygame.K_a:
                self.auto = not self.auto and not self.game.done
            elif event.key == pygame.K_h:
                self.show_ships = not self.show_ships
            elif event.key == pygame.K_q:
                self.toggle_view("q")
            elif event.key == pygame.K_i:
                self.toggle_view("i")
            elif event.key == pygame.K_s:
                self.toggle_network()
            elif event.key == pygame.K_m:
                self.back_to_menu()
            elif event.key in (pygame.K_n, pygame.K_r):
                self.new_game(self.seed + 1)
                self.auto = not self.step_mode
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.menu_button.collidepoint(event.pos):
                self.back_to_menu()
            elif self.new_game_button.collidepoint(event.pos):
                self.new_game(self.seed + 1)
                self.auto = self.auto and not self.step_mode
            elif self.network:
                if self.net_view is not None:
                    self.net_pick = self.net_view.at(event.pos) or self.net_pick
            elif self.step_mode and any(rect.collidepoint(event.pos) for rect in self.cells):
                self.step()                          # a click on the board: next shot

    # --- drawing ----------------------------------------------------------------

    def overlay(self):
        """The wash drawn on each untried square: info gain, Q* or P(ship)."""
        obs, out = self.observation, {}
        untried = [c for c in range(self.config.num_cells) if obs.board[c] is CellState.UNKNOWN]
        if self.info is not None:
            spread = self.info["best"] - self.info["worst"]
            for c in untried:
                bits = self.info["bits"].get(c)
                if bits is not None:
                    f = 1.0 if spread == 0 else (bits - self.info["worst"]) / spread
                    out[c] = (theme.INFO, f, f"{bits:.3f}")       # brightest = most bits
        elif self.q is not None:
            spread = self.q["worst"] - self.q["best"]
            for c in untried:
                qv = self.q["q"][c]
                f = 1.0 if spread == 0 else (self.q["worst"] - qv) / spread
                text = f"{qv:.3f}" if not self.q.get("dqn") else (
                    f"{qv:.2f}" if self.config.size <= 6 else f"{qv:.1f}")
                out[c] = (theme.HEAT, f, text)                     # brightest = lowest Q*
        elif self.heat is not None:
            for c in untried:
                p = self.heat[c]
                if p > 0:
                    out[c] = (theme.HEAT, p, f"{100 * p:.0f}")
        return out

    def render(self):
        if self.network:
            self.render_network()
            return
        size, obs, s = self.config.size, self.observation, self.screen
        s.fill(BG)
        title_size = theme.DISPLAY
        while title_size > theme.TITLE and theme.font(title_size, True).size(self.agent_name)[0] > self.WIDTH - 80:
            title_size -= 2
        theme.text(s, self.agent_name, (40, 24), theme.TEXT, title_size, True, width=self.WIDTH - 80)
        reveal = "sunk ships revealed" if self.config.reveal_sunk_cells else "sunk ships hidden"
        pace = "one shot at a time" if self.step_mode else "playing on its own"
        theme.text(s, f"Watching, {pace}  ·  {size} × {size}  ·  ships "
                      f"{', '.join(map(str, self.config.fleet))}  ·  {reveal}  ·  board {self.seed}",
                   (40, 64), MUTED, theme.LABEL, width=self.WIDTH - 80)
        self.status_line((40, 112))
        self.art.draw(s, obs.board, self.game._layout, pygame.time.get_ticks(),
                      show_ships=self.show_ships, overlay=self.overlay(), target=self.target,
                      fresh=self.fresh_shot())
        self.render_panel()
        theme.text(s, self.last, (self.GRID_LEFT + self.GRID_SIZE // 2, 598),
                   ACCENT if self.game.done else TEXT, theme.BODY, self.game.done, "center",
                   width=self.GRID_SIZE + 60)
        self.draw_buttons("New game  (N)")
        pygame.display.flip()

    def render_network(self):
        s, view = self.screen, self.net_view
        s.fill(BG)
        theme.text(s, f"Inside {self.agent_name}", (40, 24), theme.TEXT, theme.TITLE + 4, True,
                   width=self.WIDTH - 80)
        theme.text(s, f"{self.config.size} × {self.config.size}  ·  shot "
                      f"{self.observation.num_shots}  ·  each tile is one feature map on this "
                      "board, brighter = larger  ·  hover or click a tile for its numbers",
                   (40, 56), MUTED, theme.CAPTION, width=self.WIDTH - 80)
        if view is not None:
            pick = self.net_pick if self.net_pick and self.net_pick[0] < len(view.trace.stages) else None
            view.draw(s, pick, view.at(pygame.mouse.get_pos()))
        theme.text(s, self.last + "   ·   Space: next shot   S: back to the board",
                   (40, 636), ACCENT if self.game.done else MUTED, theme.LABEL,
                   width=self.WIDTH - 80)
        self.draw_buttons("New game  (N)")
        pygame.display.flip()

    def render_panel(self):
        x, y = 520, 192
        if self.info is not None:
            self.render_info_panel(x, y)
        elif self.q is not None and self.q.get("dqn"):
            self.render_dqn_panel(x, y)
        elif self.q is not None:
            self.render_q_panel(x, y)
        else:
            self.render_p_panel(x, y)
        first = ("Space / Right / click board   next shot" if self.step_mode
                 else "Space / Right   fire one shot")
        keys = [first, f"A   pause / play ({'playing' if self.auto else 'paused'})",
                f"H   hidden ships ({'shown' if self.show_ships else 'hidden'})",
                "N   new game", "M   start menu", "Esc   quit"]
        if self.is_dqn():
            view = "network Q" if self.show == "q" else "off"
            keys.insert(3, f"Q   the network's Q on each square (now {view})")
            keys.insert(4, "S   inside the network: every layer")
        elif self.can_show_q() or self.show != "p":
            view = {"p": "P(ship)", "q": "Q*", "i": "info gain"}[self.show]
            keys.insert(3, f"Q / I   Q* / info-gain view (now {view})")
        for i, text in enumerate(keys):
            self.label(text, (x, 482 + 22 * i), MUTED, self.small_font)

    def render_q_panel(self, x, y):
        q, unhit = self.q["q"], self.q["unhit"]
        self.label("Next shot   (Q* = expected shots left)", (x, y), MUTED, self.small_font)
        if self.target is not None:
            p_miss = 1 - self.heat[self.target]
            later = q[self.target] - unhit - p_miss
            self.label(f"{label(self.target, self.config)}   Q* {q[self.target]:.3f}", (x, y + 22), ACCENT)
            self.label(f"= {unhit} unhit + {p_miss:.3f} miss now + {later:.3f} later",
                       (x, y + 50), TEXT, self.small_font)
            best_p = max(self.heat[c] for c in q)
            greedy = [c for c in q if self.heat[c] >= best_p - 1e-12]
            optimal = [c for c in q if q[c] <= self.q["best"] + 1e-9]
            if self.target not in optimal:            # e.g. watching the greedy agent
                self.label(f"Optimal would fire {self.names(optimal)}: Q* {self.q['best']:.3f}",
                           (x, y + 74), TEXT, self.small_font)
            elif self.target not in greedy:
                g = sum(q[c] for c in greedy) / len(greedy)
                self.label(f"Greedy would fire {self.names(greedy)}: Q* {g:.3f}", (x, y + 74),
                           TEXT, self.small_font)
        ranked = sorted(q, key=lambda c: q[c])[:6]
        self.label("Lowest Q*", (x, y + 108), MUTED, self.small_font)
        for i, c in enumerate(ranked):
            self.label(f"{label(c, self.config):>4}   {q[c]:6.3f}   P(hit) {100 * self.heat[c]:3.0f}%",
                       (x, y + 130 + 22 * i), TEXT, self.small_font)

    def render_dqn_panel(self, x, y):
        q = self.q["q"]
        self.label("Next shot   (network: expected shots left)", (x, y), MUTED, self.small_font)
        if self.target is not None:
            self.label(f"{label(self.target, self.config)}   {q[self.target]:.2f} shots left",
                       (x, y + 22), ACCENT)
            self.label(f"Q = -{q[self.target]:.2f};  worst square {self.q['worst']:.2f}",
                       (x, y + 50), TEXT, self.small_font)
            self.label("Live network output, recomputed after every shot", (x, y + 74), MUTED,
                       self.small_font)
        ranked = sorted(q, key=lambda c: q[c])[:6]
        self.label("Fewest shots left", (x, y + 108), MUTED, self.small_font)
        for i, c in enumerate(ranked):
            self.label(f"{label(c, self.config):>4}   {q[c]:6.2f}", (x, y + 130 + 22 * i), TEXT,
                       self.small_font)

    def render_info_panel(self, x, y):
        bits, q, n = self.info["bits"], self.q["q"], self.info["n"]
        self.label("Next shot   (info gain = bits removed)", (x, y), MUTED, self.small_font)
        if self.target is not None:
            b = bits.get(self.target, 0.0)
            self.label(f"{label(self.target, self.config)}   {b:.3f} bits   Q* {q[self.target]:.3f}",
                       (x, y + 22), ACCENT)
            self.label(f"{n} layouts = {log2(n):.2f} bits of uncertainty now", (x, y + 50), TEXT,
                       self.small_font)
            optimal = [c for c in q if q[c] <= self.q["best"] + 1e-9]
            most = self.info["picks"]
            if self.target not in most:                # e.g. watching the optimal agent
                self.label(f"Info gain would fire {self.names(most)}: {self.info['best']:.3f} bits",
                           (x, y + 74), TEXT, self.small_font)
            elif self.target not in optimal:
                self.label(f"Optimal would fire {self.names(optimal)}: Q* {self.q['best']:.3f}",
                           (x, y + 74), TEXT, self.small_font)
            else:
                best_p = max(self.heat[c] for c in q)
                greedy = [c for c in q if self.heat[c] >= best_p - 1e-12]
                if self.target not in greedy:
                    self.label(f"Greedy would fire {self.names(greedy)}: P(hit) {100 * best_p:.0f}%",
                               (x, y + 74), TEXT, self.small_font)
        ranked = sorted(bits, key=lambda c: (-bits[c], q[c]))[:6]
        self.label("Most information", (x, y + 108), MUTED, self.small_font)
        for i, c in enumerate(ranked):
            self.label(f"{label(c, self.config):>4}  {bits[c]:.3f} bits  P(hit) {100 * self.heat[c]:3.0f}%"
                       f"  Q* {q[c]:.3f}", (x, y + 130 + 22 * i), TEXT, self.small_font)

    def names(self, cells, most: int = 4) -> str:
        shown = ", ".join(label(c, self.config) for c in sorted(cells)[:most])
        return shown + (", ..." if len(cells) > most else "")

    def render_p_panel(self, x, y):
        self.label("Next shot", (x, y), MUTED, self.small_font)
        if self.target is not None:
            text = label(self.target, self.config)
            if self.heat is not None:
                text += f"   ({self.kind} {100 * self.heat[self.target]:.0f}%)"
            self.label(text, (x, y + 22), ACCENT)
        if self.heat is not None:
            ranked = sorted((c for c in self.observation.legal_actions if self.heat[c] > 0),
                            key=lambda c: -self.heat[c])[:6]
            self.label(f"Highest {self.kind}", (x, y + 70), MUTED, self.small_font)
            for i, c in enumerate(ranked):
                self.label(f"{label(c, self.config):>4}   {100 * self.heat[c]:5.1f}%",
                           (x, y + 94 + 24 * i), TEXT, self.small_font)

    def run(self, delay_ms: int = 600):
        """Watch until the window closes (returns False) or M is pressed (True)."""
        self.running = True
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                now = pygame.time.get_ticks()
                if self.auto and now >= self.next_auto:
                    self.step()
                    self.next_auto = now + delay_ms
                if self.running:
                    self.render()
                    self.clock.tick(60)
        finally:
            self.save_solved()
            if not self.go_menu:
                pygame.quit()
        return self.go_menu


def main(argv=None):
    parser = argparse.ArgumentParser(description="Watch an agent play Battleship.")
    parser.add_argument("--agent", choices=sorted(AGENTS), default="belief")
    parser.add_argument("--model", help="watch a trained DQN checkpoint (.pt); its board is "
                                        "the one it was trained on (needs --extra dqn)")
    parser.add_argument("--board", choices=("mini", "classic"), default="mini")
    parser.add_argument("--no-reveal", action="store_true",
                        help="sinking a ship does not reveal its cells")
    parser.add_argument("--seed", type=int, default=0, help="which hidden board to start on")
    parser.add_argument("--delay", type=int, default=700, help="auto-play ms per shot")
    parser.add_argument("--step", "--manual", dest="step", action="store_true",
                        help="one shot at a time: Space, Right or a click on the board fires "
                             "the next shot (the default with --show q or i)")
    parser.add_argument("--auto", action="store_true",
                        help="play by itself even with --show q or i")
    parser.add_argument("--network", action="store_true",
                        help="with --model: start inside the network (the S view)")
    parser.add_argument("--show", choices=("p", "q", "i"), default="p",
                        help="p: P(ship) on each square; q: Q*, the expected shots left; "
                             "i: information gain in bits (POMDP agents on 4 x 4)")
    args = parser.parse_args(argv)
    if args.model:
        if args.show == "i":
            parser.error("--show i needs a POMDP agent; a DQN shows its Q with --show q")
        from .dqn import DQNAgent
        agent = DQNAgent.load(args.model)
        net = agent.model.net
        window = "2x2 blocks" if net.blocks else f"{net.kernel}x{net.kernel} windows"
        name = f"DQN: {net.layers} layers of {window}"
        step_mode = args.step or (args.show == "q" and not args.auto)
        app = WatchApp(agent.board, name, args.seed, show=args.show,
                       step_mode=step_mode or args.network, agent=agent)
        if args.network:
            app.toggle_network()
        app.run(args.delay)
        return
    base = MINI if args.board == "mini" else CLASSIC
    config = GameConfig(base.size, base.fleet, reveal_sunk_cells=not args.no_reveal)
    if args.agent in ("optimal", "rollout", "infogain") and args.board == "classic":
        parser.error(f"--agent {args.agent} needs the exact belief; use --board mini")
    pomdp = ("belief", "rollout", "optimal", "infogain")
    if args.show != "p" and (args.board == "classic" or args.agent not in pomdp):
        parser.error(f"--show {args.show} needs a POMDP agent ({', '.join(pomdp)}) on --board mini")
    solving = args.agent in ("optimal", "rollout") or args.show != "p"
    if solving and not planning._cache_path(config).exists():
        print("Solving the belief-state MDP for this board (about 10 s; saved for next time)...")
    step_mode = args.step or (args.show != "p" and not args.auto)
    WatchApp(config, args.agent, args.seed, show=args.show, step_mode=step_mode).run(args.delay)


if __name__ == "__main__":
    main()
