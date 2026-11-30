"""Pygame front end for playing Battleship by hand.

    uv run battleship_4x4.py                     # 4 x 4
    uv run python -m battleship.ui --board classic   # 10 x 10
    uv run battleship_4x4.py --agent belief      # watch the POMDP agent play instead

The board is drawn as open sea with ships and pegs (battleship/art.py), in the
colors and type of battleship/theme.py.
"""

import argparse

import pygame

from .config import CLASSIC, MINI, label
from .env import BattleshipEnv, CellState, Result

from . import theme as t
from .art import BoardArt

# Older names other screens import; the values live in battleship/theme.py.
BG, PANEL, TEXT, MUTED, ACCENT = t.BG, t.SURFACE, t.TEXT, t.MUTED, t.ACCENT


class BoardApp:
    WIDTH, HEIGHT = 520, 740
    GRID_LEFT, GRID_TOP, GRID_SIZE = 84, 196, 380

    def __init__(self, config=MINI):
        pygame.display.init()
        pygame.font.init()
        t.reset()
        self.config = config
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption(f'Battleship - {config.size} x {config.size}')
        self.clock = pygame.time.Clock()
        self.title_font = t.font(t.DISPLAY, True)
        self.font = t.font(t.BODY)
        self.small_font = t.font(t.LABEL)
        self.button_font = t.font(t.LABEL + 1, True)
        self.art = BoardArt(config, self.GRID_LEFT, self.GRID_TOP, self.GRID_SIZE)
        self.pitch = self.art.pitch
        self.cells = self.art.cells
        self.new_game_button = pygame.Rect(40, 668, 440, 46)
        self.game = BattleshipEnv(config)
        self.observation = self.game.observation()
        self.message = 'Click a square to fire.'
        self.fresh = None                   # (cell, time fired, hit) for the splash
        self.running = False

    def restart(self):
        self.observation = self.game.reset()
        self.message = 'Click a square to fire.'
        self.fresh = None

    def fire(self, action):
        if action not in self.game.legal_actions():
            return
        self.observation, _, done, shot = self.game.step(action)
        feedback = {Result.MISS: 'Miss', Result.HIT: 'Hit!',
                    Result.SUNK: f'Ship sunk! Length: {shot.sunk_length}.'}
        self.message = f'{label(action, self.config)}: {feedback[shot.result]}'
        self.fresh = (action, pygame.time.get_ticks(), shot.result is not Result.MISS)
        if done:
            self.message = f'All ships sunk! You took {self.observation.num_shots} shots.'

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_r:
                self.restart()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.new_game_button.collidepoint(event.pos):
                self.restart()
            else:
                for action, rect in enumerate(self.cells):
                    if rect.collidepoint(event.pos):
                        self.fire(action)
                        break

    def draw_buttons(self, new_game_text, mouse=None):
        mouse = mouse or pygame.mouse.get_pos()
        t.button(self.screen, self.new_game_button, new_game_text, mouse)

    def label(self, text, position, color=TEXT, font=None, center=False):
        surface = (font or self.font).render(text, True, color)
        rect = surface.get_rect(center=position) if center else surface.get_rect(topleft=position)
        self.screen.blit(surface, rect)

    def status_line(self, position, extra=''):
        """Shots and ships afloat in one sentence: "Shot 5 · 1 of 2 ships afloat"."""
        obs, fleet = self.observation, len(self.config.fleet)
        afloat = len(obs.remaining_ship_lengths)
        words = f'Shot {obs.num_shots}  ·  {afloat} of {fleet} ships afloat' + extra
        t.text(self.screen, words, position, t.TEXT, t.TITLE, True)

    def fresh_shot(self):
        if self.fresh is None:
            return None
        cell, fired, hit = self.fresh
        return cell, pygame.time.get_ticks() - fired, hit

    def draw_legend(self, y):
        """Peg key under the board."""
        x = self.GRID_LEFT
        for state, words in ((CellState.MISS, 'Miss'), (CellState.HIT, 'Hit'),
                             (CellState.SUNK, 'Sunk')):
            rect = pygame.Rect(x, y, 26, 26)
            pygame.draw.rect(self.screen, t.SEA, rect, border_radius=t.RADIUS_SM)
            cx, cy = rect.center
            if state is CellState.MISS:
                pygame.draw.circle(self.screen, t.PEG, (cx, cy), 4)
            else:
                if state is CellState.SUNK:                # a red peg on a scorched hull
                    pygame.draw.rect(self.screen, t.SCORCHED, rect.inflate(-4, -10),
                                     border_radius=6)
                pygame.draw.circle(self.screen, t.HIT_RIM, (cx, cy), 7)
                pygame.draw.circle(self.screen, t.HIT, (cx, cy), 5)
            t.text(self.screen, words, (x + 34, cy), t.MUTED, t.LABEL, anchor='midleft')
            x += 110

    def render(self):
        size, fleet = self.config.size, self.config.fleet
        observation = self.observation
        s, mouse = self.screen, pygame.mouse.get_pos()
        s.fill(BG)
        t.text(s, 'Battleship', (40, 24), t.TEXT, t.DISPLAY, True)
        t.text(s, f'{size} × {size}  ·  ships of length {", ".join(map(str, fleet))}  ·  '
                  f'find and sink them all', (40, 64), MUTED, t.LABEL)
        remaining = len(observation.remaining_ship_lengths)
        self.status_line((40, 112))
        legal = set(self.game.legal_actions())
        hover = self.art.cell_at(mouse)
        hover = hover if hover in legal and remaining else None
        self.art.draw(s, observation.board, self.game._layout, pygame.time.get_ticks(),
                      hover=hover, fresh=self.fresh_shot())
        done = not observation.remaining_ship_lengths
        t.text(s, self.message, (self.WIDTH // 2, 598), ACCENT if done else TEXT, t.BODY,
               done, 'center', width=self.WIDTH - 80)
        self.draw_legend(624)
        self.draw_buttons('New game  (R)', mouse)
        pygame.display.flip()

    def run(self):
        self.running = True
        try:
            while self.running:
                for event in pygame.event.get():
                    self.handle_event(event)
                if self.running:
                    self.render()
                    self.clock.tick(60)
        finally:
            pygame.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Play Battleship by hand, or watch an agent '
                                                 'play with --agent (see battleship/watch.py).')
    parser.add_argument('--board', choices=('mini', 'classic'), default='mini')
    parser.add_argument('--agent', help='watch this agent instead, e.g. belief or optimal')
    args, rest = parser.parse_known_args(argv)
    if args.agent:
        from . import watch
        watch.main(['--agent', args.agent, '--board', args.board, *rest])
        return
    if rest:
        parser.error(f'unrecognized arguments: {" ".join(rest)}')
    BoardApp(MINI if args.board == 'mini' else CLASSIC).run()


if __name__ == '__main__':
    main()
