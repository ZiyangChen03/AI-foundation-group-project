"""The Battleship game: title, mode select, player select, battle, results.

    uv run python -m battleship.game             # the full game
    uv run battleship                            # the same (or the old battleship_4x4.py)

Everything is drawn on one 960 x 720 canvas (``app.py``) by scenes:

    title.py       logo intro, then the four modes
    select.py      waters (4 x 4 or 10 x 10), then the player grid
    placement.py   deploy your fleet (You vs AI)
    splash.py      the VS screen; the AIs load while it plays
    battle.py      the battle, and Solo hunt
    lab.py         AI Lab: watch one AI and what it believes
    results.py     the results screens
    menus.py       pause and settings

``roster.py`` turns ``battleship/models.py`` into the players on the select
screen; ``match.py`` and ``battleship/analysis.py`` hold the game logic the
screens draw, with no pygame in them.
"""

from __future__ import annotations


def play(board: str | None = None, start: str = "title", agent: str | None = None,
         view: str = "p", seed: int = 0, sound: bool | None = None, config=None,
         agent_object=None, auto: bool = False, speed: str | None = None) -> None:
    """Open the game window. ``start``: "title", "solo" or "lab" (with ``agent``,
    a roster key such as "optimal"; ``agent_object`` and ``config`` override the
    roster's agent and board rules)."""
    from .app import GameApp
    from .session import LAB, SOLO, Session
    from .title import TitleScene

    app = GameApp(sound=sound, persist=True)
    if board:
        app.settings.board = board
    if speed:
        app.keep.setdefault("speed", app.settings.speed)    # for this run only: not saved
        app.settings.speed = speed
    title = TitleScene(app, skip_intro=start != "title")
    if start == "title":
        app.run(title)
        return
    session = Session(board=app.settings.board, seed=seed)
    title.session = session
    if start == "solo":
        from .battle import SoloScene
        session.mode = SOLO
        first = SoloScene(app, session)
    else:
        from . import roster
        from .lab import LabScene
        session.mode = LAB
        session.picks = [roster.find(session.board, agent or "belief"), None]
        first = LabScene(app, session, seed=seed, view=view, agent=agent_object, config=config)
        first.auto = auto
    app.stack = [title, first]
    app.run_stack()
