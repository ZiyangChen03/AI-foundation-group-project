import pytest


@pytest.fixture(autouse=True)
def _planner_cache_in_tmp(tmp_path, monkeypatch):
    """The game client saves solved planner tables in .cache/planner/; tests
    write theirs to a temporary folder instead of the checkout."""
    from battleship import planning
    monkeypatch.setattr(planning, "CACHE_DIR", tmp_path / "planner-cache")
