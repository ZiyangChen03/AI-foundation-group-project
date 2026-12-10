"""Checks of scripts/round_robin.py with two fast baselines."""
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path


def _script():
    script = Path(__file__).resolve().parents[1] / "scripts" / "round_robin.py"
    spec = importlib.util.spec_from_file_location("round_robin_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _InProcess:
    """Stands in for ProcessPoolExecutor so the matches run in this process."""

    def __init__(self, *args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, jobs):
        return map(fn, jobs)


def test_every_seed_is_played_from_both_seats(monkeypatch, tmp_path):
    module = _script()
    monkeypatch.setattr(module, "ProcessPoolExecutor", _InProcess)
    out = tmp_path / "rr"
    module.main(["random", "hunt-target+parity", "probability-density",
                 "--seeds", "3", "--jobs", "2", "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["matches"] == 3 * 6                       # 3 pairs x 3 seeds x 2 seatings
    assert all(summary["games"][a][b] == 6 for a in range(3) for b in range(3) if a != b)
    for a in range(3):
        for b in range(a + 1, 3):
            assert summary["wins"][a][b] + summary["wins"][b][a] == 6
    with (out / "matches.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # each pair and seed: both players shoot first once
    firsts = Counter((r["player_a"], r["player_b"], r["seed"], r["first"]) for r in rows)
    assert set(firsts.values()) == {1} and len(firsts) == 18
    # shots alternate and stop when the winner sinks the fleet: the loser fired at most as many
    for r in rows:
        shots = {r["player_a"]: int(r["shots_a"]), r["player_b"]: int(r["shots_b"])}
        loser = r["player_b"] if r["winner"] == r["player_a"] else r["player_a"]
        assert shots[loser] <= shots[r["winner"]]
    assert "±" in (out / "tournament.md").read_text(encoding="utf-8")
