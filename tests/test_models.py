"""The registry of players the game offers (battleship/models.py)."""

import pytest

from battleship import CLASSIC, MINI, models, play_solo


# --- the list of players ------------------------------------------------------------

@pytest.mark.parametrize("config", [MINI, CLASSIC], ids=["4x4", "10x10"])
def test_every_player_has_a_unique_key_and_the_builtin_ones_are_there(config):
    found = models.choices(config)
    keys = [c.key for c in found]
    assert len(keys) == len(set(keys))
    assert {"you", "random", "hunt", "density", "belief"} <= set(keys)
    assert found[0].human
    for choice in found:
        assert choice.available or choice.problem            # greyed out says why


def test_planners_that_need_the_exact_belief_are_greyed_out_on_10x10():
    rollout = models.find(CLASSIC, "rollout")
    assert not rollout.available and "4 × 4" in rollout.problem
    assert models.find(MINI, "optimal").available


@pytest.mark.parametrize("config", [MINI, CLASSIC], ids=["4x4", "10x10"])
def test_every_available_player_plays_a_legal_game(config):
    for choice in models.choices(config):
        if choice.human or not choice.available or choice.slow:
            continue
        if config == CLASSIC and choice.key == "belief":
            continue                                          # ~3 s a game; covered elsewhere
        record = play_solo(choice.make(), config, seed=1)
        assert record.num_shots <= config.num_cells, choice.key


def test_models_without_a_saved_file_are_offered_greyed_out(tmp_path, monkeypatch):
    for name in ("DQN_DIR", "WINDOWS_DIR", "Q_TABLE_DIR", "BELIEF_Q_DIR", "Q_10X10_DIR",
                 "Q_MODELS_DIR"):
        monkeypatch.setattr(models, name, tmp_path / name)
    found = {c.key: c for c in models.choices(MINI)}
    for key in ("dqn", "q:board", "q:belief"):
        assert not found[key].available and "train" in found[key].problem
    assert "q:opponent" not in found          # nothing to train it into: only the saved one


def test_your_own_belief_q_shows_the_score_of_the_seed_it_loads(tmp_path, monkeypatch):
    import shutil
    shutil.copy(models.ROOT / "results" / "belief_q" / "curve.csv", tmp_path)   # seeds 0, 1, 2
    shutil.copy(models.Q_MODELS_DIR / "belief_q" / "seed_0.json.gz", tmp_path)
    monkeypatch.setattr(models, "BELIEF_Q_DIR", tmp_path)
    found = {c.key: c for c in models.choices(MINI)}
    assert found["q:belief"].shots == pytest.approx(8.9318)          # seed 0's row, not seed 2's
    assert models._last(tmp_path / "curve.csv", "exact_shots") == pytest.approx(8.9545)


def test_the_q_tables_kept_in_git_play_with_no_training_of_your_own(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "BELIEF_Q_DIR", tmp_path)     # a fresh clone: no results/belief_q
    monkeypatch.setattr(models, "Q_TABLE_DIR", tmp_path)      # ... and no q_learning/artifacts
    found = {c.key: c for c in models.choices(MINI)}
    raw = [key for key in found if key.startswith("q:rerun_")]
    assert raw == ["q:rerun_1k", "q:rerun_10k", "q:rerun_100k", "q:rerun_1m"]
    assert all(found[key].available for key in raw) and "q:board" not in found
    assert found["q:rerun_1m"].shots == pytest.approx(10.5909, abs=1e-4) and found["q:rerun_1m"].slow
    assert found["q:belief"].available and found["q:belief"].shots == pytest.approx(8.9318)
    assert found["q:opponent"].available
    assert "q:opponent" not in {c.key for c in models.choices(CLASSIC)}       # 4 x 4 only


def test_opponent_q_shows_its_exact_score_on_random_placements():
    from battleship.belief import Belief

    agent = models.find(MINI, "q:opponent").make()
    layouts = len(Belief.prior(MINI))
    assert agent.exact_value([1 / layouts] * layouts) == pytest.approx(models.OPPONENT_Q_UNIFORM,
                                                                       abs=5e-4)


def test_dqn_runs_are_named_and_use_the_reported_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "DQN_DIR", tmp_path)
    monkeypatch.setattr(models, "WINDOWS_DIR", tmp_path / "none")
    for run in ("classic_board_s0", "classic_residual_s0", "classic_density-parity_s0",
                "mini_board_lr1e-4_s0", "mini_board_s0", "mini_board_s1", "mini_board_s2"):
        (tmp_path / run).mkdir()
        for name in ("best.pt", "final.pt"):
            (tmp_path / run / name).write_bytes(b"")
    classic = {c.key: c for c in models.choices(CLASSIC) if c.key.startswith("dqn:")}
    assert list(classic) == ["dqn:classic_board_s0", "dqn:classic_residual_s0",
                             "dqn:classic_density-parity_s0"]          # A, C, D
    assert classic["dqn:classic_density-parity_s0"].name == "DQN-D: density + parity"
    mini = [c for c in models.choices(MINI) if c.key.startswith("dqn:")]
    assert [c.name for c in mini] == ["DQN-A: board only", "DQN-A: board only (lr 1e-4)"]   # seed 0 only
    assert models._reported_checkpoint("classic", "residual") == "final.pt"
    assert models._reported_checkpoint("classic", "density") == "best.pt"
    assert models._reported_checkpoint("mini", "board") == "final.pt"


def test_the_2x2_window_dqns_are_offered_on_their_own_board():
    mini = {c.key: c for c in models.choices(MINI)}
    classic = {c.key: c for c in models.choices(CLASSIC)}
    small = mini["dqn:windows_4x4/C_s0"]
    assert small.name == "DQN-A: board only (2x2 windows)"
    assert "17,826 weights" in small.detail and small.shots_note == "exact"
    board = classic["dqn:windows_10x10/A_2x2x4_lr1e-4_t2000_s0"]
    density = classic["dqn:windows_10x10/B_2x2x4_s0"]
    assert board.shots_note == density.shots_note == "2,000 test boards"
    assert board.shots == pytest.approx(50.1, abs=0.01)
    assert density.shots == pytest.approx(45.2, abs=0.01)
    assert not any(k.startswith("dqn:windows_10x10") for k in mini)
    assert not any(k.startswith("dqn:windows_4x4") for k in classic)
    for config, choice in ((MINI, small), (CLASSIC, board), (CLASSIC, density)):
        if choice.available:
            agent = choice.make()
            assert agent.model.net.kernel == 2
            assert play_solo(agent, config, seed=1).num_shots <= config.num_cells


def test_every_learned_or_fixed_player_has_its_average_shots():
    for config in (MINI, CLASSIC):
        for choice in models.choices(config):
            if choice.available and not choice.human:
                assert choice.shots is not None and choice.shots_note, choice.key
    assert models.find(MINI, "optimal").shots == pytest.approx(8.746)
