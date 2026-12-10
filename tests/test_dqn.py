import random

import pytest

# PyTorch is an optional extra (`uv run --extra dqn pytest`); without it these
# tests are skipped and the rest of the suite still runs.
torch = pytest.importorskip("torch")
# ruff: noqa: E402  (the imports below must come after the skip above)

from battleship import CLASSIC, MINI, BattleshipEnv, GameConfig, all_layouts, play_solo
from battleship.agents import ProbabilityDensityAgent
from battleship.dqn import DQNAgent, NetConfig, QNet, TrainConfig, train
from battleship.dqn.train import eval_layouts, play_greedy
from battleship.dqn.vec_env import (VecBattleship, board_codes, density, normalized_density,
                                    remaining_counts)
from helpers import assert_public_only

NO_REVEAL = GameConfig(6, (3, 3, 2), reveal_sunk_cells=False)
CONFIGS = [MINI, CLASSIC, NO_REVEAL]


@pytest.mark.parametrize("config", CONFIGS)
def test_vector_games_match_the_environment(config):
    rng = random.Random(1)
    layouts = eval_layouts(config, 12, first_seed=40)
    vec = VecBattleship(config, layouts=layouts)
    envs = [BattleshipEnv(config) for _ in layouts]
    obs = [env.reset(layout=layout) for env, layout in zip(envs, layouts)]
    while not vec.done.all():
        active = ~vec.done
        actions = torch.zeros(vec.n, dtype=torch.long)
        for i in active.nonzero().flatten().tolist():
            actions[i] = rng.choice(obs[i].legal_actions)
        done = vec.step(actions, active)
        for i in active.nonzero().flatten().tolist():
            result = envs[i].step(int(actions[i]))
            obs[i] = result.observation
            assert bool(done[i]) == result.done
        for i, o in enumerate(obs):
            assert torch.equal(vec.board[i], board_codes(o))
            assert torch.equal(vec.remaining()[i], remaining_counts(o))
            assert int(vec.shots[i]) == o.num_shots


def test_vector_games_reject_a_repeated_shot():
    vec = VecBattleship(MINI, 2, seed=0)
    vec.step(torch.tensor([0, 0]))
    with pytest.raises(ValueError):
        vec.step(torch.tensor([0, 1]))


def test_random_layouts_follow_the_seed():
    a, b = VecBattleship(CLASSIC, 5, seed=3), VecBattleship(CLASSIC, 5, seed=3)
    assert torch.equal(a.ship_at, b.ship_at)


@pytest.mark.parametrize("config", CONFIGS)
def test_density_matches_the_probability_agent(config):
    agent = ProbabilityDensityAgent()
    rng = random.Random(2)
    for layout in eval_layouts(config, 6, first_seed=7):
        env = BattleshipEnv(config)
        obs = env.reset(layout=layout)
        while not env.done:
            mine = density(board_codes(obs)[None], remaining_counts(obs)[None], config)[0]
            assert mine.tolist() == [float(v) for v in agent.density(obs)]
            obs = env.step(rng.choice(obs.legal_actions)).observation


def test_normalized_density_peaks_at_one():
    vec = VecBattleship(CLASSIC, 3, seed=0)
    d = normalized_density(vec.board, vec.remaining(), CLASSIC)
    assert torch.allclose(d.amax(1), torch.ones(3))


@pytest.mark.parametrize("net", [NetConfig(8, 2), NetConfig(8, 2, use_density=True),
                                 NetConfig(8, 2, residual=1.0)])
def test_untrained_agent_plays_legal_games_from_public_information(net):
    torch.manual_seed(0)
    agent = DQNAgent(QNet(net), MINI)
    records = [play_solo(agent, MINI, layout=layout, agent_seed=0) for layout in all_layouts(MINI)]
    assert all(r.num_shots <= MINI.num_cells for r in records)
    assert_public_only(records)


def test_residual_network_starts_as_probability_density():
    agent = DQNAgent(QNet(NetConfig(8, 2, residual=1.0)), CLASSIC)
    env = BattleshipEnv(CLASSIC)
    obs = env.reset(seed=5)
    rng = random.Random(0)
    for _ in range(40):
        scores = ProbabilityDensityAgent().density(obs)
        best = max(scores[c] for c in obs.legal_actions)
        assert scores[agent.select_shot(obs)] == best
        obs = env.step(rng.choice(obs.legal_actions)).observation


def test_greedy_vector_play_matches_the_agent():
    torch.manual_seed(1)
    model = QNet(NetConfig(8, 2))
    layouts = list(all_layouts(MINI))[:30]
    agent = DQNAgent(model, MINI)
    expected = [play_solo(agent, MINI, layout=layout, agent_seed=0).num_shots for layout in layouts]
    assert play_greedy(model, MINI, layouts, "cpu").tolist() == expected


def test_short_training_run_learns_and_round_trips(tmp_path):
    layouts = list(all_layouts(MINI))
    tc = TrainConfig(games=3000, parallel=64, batch=64, learn_start=500, buffer=20_000,
                     eps_fraction=0.5, eval_every=1500, target_every=200, device="cpu")
    model, rows = train(MINI, NetConfig(16, 3), tc, layouts, log=lambda _: None)
    assert rows[-1]["games"] >= 3000
    assert rows[-1]["eval_mean"] < rows[0]["eval_mean"] - 1      # clearly better than untrained
    agent = DQNAgent(model, MINI)
    agent.save(tmp_path / "m.pt")
    again = DQNAgent.load(tmp_path / "m.pt")
    for layout in layouts[:20]:
        assert (play_solo(agent, MINI, layout=layout, agent_seed=0).num_shots
                == play_solo(again, MINI, layout=layout, agent_seed=0).num_shots)


@pytest.mark.parametrize("cuda, mps, expected", [(True, True, "cuda"), (False, True, "mps"),
                                                 (False, False, "cpu")])
def test_default_device_prefers_nvidia_then_apple_then_cpu(monkeypatch, cuda, mps, expected):
    from battleship.dqn.train import default_device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert default_device() == expected


def test_training_script_parses_true_false_options(monkeypatch, tmp_path):
    """A True/False option is --double / --no-double; "--double False" used to
    give True, because bool("False") is True."""
    import importlib.util
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_dqn.py"
    spec = importlib.util.spec_from_file_location("train_dqn_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = []

    def stop(config, net, tc, layouts, log=None, callback=None):
        seen.append(tc)
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "train", stop)
    for argv, expected in ((["--no-double"], False), (["--double"], True), ([], True)):
        with pytest.raises(KeyboardInterrupt):
            module.main(argv + ["--out", str(tmp_path)])
        assert seen[-1].double is expected
    with pytest.raises(SystemExit):                  # the old style is an error, not True
        module.main(["--double", "False", "--out", str(tmp_path)])


@pytest.mark.parametrize("config", CONFIGS)
def test_parity_map_marks_the_cells_hunt_target_parity_hunts_on(config):
    from battleship.agents import HuntTargetAgent
    from battleship.dqn.model import parity_map
    hunter = HuntTargetAgent(parity=True)
    rng = random.Random(3)
    for layout in eval_layouts(config, 4, first_seed=11):
        env = BattleshipEnv(config)
        obs = env.reset(layout=layout)
        while not env.done:
            plane = parity_map(board_codes(obs)[None], remaining_counts(obs)[None], config)[0]
            assert {c for c in range(config.num_cells) if plane[c] == 1} == set(hunter._hunt_cells(obs))
            obs = env.step(rng.choice(obs.legal_actions)).observation


@pytest.mark.parametrize("net", [NetConfig(8, 2, use_parity=True),
                                 NetConfig(8, 2, use_density=True, use_parity=True)])
def test_parity_networks_play_legal_games_and_round_trip(net, tmp_path):
    torch.manual_seed(0)
    agent = DQNAgent(QNet(net), CLASSIC)
    records = [play_solo(agent, CLASSIC, seed=s, agent_seed=0) for s in range(2)]
    assert all(r.num_shots <= CLASSIC.num_cells for r in records)
    agent.save(tmp_path / "p.pt")
    again = DQNAgent.load(tmp_path / "p.pt")
    assert again.model.net == net
    assert play_solo(again, CLASSIC, seed=0, agent_seed=0).num_shots == records[0].num_shots


def test_parity_variant_trains_on_4x4():
    layouts = list(all_layouts(MINI))
    tc = TrainConfig(games=2000, parallel=64, batch=64, learn_start=500, buffer=20_000,
                     eps_fraction=0.5, eval_every=1000, target_every=200, device="cpu")
    model, rows = train(MINI, NetConfig(16, 3, use_density=True, use_parity=True), tc, layouts,
                        log=lambda _: None)
    assert rows[-1]["eval_mean"] < rows[0]["eval_mean"] - 1
    assert play_greedy(model, MINI, layouts[:20], "cpu").shape == (20,)

def _view(net: NetConfig, size: int = 11) -> torch.Tensor:
    """Input squares that can change the centre square's advantage (size x size bools)."""
    model = QNet(net)
    with torch.no_grad():                    # positive weights: no ReLU is ever zero,
        for p in model.parameters():         # so the gradient's support is the full view
            p.fill_(0.1)
    x = torch.ones(1, net.in_planes, size, size, requires_grad=True)
    a = model.advantage(model.body(x))
    a[0, 0, size // 2, size // 2].backward()
    return x.grad[0].abs().sum(0) > 0


def _square(size: int, centre: int, half: int) -> torch.Tensor:
    view = torch.zeros(size, size, dtype=torch.bool)
    view[centre - half:centre + half + 1, centre - half:centre + half + 1] = True
    return view


@pytest.mark.parametrize("net, half", [(NetConfig(8, 4), 4), (NetConfig(8, 2), 2),
                                       (NetConfig(8, 4, kernel=2), 2),
                                       (NetConfig(8, 2, kernel=2), 1)])
def test_windows_see_a_centred_square(net, half):
    assert torch.equal(_view(net), _square(11, 5, half))


def test_two_by_two_windows_keep_the_board_size_and_fewer_weights():
    x = torch.zeros(3, 9, 4, 4)
    three, two = QNet(NetConfig(32, 4)), QNet(NetConfig(32, 4, kernel=2))
    assert two.body(x).shape == three.body(x).shape == (3, 32, 4, 4)
    count = lambda m: sum(p.numel() for p in m.body.parameters())
    assert count(two) < count(three)


@pytest.mark.parametrize("size", [4, 5])
def test_blocks_share_everything_but_their_own_input(size):
    torch.manual_seed(0)
    model = QNet(NetConfig(8, 3, blocks=True))
    x = torch.rand(2, 9, size, size)
    assert model.body(x).shape == (2, 8, size, size)
    x2 = x.clone()
    x2[:, :, 0, 0] += 1.0                    # change one square of the top-left block
    changed = (model.body(x2) - model.body(x)).abs().sum((0, 1)) > 0
    block = torch.zeros(size, size, dtype=torch.bool)
    block[:2, :2] = True
    assert not changed[~block].any()         # nothing outside that block moves


def test_checkpoints_without_window_fields_still_load(tmp_path):
    from dataclasses import asdict
    from battleship.dqn import model as qmodel
    model = QNet(NetConfig(8, 2))
    qmodel.save(tmp_path / "m.pt", model, MINI)
    data = torch.load(tmp_path / "m.pt", weights_only=True)
    for field in ("kernel", "blocks"):
        del data["net"][field]               # as saved before these options existed
    torch.save(data, tmp_path / "old.pt")
    loaded, _, _ = qmodel.load(tmp_path / "old.pt")
    assert asdict(loaded.net) == asdict(NetConfig(8, 2))


@pytest.mark.parametrize("net", [NetConfig(8, 4, kernel=2), NetConfig(8, 3, blocks=True)])
def test_window_variants_play_legal_games(net):
    agent = DQNAgent(QNet(net), MINI)
    for layout in list(all_layouts(MINI))[:5]:
        result = play_solo(agent, MINI, layout=layout)
        assert result.num_shots <= MINI.num_cells
