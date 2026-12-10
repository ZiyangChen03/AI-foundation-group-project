"""Checks of scripts/dqn_seeds.py on made-up runs (no PyTorch needed)."""
import importlib.util
import json
from pathlib import Path


def _script():
    script = Path(__file__).resolve().parents[1] / "scripts" / "dqn_seeds.py"
    spec = importlib.util.spec_from_file_location("dqn_seeds_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(root, name, curve, seconds=60, device="cpu"):
    folder = root / name
    folder.mkdir(parents=True)
    rows = ["games,eval_mean,eval_sem,train_mean,epsilon,loss,grad_steps,seconds"]
    rows += [f"{g},{v},0,0,0,0,0,0" for g, v in curve]
    (folder / "curve.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps({"seconds": seconds, "train": {"device": device}}),
                                         encoding="utf-8")


def test_curves_average_the_seeds_and_skip_other_settings(tmp_path):
    _run(tmp_path, "mini_board_s0", [(0, 14), (10012, 9.0)])
    _run(tmp_path, "mini_board_s1", [(0, 13), (9990, 10.0)])
    _run(tmp_path, "mini_board_lr1e-4_s0", [(0, 50), (10000, 50)])     # other settings: ignored
    _run(tmp_path, "mini_density-parity_s0", [(0, 14), (10000, 8.8)])
    out = tmp_path / "seeds"
    _script().main(["mini", "--root", str(tmp_path), "--out", str(out)])
    text = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "| 10k | 9.500 (9.000–10.000) | 8.800 (8.800–8.800) |" in text
    assert "s0 9.000, s1 10.000" in text and "50.000" not in text
    assert out.with_suffix(".svg").read_text(encoding="utf-8").startswith("<svg")
