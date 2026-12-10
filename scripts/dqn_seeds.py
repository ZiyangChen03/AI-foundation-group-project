"""Learning curves of the DQN variants across training seeds.

    uv run scripts/dqn_seeds.py mini
    uv run scripts/dqn_seeds.py classic

Reads every results/dqn/<board>_<variant>_s<seed>/curve.csv (written by
scripts/train_dqn.py) and writes results/dqn/seeds_<board>.md and .svg: at each
evaluation, the mean over the seeds and the lowest and highest seed. All runs of
a variant use the same settings and the same budget of training games, so the
curves compare sample efficiency.

On 4x4 an evaluation plays all 264 layouts and the DQN is deterministic, so each
point is the exact expected number of shots. On 10x10 it is the mean over the
500 validation boards (seeds 100000+), not the test boards of the benchmark.
"""

import argparse
import csv
import json
import re
import statistics as st
from pathlib import Path

NAMES = {"board": "DQN-A (board)", "density": "DQN-B (+ density)", "residual": "DQN-C (residual)",
         "density-parity": "DQN-D (+ density and parity)", "parity": "DQN-E (+ parity)"}
COLORS = {"board": "#c0392b", "density": "#7f8c8d", "residual": "#8e44ad",
          "density-parity": "#1f5f8b", "parity": "#27ae60"}


def runs(root: Path, board: str, variant: str):
    """{seed: (curve rows, summary)} for the runs with the default settings."""
    found = {}
    for folder in root.glob(f"{board}_{variant}_s*"):
        match = re.fullmatch(rf"{re.escape(board)}_{re.escape(variant)}_s(\d+)", folder.name)
        if match and (folder / "curve.csv").exists():
            with (folder / "curve.csv").open(encoding="utf-8") as f:
                rows = [(int(r["games"]), float(r["eval_mean"])) for r in csv.DictReader(f)]
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            found[int(match[1])] = (rows, summary)
    return dict(sorted(found.items()))


def band(seed_runs):
    """Per evaluation index: (games, mean, lowest, highest) over the seeds."""
    curves = [rows for rows, _ in seed_runs.values()]
    length = min(len(c) for c in curves)
    out = []
    for k in range(length):
        values = [c[k][1] for c in curves]
        games = round(st.mean(c[k][0] for c in curves), -3)    # runs stop a few games apart
        out.append((games, st.mean(values), min(values), max(values)))
    return out


def svg(series, board, width=640, height=360):
    left, right, top, bottom = 56, 16, 16, 44
    xs = [g for b in series.values() for g, *_ in b]
    ys = [v for b in series.values() for _, _, lo, hi in b for v in (lo, hi)]
    x0, x1 = 0, max(xs)
    y0, y1 = min(ys), max(ys)
    if board == "classic":                       # the untrained first point squashes the rest
        y1 = min(y1, 70)
    pad = (y1 - y0) * .05
    y0, y1 = y0 - pad, y1 + pad

    def px(g):
        return left + (g - x0) / (x1 - x0) * (width - left - right)

    def py(v):
        return top + (y1 - min(v, y1)) / (y1 - y0) * (height - top - bottom)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'font-family="sans-serif" font-size="12">',
             f'<rect width="{width}" height="{height}" fill="white"/>']
    for k in range(6):
        v = y0 + (y1 - y0) * k / 5
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e5e5e5"/>'
                     f'<text x="{left - 6}" y="{py(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.2f}</text>')
    for k in range(5):
        g = x1 * k / 4
        parts.append(f'<text x="{px(g):.1f}" y="{height - bottom + 16}" text-anchor="middle" fill="#555">'
                     f'{g / 1000:.0f}k</text>')
    parts.append(f'<text x="{(left + width - right) / 2}" y="{height - 8}" text-anchor="middle" fill="#333">'
                 f'training games</text>')
    parts.append(f'<text transform="translate(14 {(top + height - bottom) / 2}) rotate(-90)" '
                 f'text-anchor="middle" fill="#333">expected shots</text>')
    for i, (variant, b) in enumerate(series.items()):
        color = COLORS.get(variant, "#333")
        area = ([f"{px(g):.1f},{py(hi):.1f}" for g, _, _, hi in b]
                + [f"{px(g):.1f},{py(lo):.1f}" for g, _, lo, _ in reversed(b)])
        parts.append(f'<polygon points="{" ".join(area)}" fill="{color}" fill-opacity="0.15"/>')
        line = " ".join(f"{px(g):.1f},{py(m):.1f}" for g, m, _, _ in b)
        parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<rect x="{width - right - 210}" y="{top + 6 + 18 * i}" width="12" height="3" fill="{color}"/>'
                     f'<text x="{width - right - 192}" y="{top + 11 + 18 * i}" fill="#333">'
                     f'{NAMES.get(variant, variant)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("board", choices=("mini", "classic"))
    p.add_argument("--variants", nargs="+", default=["board", "density-parity"])
    p.add_argument("--root", type=Path, default=Path("results/dqn"))
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)

    found = {v: runs(args.root, args.board, v) for v in args.variants}
    found = {v: r for v, r in found.items() if r}
    if not found:
        p.error(f"no runs found in {args.root}")
    series = {v: band(r) for v, r in found.items()}
    digits = 3 if args.board == "mini" else 2
    what = ("4x4, all 264 layouts (exact expected shots)" if args.board == "mini"
            else "10x10, 500 validation boards")

    lines = [f"# DQN learning curves across seeds: {what}", "",
             "Mean over the seeds at each evaluation, with the lowest and highest seed.", "",
             "| Games | " + " | ".join(NAMES.get(v, v) for v in series) + " |",
             "|---:|" + "---:|" * len(series)]
    length = min(len(b) for b in series.values())
    for k in range(length):
        games = series[next(iter(series))][k][0]
        cells = [f"{b[k][1]:.{digits}f} ({b[k][2]:.{digits}f}–{b[k][3]:.{digits}f})" for b in series.values()]
        lines.append(f"| {games / 1000:.0f}k | " + " | ".join(cells) + " |")
    lines += ["", "| Variant | Seeds | Final, each seed | Final, mean ± std | Best seen, mean | Training minutes, each seed |",
              "|---|---:|---|---:|---:|---|"]
    for v, r in found.items():
        finals = [rows[-1][1] for rows, _ in r.values()]
        bests = [min(e for _, e in rows) for rows, _ in r.values()]
        times = ", ".join(f"{s['seconds'] / 60:.1f}" + (f" ({s['train']['device']})" if s["train"]["device"] else "")
                          for _, s in r.values())
        spread = f" ± {st.stdev(finals):.{digits}f}" if len(finals) > 1 else ""
        lines.append(f"| {NAMES.get(v, v)} | {len(r)} | "
                     + ", ".join(f"s{seed} {f:.{digits}f}" for seed, f in zip(r, finals))
                     + f" | {st.mean(finals):.{digits}f}{spread} | {st.mean(bests):.{digits}f} | {times} |")
    lines += ["", "Training time depends on the machine: a run whose device is not named was trained "
                  "before the device was recorded, on another computer."]
    text = "\n".join(lines)
    print(text)
    out = args.out or args.root / f"seeds_{args.board}"
    out.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    out.with_suffix(".svg").write_text(svg(series, args.board), encoding="utf-8")


if __name__ == "__main__":
    main()
