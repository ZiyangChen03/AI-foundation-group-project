"""Verify saved checkpoints and export a real three-agent demo replay."""
import hashlib
import json
from pathlib import Path
import random

from demo import (MINI, BeliefQAgent, OpponentBeliefQAgent, QLearningAgent,
                  all_layouts, rollout)
from battleship import play_solo
from battleship.opponents import FeatureHabit, border_cells

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'models/checkin_seed0_1m'


def main():
    manifest = json.loads((RUN / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise SystemExit('Wait for all training stages to complete.')
    layouts = list(all_layouts(MINI))
    truth = FeatureHabit('edges', border_cells, 1.0).distribution(MINI)
    report, trajectories = [], []
    for name, cls in [('raw', QLearningAgent), ('belief', BeliefQAgent),
                      ('opponent', OpponentBeliefQAgent)]:
        path = RUN / name / 'seed_0.json.gz'
        agent = cls.load(path)
        agent.training = False
        states = len(agent.q)
        initial_hash = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
        scores = []
        for layout in layouts:
            # Same layout, same policy seed: compare the UI adapter against
            # the original GitHub runner, not an alternative policy.
            replay = rollout(agent, layout, 0)
            original = play_solo(agent, MINI, layout=layout, agent_seed=0)
            assert [f['next'] for f in replay[:-1]] == [s.cell for s in original.shots]
            assert replay[-1]['shots'] == original.num_shots <= 16
            assert len(agent.q) == states
            scores.append(original.num_shots)
        trajectories.append(rollout(agent, layouts[0], 0))
        row = {'method': name, 'seed': 0, 'layouts': len(layouts), 'policy_seed': 0,
               'mean_uniform': sum(scores) / len(scores),
               'mean_edges': sum(p * s for p, s in zip(truth, scores)),
               'states': states, 'worst': max(scores), 'sha256': initial_hash,
               'note': 'One tie-breaking seed per layout; sampled policy values, not exact random-tie expectations.'}
        if name == 'belief':
            row['exact_uniform'] = agent.exact_value()
        elif name == 'opponent':
            row['exact_edges'] = agent.exact_value(truth)
        assert hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() == initial_hash
        report.append(row)
        print(json.dumps(row), flush=True)
        del agent
    output = {'checks': 'All 792 demo trajectories match the original runner shot for shot; legal completion; frozen table state counts and checkpoint hashes.',
              'models': report,
              'note': 'Single training seed for the demo. Uniform Q and opponent Q train on different distributions; opponent history is additional training data.'}
    (RUN / 'verification.json').write_text(json.dumps(output, indent=2))
    (RUN / 'example_replay.json').write_text(json.dumps({'layout': 0, 'seed': 0,
        'ships': [sorted(s.cells) for s in layouts[0]], 'trajectories': trajectories}, indent=2))


if __name__ == '__main__':
    main()
