"""Train the three demo models using the original GitHub command-line scripts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'models' / 'checkin_seed0_1m'


def main():
    RUN.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'vendor'))
    stages = [
        ('raw', ['-m', 'battleship.q_learning', 'train', '--episodes', '1000000',
                 '--seeds', '0', '--eval-every', '100000', '--protocol', 'all',
                 '--output', str(RUN / 'raw')]),
        ('belief', [str(ROOT / 'vendor/scripts/train_belief_q.py'), '--episodes', '1000000',
                    '--seeds', '0', '--every', '100000', '--jobs', '1',
                    '--output', str(RUN / 'belief')]),
        ('opponent', ['-m', 'battleship.opponent_belief_q.train', '--episodes', '1000000',
                      '--history-games', '1000', '--seeds', '0', '--every', '100000',
                      '--strength', '1.0', '--uniform-models', str(RUN / 'belief'),
                      '--output', str(RUN / 'opponent')]),
    ]
    manifest = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
                'seed': 0, 'episodes_per_model': 1000000, 'python': sys.version,
                'purpose': 'Single-seed check-in demonstration; not a new multi-seed benchmark.',
                'sources': json.loads((ROOT / 'SOURCES.json').read_text()), 'stages': []}

    def write():
        temp = RUN / 'manifest.tmp'
        temp.write_text(json.dumps(manifest, indent=2))
        temp.replace(RUN / 'manifest.json')

    write()
    for name, args in stages:
        command = [sys.executable, *args]
        stage = {'name': name, 'status': 'running', 'command': command,
                 'started_utc': datetime.now(timezone.utc).isoformat()}
        manifest['stages'].append(stage)
        write()
        print(f'Starting {name}', flush=True)
        started = time.monotonic()
        with (RUN / f'{name}.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT / 'vendor', env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        stage.update(status='complete' if result.returncode == 0 else 'failed',
                     returncode=result.returncode, wall_seconds=time.monotonic() - started)
        write()
        if result.returncode:
            manifest['status'] = 'failed'
            write()
            raise SystemExit(f'{name} failed; see {RUN / (name + ".log")}')
        checkpoint = RUN / name / 'seed_0.json.gz'
        stage['checkpoint'] = str(checkpoint.relative_to(ROOT))
        stage['bytes'] = checkpoint.stat().st_size
        stage['sha256'] = hashlib.file_digest(checkpoint.open('rb'), 'sha256').hexdigest()
        write()
        print(f'Completed {name}: {stage["wall_seconds"]:.0f}s, {stage["bytes"]:,} bytes', flush=True)
    manifest['status'] = 'complete'
    manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
    write()
    print(f'All three models saved in {RUN}', flush=True)


if __name__ == '__main__':
    main()
