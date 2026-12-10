"""Local, frozen-policy demo using unmodified GitHub agent implementations.

No training and no network calls. Run: python3 demo.py
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if sys.version_info < (3, 12):
    raise SystemExit("Use Python 3.12+: /opt/miniconda3/bin/python3.14 demo.py")
sys.path.insert(0, str(ROOT / "vendor"))

from battleship import MINI, BattleshipEnv, all_layouts, label
from battleship.agents.belief_q import BeliefQAgent, _actions
from battleship.opponent_belief_q.agent import OpponentBeliefQAgent
from battleship.opponent_belief_q.raw_q_checkpoint import RawQCheckpointAgent
from battleship.q_learning.Q_learning import QLearningAgent


def load_models(paths, historical=False):
    classes = [RawQCheckpointAgent if historical else QLearningAgent,
               BeliefQAgent, OpponentBeliefQAgent]
    result = []
    for name, cls, path in zip(("Raw-board Q", "Belief-state Q", "Opponent Belief Q"), classes, paths):
        if not path:
            raise ValueError(f"Missing checkpoint for {name}")
        model = cls.load(str(Path(path).expanduser()))
        model.training = False
        for row in model.q.values():
            if any(not math.isfinite(v) for v in row.values()):
                raise ValueError(f"Non-finite Q value in {name}")
        result.append(model)
    return result


def rollout(agent, layout, seed):
    """Snapshot Q values AFTER select_shot synchronizes pending belief updates.

    Call select_shot exactly once per step, preserving the repository tie rule.
    The hidden layout is passed only to the environment, never to the policy.
    """
    env = BattleshipEnv(MINI)
    obs = env.reset(layout=layout)
    agent.training = False
    agent.new_game(MINI, random.Random(seed))
    frames = []
    while not env.done:
        action = agent.select_shot(obs)
        if isinstance(agent, BeliefQAgent):
            layouts, fired = agent.plan.state(agent.belief)
            key = agent.plan._key(layouts, fired)
            legal = _actions(agent.plan, layouts, fired)
            row, default = agent.q.get(key, {}), agent.initial
            support = layouts.bit_count()
            probabilities = agent.belief.occupancy()
        else:
            key = QLearningAgent.state(obs)
            row = agent.q.get(key, {})
            default = agent.initial if isinstance(agent, RawQCheckpointAgent) else agent.default(obs)
            legal = obs.legal_actions
            support, probabilities = None, None
        frames.append({
            "board": [c.value for c in obs.board], "shots": obs.num_shots,
            "remaining": list(obs.remaining_ship_lengths), "next": action,
            "nextLabel": label(action, MINI), "done": False,
            "support": support, "states": len(agent.q),
            "values": {str(c): {"q": row.get(c, default), "learned": c in row}
                       for c in legal},
            "occupancy": probabilities,
            "history": [{"label": label(s.cell, MINI), "result": s.result.value}
                        for s in obs.history],
        })
        result = env.step(action)
        agent.observe(obs, action, result)
        obs = result.observation
    # Frozen agents have no terminal learning; no synthetic record is necessary.
    frames.append({"board": [c.value for c in obs.board], "shots": obs.num_shots,
                   "remaining": [], "next": None, "done": True, "values": {},
                   "support": 1, "states": len(agent.q),
                   "history": [{"label": label(s.cell, MINI), "result": s.result.value}
                               for s in obs.history]})
    return frames


class DemoHandler(BaseHTTPRequestHandler):
    models = None
    model_names = None
    historical = False

    def send_json(self, value, status=200):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            self.send_json({"loaded": self.models is not None, "models": self.model_names,
                            "historical": self.historical})
        elif path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write((ROOT / "index.html").read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        # Reject cross-origin writes; this server reads user-supplied local paths.
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            self.send_json({"error": "Cross-origin requests are disabled"}, 403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(length))
            if self.path == "/api/models":
                paths = [body.get(k, "").strip() for k in ("raw", "belief", "opponent")]
                historical = bool(body.get("historical", False))
                models = load_models(paths, historical)
                type(self).models = models
                type(self).model_names = [Path(p).name for p in paths]
                type(self).historical = historical
                self.send_json({"loaded": True, "models": self.model_names})
            elif self.path == "/api/game":
                if self.models is None:
                    raise ValueError("Load all three trained checkpoints first")
                index, seed = int(body.get("layout", 0)), int(body.get("seed", 0))
                layouts = list(all_layouts(MINI))
                if not 0 <= index < len(layouts):
                    raise ValueError("Layout index must be 0–263")
                layout = layouts[index]
                trajectories = [rollout(a, layout, seed) for a in self.models]
                self.send_json({"layout": index, "seed": seed,
                                "ships": [sorted(s.cells) for s in layout],
                                "trajectories": trajectories})
            else:
                self.send_error(404)
        except (ValueError, OSError, KeyError, TypeError) as error:
            self.send_json({"error": str(error)}, 400)
        except Exception as error:
            self.log_error("%s: %s", type(error).__name__, error)
            self.send_json({"error": f"{type(error).__name__}: {error}"}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--raw")
    parser.add_argument("--belief")
    parser.add_argument("--opponent")
    parser.add_argument("--historical-raw", action="store_true")
    args = parser.parse_args()
    # The completed local training run can be opened without re-entering paths.
    saved = ROOT / 'models' / 'checkin_seed0_1m'
    manifest = saved / 'manifest.json'
    if not any((args.raw, args.belief, args.opponent)) and manifest.exists():
        if json.loads(manifest.read_text()).get('status') == 'complete':
            args.raw = str(saved / 'raw/seed_0.json.gz')
            args.belief = str(saved / 'belief/seed_0.json.gz')
            args.opponent = str(saved / 'opponent/seed_0.json.gz')
    if any((args.raw, args.belief, args.opponent)):
        DemoHandler.models = load_models([args.raw, args.belief, args.opponent], args.historical_raw)
        DemoHandler.model_names = [Path(p).name for p in (args.raw, args.belief, args.opponent)]
        DemoHandler.historical = args.historical_raw
    server = HTTPServer(("127.0.0.1", args.port), DemoHandler)
    print(f"Q-learning demo: http://127.0.0.1:{args.port}", flush=True)
    print("Local only. Frozen evaluation; no training or GitHub uploads.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
