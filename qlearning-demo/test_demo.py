"""Small integration checks for replay fidelity; never trains any agent."""
import copy
import random
import unittest

from demo import (MINI, BattleshipEnv, BeliefQAgent, OpponentBeliefQAgent,
                  QLearningAgent, all_layouts, rollout)


class ReplayChecks(unittest.TestCase):
    def test_frozen_legal_reproducible_replay(self):
        layouts = list(all_layouts(MINI))
        for agent in (QLearningAgent(), BeliefQAgent(),
                      OpponentBeliefQAgent([1.0] * len(layouts))):
            before = copy.deepcopy(agent.q)
            frames = rollout(agent, layouts[17], 5)
            self.assertEqual(frames, rollout(agent, layouts[17], 5))
            self.assertEqual(before, agent.q)
            self.assertFalse(agent.training)
            self.assertTrue(frames[-1]['done'])
            self.assertLessEqual(frames[-1]['shots'], 16)
            env = BattleshipEnv(MINI)
            env.reset(layout=layouts[17])
            for frame in frames[:-1]:
                obs = env.observation()
                self.assertEqual(frame['board'], [c.value for c in obs.board])
                action = frame['next']
                self.assertIn(action, obs.legal_actions)
                self.assertIn(str(action), frame['values'])
                self.assertEqual(frame['values'][str(action)]['q'],
                                 max(v['q'] for v in frame['values'].values()))
                env.step(action)
            self.assertTrue(env.done)

    def test_learned_q_is_displayed_from_correct_row(self):
        agent = QLearningAgent()
        key = agent.state(BattleshipEnv(MINI).observation())
        agent.q[key] = {7: -3.14159}
        frames = rollout(agent, list(all_layouts(MINI))[0], 0)
        self.assertEqual(frames[0]['next'], 7)
        self.assertEqual(frames[0]['values']['7'], {'q': -3.14159, 'learned': True})
        self.assertFalse(frames[0]['values']['0']['learned'])


if __name__ == '__main__':
    unittest.main()
