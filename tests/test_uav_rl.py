"""Unit tests for UAVHoverEnv and GaussianPolicyAgent."""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_rl import GaussianPolicyAgent, UAVHoverEnv


class TestUAVRL(unittest.TestCase):
    def test_env_reset_and_step(self) -> None:
        env = UAVHoverEnv()
        obs = env.reset(seed=0)
        self.assertEqual(obs.shape, (2,))
        next_obs, reward, done = env.step(0.0)
        self.assertEqual(next_obs.shape, (2,))
        self.assertIsInstance(reward, float)
        self.assertFalse(done)

    def test_policy_learns_positive_hover_gains(self) -> None:
        env = UAVHoverEnv(target_z=2.0)
        agent = GaussianPolicyAgent(obs_dim=2, lr=0.03, gamma=0.98, sigma=0.3, seed=42)

        early_returns = []
        late_returns = []
        for ep in range(100):
            obs = env.reset(seed=ep)
            obs_l, act_l, rew_l = [], [], []
            done = False
            while not done:
                act = agent.act(obs)
                nobs, r, done = env.step(act)
                obs_l.append(obs)
                act_l.append(act)
                rew_l.append(r)
                obs = nobs
            ret = agent.update(obs_l, act_l, rew_l)
            if ep < 15:
                early_returns.append(ret)
            elif ep >= 85:
                late_returns.append(ret)

        self.assertGreater(np.mean(late_returns), np.mean(early_returns))


if __name__ == "__main__":
    unittest.main()
