import unittest

import numpy as np
from stable_baselines3.common.env_checker import check_env

from humanoid_walk.env import EPISODE_STEPS, POSES, HumanoidWalkEnv


class HumanoidWalkTest(unittest.TestCase):
    def setUp(self):
        self.env = HumanoidWalkEnv()
        self.addCleanup(self.env.close)

    def test_sb3_and_actuator_order(self):
        check_env(self.env)
        model = self.env.model
        addresses = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        np.testing.assert_array_equal(addresses, np.arange(7, model.nq))
        low, high = model.actuator_ctrlrange.T
        self.assertTrue(np.all((POSES >= low) & (POSES <= high)))

    def test_seed_and_zero_residual(self):
        obs, _ = self.env.reset(seed=42)
        self.env.step(np.ones(self.env.action_space.shape))
        repeated, _ = self.env.reset(seed=42)
        np.testing.assert_array_equal(obs, repeated)
        self.env.step(np.zeros(self.env.action_space.shape))
        np.testing.assert_array_equal(self.env.data.ctrl, POSES[self.env.phase])
        self.assertAlmostEqual(self.env.data.time, self.env.dt)

    def test_timeout_and_fall_are_distinct(self):
        action = np.zeros(self.env.action_space.shape)
        self.env.reset(seed=0)
        self.env.steps = EPISODE_STEPS - 1
        _, _, terminated, truncated, _ = self.env.step(action)
        self.assertFalse(terminated)
        self.assertTrue(truncated)

        self.env.reset(seed=0)
        self.env.data.qpos[3:7] = [0, 1, 0, 0]
        _, _, terminated, truncated, _ = self.env.step(action)
        self.assertTrue(terminated)
        self.assertFalse(truncated)


if __name__ == "__main__":
    unittest.main()
