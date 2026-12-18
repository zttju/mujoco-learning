"""验证 G1 的姿态、动作范围和足底检测。"""

import unittest

import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env

from humanoid_walk.env import HumanoidWalkEnv, PERIOD


class G1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = HumanoidWalkEnv(robot="g1")
        cls.addClassCleanup(cls.env.close)

    def test_policy_and_actuators(self):
        env = self.env
        check_env(env)
        obs, _ = env.reset(seed=42)
        self.assertEqual(obs.shape, (85,))
        self.assertEqual(env.action_space.shape, (12,))
        self.assertEqual(env.model.nu, 29)
        env.step(np.ones(12))
        correction = env.data.ctrl - env.poses[env.phase]
        np.testing.assert_allclose(correction[:12], 0.35 * 0.18)
        np.testing.assert_array_equal(correction[12:], 0.0)
        low, high = env.model.actuator_ctrlrange.T
        self.assertTrue(np.all((env.poses >= low) & (env.poses <= high)))

    def test_reference_foot_clearance_and_contacts(self):
        env = self.env
        env.reset(seed=0)
        for phase, expected in [(PERIOD // 4, (False, True)), (3 * PERIOD // 4, (True, False))]:
            env.data.qpos[7:] = env.poses[phase]
            env.data.qpos[2] = env.nominal_height - 0.001
            mujoco.mj_forward(env.model, env.data)
            self.assertEqual(env._contacts(), expected)
            for foot, stance in zip(env.feet, expected):
                self.assertAlmostEqual(env.data.xpos[foot, 2], 0.034 if stance else 0.079)
                np.testing.assert_allclose(env.data.xmat[foot].reshape(3, 3), np.eye(3), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
