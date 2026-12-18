"""三维自由基座双足机器人。PPO 在周期关节参考上学习残差。"""
from math import acos, atan2, cos, exp, pi, sin
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .trajectory import PERIOD, TARGET_SPEED, foot_path

FRAME_SKIP = 5  # 0.004 s × 5 = 0.02 s
EPISODE_STEPS = 500


def reference(phase: float) -> np.ndarray:
    """一个周期两步。以髋为原点，用等长二连杆逆解生成关节角（rad）。"""
    roll = 0.035 * sin(2 * pi * phase)
    joints = []
    for t in (phase, (phase + 0.5) % 1):
        x, height = foot_path(t)
        # 大腿、小腿各长 0.34 m，髋踝垂直距离留出屈膝余量。
        z = 0.64 - height
        knee = 2 * acos((x * x + z * z) ** 0.5 / 0.68)
        hip = -atan2(x, z) - knee / 2
        joints.extend([0, roll, hip, knee, -hip - knee, -roll])
    arm = -0.24 * cos(2 * pi * phase)
    return np.array([*joints, arm, -arm])


POSES = np.array([reference(i / PERIOD) for i in range(PERIOD)])


class HumanoidWalkEnv(gym.Env):
    """X 向前，Y 向左。自由基座无外加驱动力。"""

    def __init__(self, robot="biped"):
        if robot == "biped":
            self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("biped.xml")))
            self.poses = POSES
            n_actions = self.model.nu
            foot_link = "foot"
            self.nominal_height = 0.7
        elif robot == "g1":
            from .g1 import PELVIS_HEIGHT, load_g1

            self.model, self.poses = load_g1(PERIOD)
            n_actions = 12
            foot_link = "ankle_roll_link"
            self.nominal_height = PELVIS_HEIGHT
        else:
            raise ValueError(f"未知机器人 {robot!r}")
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * FRAME_SKIP
        self.ground = self.model.geom("ground").id
        self.feet = [self.model.body(f"{side}_{foot_link}").id for side in ("left", "right")]
        self.action_space = spaces.Box(-1.0, 1.0, (n_actions,), dtype=np.float32)
        obs_size = 15 + 2 * self.model.nu + n_actions
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_size,), dtype=np.float32)
        self.residual = np.zeros(n_actions)

    def _observation(self):
        q, v = self.data.qpos, self.data.qvel
        angle = 2 * pi * self.phase / PERIOD
        # 省略绝对前进距离，保留横向偏移和姿态四元数的向量部分。
        return np.concatenate((
            [sin(angle), cos(angle), q[1] * 3, (q[2] - self.nominal_height) * 10],
            q[4:7] * 5, v[:6], (q[7:] - self.poses[self.phase]) * 4, v[6:] * 0.25,
            self.residual, self.contacts,
        )).astype(np.float32)

    def _contacts(self):
        # G1 每脚有四个碰撞球，只统计它们与地面的接触，排除自碰撞。
        geoms = self.data.contact.geom
        # 两个模型均为平面地面，MuJoCo 把 plane 放在接触对的首位。
        others = geoms[geoms[:, 0] == self.ground, 1]
        bodies = self.model.geom_bodyid[others]
        return tuple(bool(np.any(bodies == foot)) for foot in self.feet)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.steps = 0
        self.phase = int(self.np_random.integers(2)) * (PERIOD // 2)
        self.data.qpos[7:] = self.poses[self.phase] + self.np_random.uniform(-0.008, 0.008, self.model.nu)
        self.data.ctrl[:] = self.poses[self.phase]
        self.residual.fill(0)
        mujoco.mj_forward(self.model, self.data)
        self.contacts = self._contacts()
        return self._observation(), {}

    def step(self, action):
        self.steps += 1
        self.phase = (self.phase + 1) % PERIOD
        # 一阶滤波后最多修正 ±0.18 rad，由 XML 中的位置伺服器限力执行。
        delta = np.clip(action, -1, 1) - self.residual
        self.residual += 0.35 * delta
        self.data.ctrl[:] = self.poses[self.phase]
        self.data.ctrl[:self.residual.size] += 0.18 * self.residual
        mujoco.mj_step(self.model, self.data, nstep=FRAME_SKIP)
        self.contacts = self._contacts()
        q, v = self.data.qpos, self.data.qvel
        tilt = q[4] ** 2 + q[5] ** 2  # 骨盆竖轴倾角一半的正弦平方
        expected = (False, True) if self.phase < PERIOD // 2 else (True, False)
        reward = (
            1.5 * exp(-4 * (v[0] - TARGET_SPEED) ** 2)
            + exp(-35 * tilt - 12 * q[6] ** 2)
            + 0.5 * exp(-8 * q[1] ** 2 - 2 * v[1] ** 2)
            + 0.4 * (self.contacts == expected)
            - 0.3 * (not any(self.contacts))
            - 0.1 * np.mean(delta ** 2)
            - 0.1 * np.mean(self.residual ** 2)
        )
        fallen = bool(q[2] < 0.52 or tilt > 0.12)
        return self._observation(), float(reward), fallen, self.steps >= EPISODE_STEPS, {}
