"""Unitree G1 29-DoF 的关节布局和双腿参考轨迹。"""

from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import root

from .trajectory import foot_path

SCENE = Path(__file__).resolve().parents[1] / "model/unitree_g1/walk.xml"
SIDES = ("left", "right")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
PELVIS_HEIGHT = 0.755


def load_g1(period):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    legs = [f"{side}_{name}_joint" for side in SIDES for name in LEG_JOINTS]
    addresses = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    if (model.nu != 29 or not np.array_equal(addresses, np.arange(7, 36))
            or [model.actuator(i).name for i in range(12)] != legs):
        raise ValueError("需要 Menagerie G1 29 自由度模型，关节和执行器顺序须与 g1.xml 一致")
    # 调整双腿位置伺服的速度反馈增益（髋俯仰、髋侧摆、髋偏航、膝、踝俯仰、踝侧摆）
    # 提高踝关节阻尼，保留上游模型的位置增益、关节限位与力矩上限。
    model.actuator_biasprm[:12, 2] = -np.tile([28, 28, 12, 22, 16, 12], 2)
    model.qpos0[2] = PELVIS_HEIGHT
    return model, reference_poses(model, period)


def reference_poses(model, period):
    """预先求解每个相位的腿部逆运动学，训练步内只查表。"""
    data = mujoco.MjData(model)
    poses = np.tile(model.key("stand").ctrl, (period, 1))
    for leg, side in enumerate(SIDES):
        foot = model.body(f"{side}_ankle_roll_link").id
        start = 6 * leg
        shoulder = model.actuator(f"{side}_shoulder_pitch_joint").id

        def error(angles):
            data.qpos[7 + start:13 + start] = angles
            mujoco.mj_kinematics(model, data)
            # 踝滚转连杆的原点在鞋底上方 35 mm，要求足底水平、朝向 +X。
            return np.concatenate((data.xpos[foot] - target, data.xquat[foot, 1:]))

        guess = [-0.35, 0, 0, 0.7, -0.35, 0]
        for i, pose in enumerate(poses):
            phase = i / period
            t = (phase + leg * 0.5) % 1
            x, lift = foot_path(t)
            y = (0.075 if leg == 0 else -0.075) + 0.025 * sin(2 * pi * phase)
            target = [x - 0.015, y, 0.035 + lift]
            result = root(error, guess)
            if not result.success or np.linalg.norm(result.fun) > 1e-6:
                raise ValueError(f"G1 逆运动学失败，{side} phase={phase}")
            guess = result.x
            pose[start:start + 6] = guess
            pose[shoulder] -= 0.2 * cos(2 * pi * t)
    return poses
