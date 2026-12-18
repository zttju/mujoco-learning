"""简化双足和 G1 共用的步态参数。"""

from math import pi, sin

PERIOD = 40  # 每周期 40 个控制步，左右腿各迈一步
TARGET_SPEED = 0.5  # m/s


def foot_path(t: float) -> tuple[float, float]:
    """归一化相位 t ∈ [0, 1) 对应的足部前后位移和抬脚高度，单位 m。"""
    # 0.8 s 的周期内前进 0.4 m。摆动脚落地时的速度与支撑脚一致。
    if t < 0.5:
        return -0.1 + 0.4 * t - 0.2 / pi * sin(4 * pi * t), 0.045 * sin(2 * pi * t) ** 2
    return 0.3 - 0.4 * t, 0.0
