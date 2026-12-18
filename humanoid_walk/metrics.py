"""仅用于评估的单回合步态统计。"""

import math


class GaitMetrics:
    """每个控制步采样一次躯干的世界系 x 坐标和左右脚触地状态。

    alternating_steps 统计左右单脚支撑的切换次数。单脚连续支撑至少
    60 ms 才有效，首次只确定支撑侧。中间允许双脚触地或腾空，因此还要
    结合腾空比例和前进距离区分跑跳、原地踏步和向前走。
    """

    def __init__(self, initial_x: float, dt: float):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt 必须是正的有限秒数")
        self._initial_x = self._x = float(initial_x)
        self._dt = dt
        self._min_samples = math.ceil(0.06 / dt)
        self._steps = self._flight = self._double_support = 0
        self._alternations = 0
        self._last_support = None
        self._candidate = None
        self._streak = 0

    def update(self, x: float, left_contact: bool, right_contact: bool) -> None:
        self._x = float(x)
        self._steps += 1
        if left_contact == right_contact:
            if left_contact:
                self._double_support += 1
            else:
                self._flight += 1
            self._streak = 0
            return

        side = "left" if left_contact else "right"
        self._streak = self._streak + 1 if self._candidate == side else 1
        self._candidate = side
        if self._streak == self._min_samples:
            if self._last_support is not None and side != self._last_support:
                self._alternations += 1
            self._last_support = side

    def summary(self) -> dict[str, int | float]:
        """距离和平均速度沿 x 轴带符号。触地和腾空比例按原始采样帧计算。"""
        distance = self._x - self._initial_x
        return {
            "steps": self._steps,
            "distance_m": distance,
            "speed_mps": distance / (self._steps * self._dt) if self._steps else 0.0,
            "alternating_steps": self._alternations,
            "flight_fraction": self._flight / self._steps if self._steps else 0.0,
            "double_support_fraction": self._double_support / self._steps if self._steps else 0.0,
        }
