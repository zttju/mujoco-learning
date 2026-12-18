"""用相同种子对比参考步态与训练后的策略，可选实时回放或导出视频。"""

import argparse
import os
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

# 本机 GLFW 的 Wayland 后端在 MuJoCo 被动窗口中会崩溃。有 XWayland 时优先使用它。
if "--render" in sys.argv and os.getenv("XDG_SESSION_TYPE") == "wayland" and os.getenv("DISPLAY"):
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

from .env import HumanoidWalkEnv
from .metrics import GaitMetrics

EXAMPLES = Path(__file__).resolve().parents[1] / "assets/model/rl_humanoid_checkpoint"


def evaluate(env, policy, seed, viewer=None, video=None):
    obs, _ = env.reset(seed=seed)
    gait = GaitMetrics(env.data.qpos[0], env.dt)
    max_drift = 0.0
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    camera = viewer.cam if viewer else mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 120, -10, 2.28
    camera.lookat[:] = [0, 0, 0.68]
    start = time.monotonic()
    while True:
        action = zero if policy is None else policy.predict(obs, deterministic=True)[0]
        obs, _, fallen, timeout, _ = env.step(action)
        gait.update(env.data.qpos[0], *env.contacts)
        max_drift = max(max_drift, abs(env.data.qpos[1]))
        camera.lookat[0] = env.data.qpos[0] + 0.22
        if viewer:
            if not viewer.is_running():
                return None
            viewer.sync()
            time.sleep(max(0, start + env.steps * env.dt - time.monotonic()))
        if video and env.steps % 2 == 1:
            renderer, writer = video
            renderer.update_scene(env.data, camera=camera)
            writer.append_data(renderer.render())
        if fallen or timeout:
            return {**gait.summary(), "fallen": fallen, "max_drift_m": max_drift}


def main():
    parser = argparse.ArgumentParser(description="评估双足步行效果，默认无窗口")
    parser.add_argument("--robot", choices=("biped", "g1"), default="biped", help="默认 biped，宇树 G1 选 g1")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, help="PPO 模型，默认使用对应机器人的示例")
    source.add_argument("--baseline", action="store_true", help="仅执行参考步态，关闭 PPO 修正")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0, help="首回合种子，逐回合加一")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--render", action="store_true", help="打开 MuJoCo 窗口")
    display.add_argument("--video", type=Path, help="导出 MP4，多个回合将连续播放")
    args = parser.parse_args()
    if args.model is None:
        args.model = EXAMPLES / ("g1_walk.zip" if args.robot == "g1" else "ppo_walk.zip")
    if args.episodes < 1 or args.seed < 0:
        parser.error("回合数须为正数，种子须非负")
    if not args.baseline and not args.model.is_file():
        parser.error(f"找不到 {args.model}，请先训练或指定 --model 或 --baseline")
    if args.video and (args.video.exists() or args.video.suffix.lower() != ".mp4"):
        parser.error("请指定尚不存在的 .mp4 路径")

    torch.set_num_threads(1)
    print("仅参考步态" if args.baseline else f"CPU 评估 {args.model}")
    policy = None if args.baseline else PPO.load(args.model, device="cpu")
    with ExitStack() as stack:
        env = stack.enter_context(HumanoidWalkEnv(robot=args.robot))
        if policy is not None and (
            policy.observation_space != env.observation_space or policy.action_space != env.action_space
        ):
            parser.error(f"策略的观测或动作空间与 --robot {args.robot} 不匹配，请检查 --model 和 --robot")
        viewer = video = None
        if args.render:
            from mujoco.viewer import launch_passive

            before = set(threading.enumerate())
            viewer = launch_passive(
                env.model, env.data, show_left_ui=False, show_right_ui=False
            )
            # close 只发出退出请求。先关闭窗口，再等待渲染线程释放资源，
            # 避免解释器退出时 GLFW 与 MuJoCo 同时销毁窗口。
            for thread in set(threading.enumerate()) - before:
                if thread.daemon:
                    stack.callback(thread.join, 5)
            stack.enter_context(viewer)
        if args.video:
            import imageio.v2 as imageio

            args.video.parent.mkdir(parents=True, exist_ok=True)
            renderer = stack.enter_context(mujoco.Renderer(env.model, height=540, width=960))
            writer = stack.enter_context(imageio.get_writer(
                str(args.video), fps=round(0.5 / env.dt), macro_block_size=2
            ))
            video = renderer, writer

        results = []
        for seed in range(args.seed, args.seed + args.episodes):
            row = evaluate(env, policy, seed, viewer, video)
            if row is None:
                break
            results.append(row)
            print(f"seed={seed}  {'失衡' if row['fallen'] else '完成'}  "
                  f"{row['steps'] * env.dt:.2f}s  {row['distance_m']:.2f}m  "
                  f"{row['speed_mps']:.3f}m/s  交替 {row['alternating_steps']} 次  "
                  f"最大侧偏 {row['max_drift_m']:.3f}m  "
                  f"腾空 {row['flight_fraction']:.1%}  双支撑 {row['double_support_fraction']:.1%}")
        if results:
            completed = sum(not r["fallen"] for r in results)
            distance = np.mean([r["distance_m"] for r in results])
            speed = np.mean([r["speed_mps"] for r in results])
            print(f"走满时限 {completed}/{len(results)}，平均前进 {distance:.2f}m，"
                  f"回合平均速度 {speed:.3f}m/s")


if __name__ == "__main__":
    main()
