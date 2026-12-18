"""在 CPU 上训练人形机器人。运行 python -m humanoid_walk.train --help。"""

import argparse
import json
import os
import sys
from contextlib import ExitStack, closing
from functools import partial
from importlib.metadata import version
from pathlib import Path

# 多进程采样时，避免每个进程都启动一组计算线程。必须在导入 NumPy 前设置。
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .env import HumanoidWalkEnv


def make_env(robot: str):
    return Monitor(HumanoidWalkEnv(robot=robot))


def training_envs(count: int, robot: str):
    factory = partial(make_env, robot)
    if count == 1:
        return DummyVecEnv([factory])
    method = "fork" if sys.platform == "linux" else None
    return SubprocVecEnv([factory] * count, start_method=method)


class EvaluateAndSave(BaseCallback):
    """在完成 PPO 更新后评估，短训练也会评估最后一次更新。"""

    def __init__(self, env: DummyVecEnv, out: Path, interval: int):
        super().__init__()
        self.env = env
        self.out = out
        self.interval = interval
        self.best = -float("inf")

    def _on_training_start(self):
        self.next_eval = self.num_timesteps + self.interval

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        # SB3 在一次 rollout 结束后才更新参数，因此在下一次开始前检查。
        if self.num_timesteps >= self.next_eval:
            checkpoints = self.out / "checkpoints"
            checkpoints.mkdir(exist_ok=True)
            self.model.save(checkpoints / f"step_{self.num_timesteps}.zip")
            self.evaluate()
            self.next_eval = self.num_timesteps + self.interval

    def _on_training_end(self):
        self.model.save(self.out / "final.zip")
        self.evaluate()

    def evaluate(self):
        self.env.seed(10_000)
        mean, std = evaluate_policy(self.model, self.env, n_eval_episodes=3, deterministic=True)
        if mean > self.best:
            self.best = mean
            self.model.save(self.out / "best.zip")
        self.logger.record("time/total_timesteps", self.num_timesteps)
        self.logger.record("eval/mean_reward", mean)
        self.logger.record("eval/std_reward", std)
        self.logger.record("eval/best_reward", self.best)
        self.logger.dump(self.num_timesteps)


def main():
    parser = argparse.ArgumentParser(
        description="在 CPU 上用 PPO 训练双足步行", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--robot", choices=("biped", "g1"), default="biped", help="简化双足模型或宇树 G1")
    parser.add_argument("--steps", type=int, default=1_000_000, help="新增采样步数，向上取整到完整批次")
    parser.add_argument("--envs", type=int, default=4, help="并行环境数，设为 1 使用单进程")
    parser.add_argument("--seed", type=int, default=42, help="训练随机种子")
    parser.add_argument("--out", type=Path, default=argparse.SUPPRESS, help="本次训练的空目录，默认 runs/humanoid 或 runs/g1")
    parser.add_argument("--resume", type=Path, help="从已有的 .zip 模型继续训练")
    parser.add_argument("--eval-every", type=int, default=50_000, help="评估与存档间隔，按采样步数计算")
    args = parser.parse_args()
    if not hasattr(args, "out"):
        args.out = Path("runs/g1" if args.robot == "g1" else "runs/humanoid")
    if min(args.steps, args.envs, args.eval_every) < 1 or args.seed < 0:
        parser.error("步数、环境数和评估间隔须为正数，种子须非负")
    if args.resume and not args.resume.is_file():
        parser.error(f"找不到模型文件 {args.resume}")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error(f"{args.out} 已存在且不是空目录，请用 --out 指定新目录")

    torch.set_num_threads(1)
    with ExitStack() as stack:
        train_env = stack.enter_context(closing(training_envs(args.envs, args.robot)))
        if args.resume:
            try:
                model = PPO.load(args.resume, env=train_env, device="cpu", seed=args.seed)
            except ValueError as exc:
                parser.error(f"无法续训，请检查 --resume 模型与 --robot {args.robot} 是否匹配。{exc}")
        else:
            model = PPO(
                "MlpPolicy", train_env, device="cpu", seed=args.seed,
                policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.8),
                n_steps=512, batch_size=256, n_epochs=5, learning_rate=3e-4,
            )
        eval_env = stack.enter_context(closing(training_envs(1, args.robot)))
        logger = stack.enter_context(closing(configure(str(args.out), ["stdout", "csv"])))
        model.set_logger(logger)
        config = {
            **vars(args),
            "device": str(model.device),
            "start_step": model.num_timesteps,
            "rollout_size": model.n_steps * args.envs,
            "versions": {pkg: version(pkg) for pkg in ("mujoco", "gymnasium", "torch", "stable-baselines3")},
        }
        (args.out / "config.json").write_text(
            json.dumps(config, indent=2, default=str, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"PPO | {args.robot} | {model.device} | {args.envs} 个环境 | 从 {model.num_timesteps} 步开始")
        model.learn(
            total_timesteps=args.steps,
            reset_num_timesteps=False,
            callback=EvaluateAndSave(eval_env, args.out, args.eval_every),
            log_interval=5,
        )


if __name__ == "__main__":
    main()
