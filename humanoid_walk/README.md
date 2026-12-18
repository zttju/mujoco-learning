# 人形机器人双足步行 · MuJoCo + PPO

本文介绍默认的简化模型 `biped`。训练宇树人形机器人请看 [G1 29 自由度版](G1.md)，训练和回放时都要加 `--robot g1`。

目标是在水平地面沿世界坐标 +X 方向，以 0.5 m/s 左右的速度走 10 秒。使用自建的 [14 关节三维人形模型](biped.xml)，质量约 30 kg。MuJoCo 负责物理仿真，Stable-Baselines3 的 PPO 负责学习平衡和迈步修正。训练和策略推理固定在 CPU 上，训练时不开窗口。

## 先看效果

以下命令都在仓库根目录执行。当前工程的 `.venv` 已经可以直接使用。新环境按[仓库安装说明](../README.md#installation)执行 `uv sync --locked` 即可，本任务无需编译 Pinocchio 或 PyKDL。

```bash
source .venv/bin/activate

# 查看随工程提供的策略，关闭窗口可提前结束
python -m humanoid_walk.evaluate --render --episodes 1

# 无窗口对比，同一组种子分别使用参考步态和 PPO
python -m humanoid_walk.evaluate --baseline --episodes 10
python -m humanoid_walk.evaluate --episodes 10
```

默认加载 [ppo_walk.zip](../assets/model/rl_humanoid_checkpoint/ppo_walk.zip)。下表为本机实测，使用种子 0 到 9，随机选择起步腿并在初始关节角上加 ±0.008 rad 内的扰动。

| 控制方式 | 走满 10 秒 | 平均前进距离 | 各回合平均速度的均值 |
| --- | ---: | ---: | ---: |
| 仅参考步态 | 0/10 | 0.15 m | 0.113 m/s |
| 参考步态 + PPO | 10/10 | 4.90 m | 0.490 m/s |

评估同时输出最大侧偏、左右单脚支撑切换次数、腾空和双脚支撑占比。单脚支撑持续至少 60 ms 才确认支撑侧，第一次确认不计切换。样例每回合切换 24 次。走满时限只说明没有触发失衡条件，还应结合距离、接触统计和回放判断步态。

## 从头训练和续训

```bash
# 从随机策略开始，8 个环境并行，输出到新目录
python -m humanoid_walk.train --envs 8 --steps 700000 --out runs/my_walk

# 检查自己训练的模型
python -m humanoid_walk.evaluate --model runs/my_walk/best.zip --episodes 10
python -m humanoid_walk.evaluate --model runs/my_walk/best.zip --render --episodes 1

# 从末轮接着训练，写入另一个目录
python -m humanoid_walk.train --resume runs/my_walk/final.zip \
    --envs 8 --steps 200000 --out runs/my_walk_more
```

- `--envs` 默认 4。资源有限时用 1 或 2，设为 1 会关闭采样子进程。先用 `--steps 4096` 验证流程，再增加步数。训练入口将 PyTorch 和常用数学库的线程数设为 1，避免多个环境争用 CPU。
- `--steps` 是所有环境合计新增的控制步数，向上取整到 `512 × envs` 的整数倍。训练日志的 `fps` 表示每秒采样步数。观察 `ep_len_mean` 是否接近 500 和 `eval/mean_reward` 是否提高。
- `--eval-every` 默认 50000，达到间隔后的完整更新和末轮都用固定种子 10000 至 10002 评估。输出目录须为空或不存在。训练参数和版本写入 `config.json`，指标写入 `progress.csv`。
- `best.zip` 是本次运行中评估平均回报最高的模型，`final.zip` 是末轮模型，中途存档保存在 `checkpoints/step_*.zip`。续训加载权重、优化器和累计步数，重新初始化环境。只加载自己生成或可信来源的模型。

随附模型分两段训练得到。使用 Python 3.10、MuJoCo 3.10.0、Gymnasium 1.3.0、Stable-Baselines3 2.9.0、PyTorch 2.10.0+cpu，在本机 Core Ultra 9 185H 上两段采样和更新合计约 2 分钟。硬件、并行环境数及软件版本会影响结果。

```bash
python -m humanoid_walk.train --envs 8 --seed 42 --steps 307200 \
    --eval-every 24576 --out runs/stage1
python -m humanoid_walk.train --envs 8 --seed 42 --steps 409600 \
    --eval-every 40960 --resume runs/stage1/final.zip --out runs/stage2
```

## 学习过程

1. [环境](env.py)每 20 ms 更新一次控制，MuJoCo 内部每 4 ms 积分一次。基座自由浮动，每条腿控制髋 3 轴、膝 1 轴、踝 2 轴，另外两个关节控制摆臂。前进依靠关节驱动和足底接触。
2. `reference()` 用两段等长连杆的逆运动学生成 0.8 秒一个周期的步态。左右腿相差半周期。PPO 读取 57 维观测，包括相位、侧向位置、高度、姿态、基座速度、关节误差和速度、上次滤波修正值、双脚接触状态。
3. 策略输出 14 个归一化动作，低通滤波后每个关节最多修正 ±0.18 rad。位置执行器跟踪修正后的参考角。奖励鼓励跟踪目标速度、直立、沿直线交替支撑，惩罚腾空、过大和突变的动作。
4. 骨盆低于 0.52 m 或躯干倾斜超过约 40.5° 时判为失衡，500 步后按时限截断。若要改变步速，需一起考虑 `TARGET_SPEED`、步长和 `PERIOD`，然后重新训练。

模型简化了上肢、脚掌和碰撞，只计算机器人与地面的碰撞。当前验证范围为仿真平地直行。更换为具体机器人时需要重做关节映射、步态参考、执行器参数和失衡条件。

## 回放和测试

```bash
# 无桌面但支持 EGL 时导出一回合，需要 imageio 和 imageio-ffmpeg
MUJOCO_GL=egl python -m humanoid_walk.evaluate --episodes 1 --video runs/demo.mp4

# 仅运行本模块的测试
python -m unittest discover -s humanoid_walk -v
```

窗口回放需要图形桌面。在同时提供 XWayland 的 Wayland 会话中，回放入口默认使用 GLFW 的 X11 后端。无窗口评估和训练均无需开启图形渲染。
