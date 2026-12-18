# Unitree G1 模型来源

本目录的 `g1.xml`、其引用的 35 个 `assets/*.STL` 网格、`README.md` 和 `LICENSE` 均原样取自
[Google DeepMind MuJoCo Menagerie 的 unitree_g1 目录](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/unitree_g1)，
对应提交 `c78175e250ba36b0c131b8886bdce64eb77bb22a`。

该模型为 29 自由度 G1，使用位置执行器和固定橡胶手。授权条款见 [LICENSE](LICENSE)。
上游说明中提到的其他型号、场景和示意图可通过上述链接查看。

`walk.xml` 是本工程新增的训练场景，引用上游模型并添加地面、光照及仿真参数。初始高度和双腿阻尼在 [g1.py](../../humanoid_walk/g1.py) 中设置。
