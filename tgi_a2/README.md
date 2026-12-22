# Unitree A2 的 TGI 四足训练

本目录移植自同仓库 tgi_anymal（7dc5dbe）。训练入口为 scripts/train.py，使用 Isaac Lab 3.0.0 的无界面 Newton MJWarp 后端、Torch 2.11.0、同仓库 fpm 和 MuJoCo。运行时将 tgi_a2/src 加入 PYTHONPATH，或将本目录安装为可编辑包。

## 模型

- [宇树原始 MJCF](https://github.com/unitreerobotics/unitree_mujoco/blob/main/unitree_robots/a2/a2.xml) 保存在 src/tgi_a2/assets/unitree_a2.xml，许可见 UNITREE_LICENSE。原文件仅用于转换，未下载不参与碰撞的外观网格。
- scripts/build_a2.py 生成 a2.usda 和 a2.xml。前者供 Newton 物理仿真使用，后者供可微运动学读取。足端与小腿通过固定关节连接，原小腿惯性在同一质心按 9 比 1 分配，方便分别采集接触力。世界模型用 28 个腿球和 18 个机身球近似碰撞面，足端单独建模。
- [宇树 A2 强化学习配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/assets/robots/unitree_a2/a2_constants.py) 提供默认姿态和增益。髋、大腿、小腿的 Kp 分别为 100、100、150，Kd 为 4、4、6，限矩为 120、120、180 N·m。环境使用显式 PD 和原 TGI 随机化，未标定实机电机。保留原训练的 7.5 rad/s 速度惩罚参考值。
- 策略按 hip、thigh、calf 分组，组内 FL、RL、FR、RR。运动学按腿排列，传感器按 FL、FR、RL、RR 排列。通过名称映射，禁止直接把策略输出当作实机电机序列。

## 验证和训练

scripts/check_model.py 对照原模型动力学、足端位置、梯度和接触链。scripts/check_train.py 单独测试训练组件，其权重不用于正式训练。正式训练在输出目录保存 args.json、train_log.csv、last.pt 和 ckpt_*.pt。前 300 轮训练世界模型并在有标签时训练落脚点预测器，第 301 轮开始策略更新，迭代索引 1500 启用预测落脚点。scripts/a2_term_level.py 可按地形评估检查点。训练启动不代表已经具备真机越障能力。

## 物理时序和机身近似

Isaac Lab 3 的 Newton 后端会合并一个控制周期内的物理步。A2 将这层循环交给环境执行，每个 20 ms 控制周期包含 4 个 5 ms 物理步。每个环境仍采样 0–4 步动作延迟，前若干步使用前一目标，之后使用当前目标。接触力标签取本周期 4 个样本的向量均值，足端接触取最后一个样本的力模长是否超过 1 N。重置时保存最后一个物理步后的状态和标签。升级 Isaac Lab 后需复验内部接口 `_physics_handles_decimation`。

原机身 5 个半径 85 mm 的球沿纵轴排列。新代理在中央盒放置 3×3 个球，在上方四个薄盒按各自局部轴向和朝向布置 2、1、3、3 个球。物理 USD 保持不变。固定种子 0，对 USD 五盒表面按面积抽取 50,000 个点，计算点到最近球的有符号间隙。另取 20,000 个均匀方向，比较平面接近时的首次接触位置。

| 绝对误差（mm） | 原均值 | 新均值 | 原 P95 | 新 P95 |
|---|---:|---:|---:|---:|
| 盒表面到代理 | 42.79 | 11.74 | 80.53 | 30.45 |
| 平面首次接触 | 41.44 | 13.80 | 89.61 | 42.10 |

横向外缘由内缩 55 mm 变为外扩 12 mm，后缘由外扩 54.57 mm 降为 0.57 mm。底面最低点不变，斜向仍有约 50 mm 的最大采样误差。薄盒与棱角附近可能提前或延后触发接触。机身仍归入同一禁止接触组，最小间隙、接触概率及相关终止结果会随几何改变。地形特征从 218 维增至 270 维，世界模型和价值网络的旧输入层不兼容。不得将几何误差当作训练成绩。

## 复查步骤

在仓库根目录使用本仓库环境。构建脚本只在需要重新生成资产时执行。检查使用 Python 正常模式，不能关闭断言。

```bash
export PYTHONPATH=tgi_a2/src
.venv/bin/python tgi_a2/scripts/build_a2.py
.venv/bin/python tgi_a2/scripts/check_geometry.py
.venv/bin/python tgi_a2/scripts/check_model.py
.venv/bin/python tgi_a2/scripts/check_newton.py
.venv/bin/python tgi_a2/scripts/check_evaluation.py
export PYTORCH_ALLOC_CONF=expandable_segments:True
.venv/bin/python tgi_a2/scripts/check_train.py --num_envs 1024 --seed 0 --buffer_steps 200 --warmup_steps 64 --wm_window 8 --wm_batch 2048 --wm_batches 8 --fpm_steps 8 --fpm_batch 4096 --horizon 32 --pi_batch 2048 --amp bf16 --compile 1 --cudagraphs 1 --cg_imag 1 --async_collect 1 --vram_gb 30 --log_dir logs/a2/isolated_new
```

Newton 检查用 16 个环境、种子 0，先核对真实逐步目标、足端球心、13 路接触、梯度和限矩，最后在诊断进程临时比较两种时序。隔离训练检查要求全新目录，不调用正式训练循环，不保存权重。收集 64 步后补满 200 步回放，独立检查奖励各项、世界模型、FPM、固定及预测落脚点和异步采集路径。显存统计中的峰值为 PyTorch 分配及预留量，设备空闲量为采样时刻读数。

## 评估口径

`scripts/a2_term_level.py` 依次接收检查点、环境数（默认 2048）、控制步数（默认 2000）、新输出目录（默认检查点同名 .eval）。沿用原评估的种子 7、带噪声 EMA 策略、检查点落脚模式和 SGS 采样，评估的 sgs_give 为 0，训练默认 0.5。只统计已结束的回合，未出现的地形和难度没有成绩。episodes.csv 每回合一行，summary.csv 按地形和等级取回合均值，n 为回合数。保留原 succ（结束时水平距离小于 0.5 m）和各终止项。strict_success 额外要求恰满 400 步（8 s）且没有非超时终止。末位置与距离使用重置前 s1 和原目标。每足接触占比、最长连续悬空秒数和绝对横滚、俯仰峰值（度）包含最后一步，采样间隔 20 ms。旧的腿部、机身接近指标保留前 0.5 s 不计的口径。

## 8 GB 显存复验

本机首次使用默认 PyTorch 分配器时，异步预测落脚点采集曾在 Warp 启动 CUDA 图时报显存不足。复测在启动 Python 前设置 `export PYTORCH_ALLOC_CONF=expandable_segments:True`，仅作用于当前进程环境。配置中的 30 GB 是上限，设备实际容量以驱动读数为准。

价值网络使用已在想象步骤中计算的足端接触点 fp、地形特征 tf。策略分支保留这两项的梯度。价值回归分支只补第零步，将后续特征脱离计算图后按原顺序拼接。这样省去两次对整段轨迹的地形距离查询，价值归一化、回报递推、损失和优化器保持原样。隔离检查比较复用前后的特征及状态、接触输入梯度，最后以 2、3 步交替的采集节奏连续运行 6 次预测落脚点异步更新，每次包含世界模型、FPM、策略和价值网络。短测无法保证长训显存或收敛。
