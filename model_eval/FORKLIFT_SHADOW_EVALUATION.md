# 叉车策略模型离线影子评估接入说明

本文面向模型结构不同于 ACT、但**输入输出语义与本次 ACT 评估一致**的叉车模型。目标是复用本仓库的数据读取、坐标对齐、指标和 AGN 风格绘图方法；模型加载和预处理由接入方提供。

> 本流程是基于已记录测试集的逐帧离线推理，不启动仿真，不把预测动作反馈给机器人。它评估模型对记录数据的预测，不等价于闭环仿真成功率。

## 1. 本次评估基准

| 项目 | 本次使用值 |
|---|---|
| 目标主机 | `root@139.224.9.204:1014` |
| 模型仓库 | `/mnt/data/usr/yuanyh/act` |
| 数据集 | `/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/test/` |
| 测试集格式 | LeRobot v3.0，10 FPS，200 个 episode，32,551 帧 |
| 本次子集 | 按 `episode_index` 升序的前 5 个完整 episode：0–4，共 743 帧 |
| 本次 ACT 基准权重 | `/mnt/data/usr/yuanyh/runs/20261202-121625-act-act-forklift-b128-1m-rollcache/latest.pt`，训练步数 1,000,000 |
| 图像输入 | 每帧一张 RGB，模型实际输入 224×224 |
| 输出时域 | 每次推理输出 16 个点 |
| 语义输出 | `robot_pose_in_current`：16×4；`fork_joint_trajectory`：16×3 |
| 输出拼接顺序 | `[pose_x, pose_y, pose_sin_yaw, pose_cos_yaw, fork_0, fork_1, fork_2]`，共 16×7 |
| 本次评估结果 | `/mnt/data/usr/yuanyh/runs/model-eval/act-shadow-5ep-20261204-154037/` |

模型换成其他架构时，替换**模型加载、模型专属预处理和输出映射**即可；不要把 ACT 的网络类或 ACT 检查点格式当成通用格式。

## 2. 代码入口与职责

绘图口径是从 4080 主机上的 AGN 源码和参考运行包核对的：

- `/home/yyh/project/agn/agent/eval/eval_consistency_img_agent_simple.py`：dataset 模式的预测收集、endpoint 统计、逐 episode 位姿输出。
- `/home/yyh/project/agn/util/pose_visualizer.py`：机器人/托盘、轨迹、历史 endpoint、两个放大框和 sigma 椭圆。
- `/home/yyh/project/agn/util/fork_visualizer.py`：逐帧 3 轴 pose rollout、终点对齐图、文本统计。虽然文件也有货叉图函数，本次参考配置的 `fork_visualize.enable=false`。
- 参考运行包：`/disk1/agn_ckps/state_3350_LOG/offline_test/shadow_3350_episode_1_20261204/`。

参考配置 `pose_visualize.enable=true`、`samples=600`、`save_every=1`、`fork_visualize.enable=false`。因此这次复刻了场景图和 pose rollout/endpoint/summary，没有额外货叉专项图。

当前实现位于已有 `model_eval/` 目录，没有新建仓库级评估框架：

- `forklift_cache.py`：LeRobot episode 元数据、目标读取、`undistorted_image` 解码和样本缓存。
- `rolling_cache/`：分片解码缓存实现。当前 READY 缓存位于 `/mnt/data/usr/yuanyh/cache/act_forklift_eval/`，约 4.6 GB，分片大小 8192 帧。
- `model_eval/run_act_forklift_shadow.py`：本次 ACT 专用的端到端执行脚本。`CheckpointPolicy` 是 ACT 专用适配器，其他模型需替换该适配器，不能只换权重路径。
- `model_eval/model_eval/shadow_report.py`：共同坐标变换、episode 级指标和结果页。
- `model_eval/model_eval/agn_shadow_visualization.py`：AGN 风格场景图、逐帧位姿图、终点对齐图和文本统计。
- `model_eval/model_eval/` 下的 `Episode`、`Dataset`、`evaluate()` 和 `.npz` 格式：通用轨迹中间产物；不会自动处理叉车坐标语义。

新模型建议在目标模型仓库**现有的评估目录**里放一个薄适配器和模型专用入口，例如 `model_eval/run_<model>_forklift_shadow.py`。复用数据读取、坐标变换、指标和绘图函数，不复制或改写绘图口径。保留本次 ACT 入口作为基准，不要为了接入另一个模型覆盖其中 ACT 专用的 `CheckpointPolicy`。

## 3. 模型适配器契约

评估器每次传入一帧 RGB 图像，适配器返回一个反归一化后的 `(16, 7)` 数组。无论模型内部返回一个张量、多个头或带名称的字典，都在适配器中明确映射成下列两个语义输出：

1. `robot_pose_in_current`：`float32 [16, 4]`，每点为 `[x, y, sin(yaw), cos(yaw)]`。这是相对于**当前输入帧机器人坐标系**表达的未来位姿，不是跨帧共用的世界坐标。AGN 配置中的模型动作名可能写作 `trajectory_pose`，而数据集真值字段名是 `robot_pose_in_current`；适配器须按语义显式映射，不能因字符串不同就认为是不同输出。
2. `fork_joint_trajectory`：`float32 [16, 3]`，维序为 `[pitch(rad), lift(m), shift(m)]`。这是叉车关节轨迹，使用与数据集相同的轴定义和单位。

参考适配器形状如下。模型调用、设备和归一化方式应替换为目标项目实际实现：

```python
class OtherModelPolicy:
    chunk_size = 16

    def __init__(self, model, device):
        self.model = model.to(device).eval()
        self.device = device

    def predict(self, rgb_image):
        image = np.asarray(rgb_image, dtype=np.uint8)
        if image.shape != (224, 224, 3):
            raise ValueError(f"expected RGB (224,224,3), got {image.shape}")

        model_input = preprocess_for_this_model(image, self.device)
        with torch.inference_mode():
            outputs = self.model(model_input)

        # 按输出的语义名称取值；若模型名称不同，只在这里显式映射。
        pose = to_numpy(outputs["robot_pose_in_current"])
        fork = to_numpy(outputs["fork_joint_trajectory"])

        if pose.shape != (16, 4) or fork.shape != (16, 3):
            raise ValueError(f"unexpected pose/fork shapes: {pose.shape}, {fork.shape}")
        if not np.isfinite(pose).all() or not np.isfinite(fork).all():
            raise ValueError("model returned NaN or Inf")

        # 必须先还原各自训练归一化，再拼成公共评估维序。
        pose = unnormalize_pose(pose)
        fork = unnormalize_fork(fork)
        return np.concatenate((pose, fork), axis=-1).astype(np.float32)
```

接入时逐项确认：

- 使用模型自己的结构和加载方式；`strict`/版本不兼容应报错，不要吞掉缺失权重。
- 明确输入是 RGB 还是 BGR、通道顺序、数值范围、尺寸、裁剪、归一化和模型设备。
- 训练若使用归一化动作，输出须用训练统计量反归一化后再比较；不得用测试集重新拟合归一化参数。
- 将“两个动作名”映射到上述两个**语义字段**，并固定 pose 在前、fork 在后。不要依赖字典枚举顺序或隐式通道切片。
- 检查 16 步的时间顺序、`sin/cos` 分量顺序、yaw 方向、长度单位和叉车关节顺序。
- 当前 ACT 评估没有喂入历史动作或当前 fork state；如其他模型需要这些额外输入，它就不再与本次“单 RGB 输入”协议等价，需在报告中声明，不能伪装成同一输入条件。

## 4. 数据读取和逐帧推理过程

### 4.1 取 episode，不是随机取 5 帧

`--num-episodes 5` 表示完整读取前五个 episode，而不是只推理五张图。对本次数据，episode 帧数分别为 167、143、135、145、153，总计 743 帧。新数据集应从元数据确认每回合 `dataset_from_index`、`dataset_to_index` 和帧数，不能硬编码本次的帧数校验。

### 4.2 图像与目标

输入视频字段是 `undistorted_image`。数据解码按 episode 时间戳读取相邻视频帧并选最近帧，转成 RGB，再双线性 resize 到 224×224。模型预处理随后由适配器执行。

每帧真值从同一 parquet 行读取：

- `robot_pose_in_current`：16×4；
- `fork_joint_trajectory`：16×3；
- 坐标变换另需 `pallet_pose_in_robot`：3 维 `[x,y,yaw]`；
- 货叉状态图/元数据另需 `fork_joint_state`、`reward`、`timestamp` 和 `frame_index`。

缓存存储的是测试集解码数据。虽然这次只推理 5 个回合，但如果缓存尚未存在，首次建立缓存可能仍会处理整个 200 回合数据集；后续才复用 READY 缓存。不要因为只评估 5 回合就删除或重建已有缓存。

### 4.3 影子推理口径

对每个被选 episode 的每一帧 `t`：

1. 读取这帧 RGB 观测；
2. 独立调用一次模型，得到未来 16 步的两个输出；
3. 同帧比较预测和该帧记录的 16 步真值；
4. 转到下一帧重新用下一张记录图像推理。

预测不会回灌到下一帧图像、机器人状态或仿真器；这是离线 shadow/teacher-forced 评估，不是闭环 rollout。采样型模型必须固定并记录 seed、采样数和采样参数；每帧如何消费随机数也要保持确定，便于复跑比较。

## 5. 为什么位姿端点必须先变换坐标系

`robot_pose_in_current[t]` 每一行都以该帧的机器人坐标系表达。直接把不同 `t` 的 `[..., -1, :]` 堆起来算标准差，比较的是不同坐标系中的数，不能解释为终点重复性。

每个 episode 单独把当前机器人坐标系变换到该回合首帧机器人坐标系：

```text
P_t = pallet_pose_in_robot[t]              # T_robot_t_pallet
T_0_t = P_0 @ inverse(P_t)                  # T_robot_0_robot_t
endpoint_0[t] = T_0_t @ endpoint_local[t]  # 同一 episode 参考系中的终点
```

其中 `@` 是二维 SE(2) 位姿组合。将 `[x,y,sin(yaw),cos(yaw)]` 转为 `[x,y,yaw]` 做刚体变换，再将 yaw 转回 `sin/cos`（绘图时转成 yaw）。预测端点和对应真值端点都做同一变换。

**每个 episode 单独统计。** 不把五个不同场景的端点直接混成一个点云。每个 episode 的地面真值终点离散度应作为坐标对齐和数据语义的 sanity check；本次五回合真值 endpoint sigma 约为 0.000065–0.000078 mm，接近浮点数误差。若真值不是固定目标，应先查任务目标是否本来允许移动，不要通过改公式强行压到零。

## 6. 指标定义与解释边界

`summary.json` 中包含每回合指标、五回合宏平均和逐维指标：

- `mae` / `rmse`：同一帧 16×7 预测与真值的逐元素误差；不是成功率。
- `mae_by_dim` / `rmse_by_dim`：按 4 个 pose 分量和 3 个叉车关节分量报告。pose 中的 sin/cos 维 MAE 是分量误差，不是角度误差。
- `predicted_endpoint_sigma_total_mm`：统一到回合参考系后，预测终点 XY 的总体标准差，定义为 `sqrt(std_x² + std_y²)`，使用 `np.std` 默认总体标准差（`ddof=0`）。它衡量跨帧预测端点的集中程度，不代表端点接近真值。
- `target_endpoint_sigma_total_mm`：同样算法计算的真值终点离散度，主要用作坐标对齐检查。
- `endpoint_xy_mae_mm` / `endpoint_xy_rmse_mm`：统一坐标系内预测终点和对应真值终点的误差。
- `endpoint_error_table`：最终表格。每回合分别计算终点 X/Y 误差的 MAE、RMSE，以及 XY 距离误差；随后对全部回合指标等权宏平均。XY MAE 是逐帧 `sqrt(dx²+dy²)` 的均值，XY RMSE 是 `sqrt(mean(dx²+dy²))`。
- `predicted_heading_dispersion_deg`：预测终点航向的 circular standard deviation；`endpoint_heading_mae_deg` 是预测与真值终点航向的周期角误差。
- `episode_macro_metrics`：对每回合指标作等权平均，不是把所有帧或所有不同场景端点混在一起后的 pooled 指标。

货叉轨迹直接在对应关节轴坐标下对齐数据集 `fork_joint_trajectory`，不做机器人 XY 坐标变换。本次 AGN 参考配置中 `fork_visualize.enable=false`，因此为保持同样输出口径，没有生成额外的货叉专项图；完整预测和真值仍保存在 `horizon_arrays/*.npz`，汇总 MAE/RMSE 也包含 fork 三维。

## 7. AGN 风格图像与输出文件

本次绘图实现见 `model_eval/model_eval/agn_shadow_visualization.py`，其结构和绘图参数对齐参考运行目录。不同模型/不同测试 episode 的轨迹、端点位置和自动裁剪范围自然不同；不要要求 PNG 像素内容相同。重点是同样的数据语义、图例、线型、坐标变换和输出类别。

### 7.1 `pose_visualizations/dataset_sample_XXXXXX.png`

每张场景图展示当前机器人、首帧固定托盘、机器人历史、真值/预测未来轨迹、方向和终点。右下有历史 endpoint 分布视图，左下有 1σ endpoint 视图；当前预测终点、均值、1σ/2σ/3σ 椭圆按 AGN 样式标出。当前配置最多输出前 600 个 dataset sample 图，与参考配置 `pose_visualize.samples=600` 一致。

端点放大图是逐帧累积的：背景点是同一 episode 已处理帧的预测 endpoint，红色星形是当前帧端点。跨 episode 重置回合参考系，不能把不同回合的场景端点混作一个重复性云图。

### 7.2 `fork_visualizations/epNNN_pose_rollout_frames/frame_TTTT.png`

每个 episode 每帧一张图；三个子图分别是 x(m)、y(m)、yaw(rad)，横轴是预测点 `k=0..15`。黑线/圆点为同一输入帧下的 `robot_pose_in_current` 真值，红色虚线/圆点为预测。它刻意保持 AGN 的逐帧局部坐标语义，用于同帧预测-真值对比；不能把不同帧曲线跨帧直接解释成世界轨迹。每个轴的 episode 内 Y 范围固定，便于逐帧播放比较。

### 7.3 `fork_visualizations/epNNN_pose_endpoint.png`

三个子图绘制每帧第 16 个位姿点：黑色是真值，红色虚线/叉号是预测，横轴为 frame `t`。这是 AGN 同款端点对齐诊断图，仍使用各帧 `robot_pose_in_current` 的局部坐标；跨帧重复性结论请使用 7.1 的共同坐标 endpoint 统计，而不是只看此图。

### 7.4 `fork_visualizations/epNNN_pose_summary.txt`

列出每个 horizon 点上 x/y/yaw 的 min/max/mean/std，随后列出逐点全时域和最后一个 horizon 点的同帧预测-真值误差 mean/std/max；yaw 误差按周期角度处理。

### 7.5 其他产物

- `horizon_arrays/episode_NNNN.npz`：完整 `(T,16,7)` 预测/真值，pallet 位姿、关节状态、奖励、时间戳、帧号和转换后的共同坐标位姿。
- `artifacts/episode_NNNN.npz`：与本仓库 `model_eval` 通用绘图接口兼容的第 0 个 horizon 点产物。只供通用 `.npz` 绘图查看，**不要把它当成完整 16 步评估数据**。
- `summary.json`：权重路径、步数、数据集、评估口径、逐回合指标和宏平均。
- `run.log`：每个 episode 启动/完成状态、帧数及 endpoint sigma。
- `index.html`：结果浏览入口，链接每回合场景图、端点图、rollout 首帧和文本统计。

## 8. 新模型接入步骤

1. **核对模型契约**：确认模型确实只需同一帧 224×224 RGB，输出恰为 16×4 位姿和 16×3 货叉轨迹；确认单位、局部坐标、yaw 编码、时间顺序和 padding 约定。
2. **实现模型专用 adapter**：加载目标仓库中的模型和权重，设 `eval()`；将模型规定的预处理、推理、反归一化和两个具名输出映射收在 adapter 中。接口固定为 `predict(rgb_image) -> float32[16,7]`。
3. **保留同一数据源和帧选择**：前 5 个完整 episode 按序选择；禁止随机抽 5 帧代替 5 个 episode。验证帧号连续、图像解码和目标 shape。
4. **复用公共方法**：从本仓库现有模块调用 `measure_episode()`、`render_episode()`；不要另写一套坐标公式或重画“相似但不一致”的图。若在另一仓库运行，将此 ACT 仓库作为可读模块路径，或将这两个不依赖 ACT 网络的 `model_eval` 模块纳入目标仓库既有评估包，并保持文件版本一致。
5. **先做小范围 smoke test**：对第 0 回合首帧检查 RGB shape、输出有限性、16×7 shape、反归一化数值范围和共同坐标公式；检查投影后的 GT endpoint sigma 接近合理值，再启动五回合完整评估。
6. **生成新目录，不覆盖旧结果**：目录名含模型名、checkpoint 标识和时间；保存 checkpoint 完整路径/hash、配置、seed、dataset metadata、模型输出映射及 git revision。运行出错保留日志，不能删缓存或覆盖已有结果。
7. **验收**：确认 `horizon_arrays` 5 个、每个预测和真值 shape `(episode_frames,16,7)`；场景图最多 600 张；位姿 rollout 图数等于所评估总帧数；5 张端点图、5 份 pose summary；`summary.json` episode/帧数正确，目标端点离散度合理，图片目录和 `index.html` 均存在。

需要最终误差表时可跳过 PNG 和网页渲染，不改变 200 个完整 episode 的推理、坐标对齐和指标计算；完整预测、汇总 JSON、CSV 表格和日志仍会保存：

```bash
cd /mnt/data/usr/yuanyh/act
python model_eval/run_act_forklift_shadow.py \
  --checkpoint /mnt/data/usr/yuanyh/runs/20261202-121625-act-act-forklift-b128-1m-rollcache/latest.pt \
  --num-episodes 200 --metrics-only
```

本次 ACT 基准可重复运行的命令如下；它只适用于本 ACT 模型适配器，不适用于其他网络：

```bash
cd /mnt/data/usr/yuanyh/act
python model_eval/run_act_forklift_shadow.py \
  --checkpoint /mnt/data/usr/yuanyh/runs/20261202-121625-act-act-forklift-b128-1m-rollcache/latest.pt \
  --num-episodes 5
```

其他模型的运行入口应调用它自己的 adapter，但必须保持上述数据、坐标、episode 级统计和图像输出契约一致。评估完成后，把实际模型配置、checkpoint hash、命令、结果目录及任何偏离项写进结果说明，让下一位 agent 能复跑而不是猜测。
