# ACT Forklift 真机仿真实验交接

本文记录 4080 主机上的 ACT forklift 项目和当前已下载模型。项目路径：`/home/yyh/project/act/`；权重目录：`/home/yyh/project/act/output/`。

## 当前代码和权重

当前同步的 ACT 代码包括 `train_forklift.py`、`forklift_cache.py`、`forklift_mlflow.py`、`detr/`、`rolling_cache/` 和 `model_eval/`。训练期间 `latest.pt` 持续更新；本次成功下载到 4080 的最新快照为：

```text
/home/yyh/project/act/output/act_forklift_step1000000.pt
```

该文件是 DLC 训练结束后下载的最终 checkpoint，内部步数为 1,000,000，模型输出规格为 16 步、7 维。目录中还保留有训练过程中的较早快照；真机仿真实验默认使用这份最终权重。运行前先确认选用的文件：

```bash
cd /home/yyh/project/act
ls -lh output/act_forklift_step*.pt
```

## 运行环境检查

4080 的系统默认 `python3` 当前没有安装 PyTorch。先进入你用于 Isaac 仿真的 Python/Conda/venv 环境，再检查依赖和 GPU；不要直接用系统 Python 启动：

```bash
cd /home/yyh/project/act
python -c 'import torch, torchvision; print("torch", torch.__version__, "torchvision", torchvision.__version__, "cuda", torch.cuda.is_available())'
```

必须确认 `torch.cuda.is_available()` 为 `True`，并确认 PyTorch 与 Isaac Sim 使用的 Python/CUDA 环境兼容。模型依赖仓库 vendored 的 DETR 实现，不需要额外下载 DETR 权重；ResNet backbone 按本项目定义初始化为不加载预训练权重。

## 模型输入输出

- 输入：单张 `undistorted_image`，先按训练预处理得到 RGB、`224×224` 图像；转为 `[1, 3, 224, 224]` 的 `float32` Tensor，并除以 255。
- 输出：`[1, 16, 7]`。前 4 维对应 `robot_pose_in_current`，后 3 维对应 `fork_joint_trajectory`。
- 训练时目标做了逐维标准化。checkpoint 同时保存 `target_mean` 和 `target_std`，部署时需反归一化：`action = normalized_action * target_std + target_mean`。
- 这是每次观察预测未来 16 步的动作 chunk。仿真控制循环应按你的控制接口决定采用首步、滚动执行或重规划；不要把 16 步误当成一次标量动作。

## 最小加载与推理示例

在已装好项目 PyTorch 依赖的环境中，于项目根目录运行。若权重更新，只改 `checkpoint_path`：

```python
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd() / "detr"))
from train_forklift import ForkliftACT

checkpoint_path = Path("output/act_forklift_step1000000.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
assert checkpoint["horizon"] == 16 and checkpoint["output_dim"] == 7

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ForkliftACT().to(device)
model.load_state_dict(checkpoint["model"], strict=True)
model.eval()
target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
target_std = np.asarray(checkpoint["target_std"], dtype=np.float32)

# image_rgb 必须是训练所用预处理后的 uint8 RGB (224, 224, 3)。
image_rgb = np.zeros((224, 224, 3), dtype=np.uint8)  # 替换为仿真相机帧
image_tensor = torch.from_numpy(image_rgb.copy()).permute(2, 0, 1)
image_tensor = image_tensor.unsqueeze(0).to(device, dtype=torch.float32).div_(255.0)
with torch.inference_mode():
    normalized_action = model(image_tensor)[0].float().cpu().numpy()
action_chunk = normalized_action * target_std[None, :] + target_mean[None, :]
assert action_chunk.shape == (16, 7)
print(action_chunk)
```

示例里的全零图仅用于说明张量形状，不能用于实际控制。请将 `image_rgb` 替换为仿真相机当前帧，并沿用训练时图像去畸变、裁剪/缩放和 RGB 通道顺序。

## 上机验证顺序

1. 确认在正确的 Isaac Sim Python 环境中，PyTorch、Torchvision 可导入且 GPU 可见。
2. 单帧加载 checkpoint，检查断言通过、输出有限且形状为 `(16, 7)`。
3. 对一帧离线/只读推理，核对反归一化后的数值范围与训练数据统计范围。
4. 在仿真里先禁用执行器写入，仅记录相机输入和预测结果；确认坐标系、单位、关节顺序和控制频率后，再启用动作执行。
5. 首次执行采用低速、小范围运动并保留急停/人工接管；重点确认 `robot_pose_in_current` 的坐标参考与真机控制器一致。

本项目目前提供的是 ACT forklift 训练模型和数据处理代码；上面的推理示例不负责 Isaac Sim 启动、相机取帧、机器人控制器接线或安全联锁。这些需要由真机仿真工程按现场接口接入并验证。
