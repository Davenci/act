# ACT 叉车实验 C

在 GPU 训练节点的 `/mnt/data/usr/yuanyh/act` 下执行。先解码对应 split 的深度和分割视频并缓存数值列，再启动训练。训练集两路原始像素缓存约 91 GiB，另需数值列空间。相同视频和 split 可以复用。测试时使用 `261126_test` 单独准备缓存，用 `ProcessedForklift` 取样，模型切换 `eval()`，直接传 `(image, state)`，不做训练增强或反归一化。

```bash
cd /mnt/data/usr/yuanyh/act
cache=/mnt/data/usr/yuanyh/cache/act_depth_c
python forklift_processed.py --data /mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/process/261126_train --cache "$cache" && \
torchrun --standalone --nproc_per_node=4 train_forklift_depth.py --cache "$cache" --output /mnt/data/usr/yuanyh/runs/act_depth_c --batch-size 128 --steps 1000000
```

固定输入为深度米值、标签 2 的 pallet mask 和当前关节状态。当前行的车体四维和货叉三维轨迹沿末维拼接。按 AGN no-pitch 配置，输入及目标的俯仰设为 -1，损失仅统计其余六维。ResNet-18 接收双通道图，三维状态投影为 Transformer 的状态 token。ACT 使用原尺度 Smooth L1。每 1000 步及结束时原子更新 `latest.pt`。可用 `--resume /绝对路径/latest.pt` 恢复优化器与步数，从下一轮洗牌开始。RGB 入口 `train_forklift.py` 与此入口分开。
