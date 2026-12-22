# IsaacLab 批量仿真评估（旧版 100 万步模型）

本目录对接 IsaacLab 批量服务。当前 Arena 近箱放货请用 [eval_Aerna](../eval_Aerna/README.md)。

4080 上分别运行 HELI EU 仿真服务和 ACT 客户端。

## 终端一：仿真服务端

在 4080 的 Isaac Lab 安装目录启动单环境并行服务。

```bash
cd /disk1/yyh/project/isaaclab_2.3.2
source env_isaaclab/bin/activate

./isaaclab.sh -p /home/yyh/project/isaacsim_forklift/run.py \
  --parallel \
  --config /home/yyh/project/isaacsim_forklift/configs/runs/heli_eu.yaml \
  --host 127.0.0.1 \
  --port 12355 \
  --num-envs 1 \
  --enable_cameras \
  --headless \
  --mode eval --step-mode request
```

保持此终端运行。看到服务 `READY` 后，再从另一个终端启动客户端。若端口 `12355` 已被服务占用，不要重复启动服务端。

## 终端二：ACT 模型客户端

主机：4080。工作目录：`/home/yyh/project/act`。使用 ACT 项目自己的 Python 环境。

```bash
cd /home/yyh/project/act

./.venv/bin/python -m eval_isaac.infer_from_sim --closed-loop \
  --checkpoint /home/yyh/project/act/output/act_forklift_step1000000.pt \
  --host 127.0.0.1 \
  --port 12355 \
  --episodes 10 \
  --max-steps 700 \
  --timeout-ms 30000 \
  --device cuda
```

## 评估流程

1. 客户端加载 checkpoint，向仿真服务申请 env 0 控制权。
2. 从 reset 或 step 响应读取同一环境的 undistorted_image 和 robot_pose_in_world。ACT 只使用 RGB，双线性缩放到 224×224，除以 255 后推理，用 checkpoint 统计量还原 16×7 的输出。
3. 首点底盘位姿取当前车身位姿。将其余相对位姿转换到世界坐标，与全部 16 个倾角、升降、侧移目标一起提交。货叉目标按服务端关节范围限幅，limited_fork_points 统计每回合受影响的预测点数。
4. 仿真推进一个控制步并返回观测和任务误差；客户端随后重新取图并推理。
5. 每个 episode 记录服务端终态、最终位姿及误差；最后汇总成功率。

成功阈值来自服务端 `eval` 配置：平面距离 `< 0.03 m` 且航向误差 `< 0.03 rad`。

## 代码分区

- `evaluate_act_closed_loop.py`：ZMQ 协议、模型预测到世界轨迹的转换、闭环 episode、参数与入口，按大模块使用分割线标记。
- `infer_from_sim.py`：旧版相机图像预处理和单次推理；权重加载共用 `eval_Aerna/inference.py`。
- 仿真服务端 `run.py`：并行服务入口与进程生命周期已按大模块标注；并行服务的实际实现仍由既有 `parallel_training/parallel_runtime/application.py` 组合根负责。
