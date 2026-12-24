> 归档说明：本目录中的 ACT 仿真编排器已由 Arena 通用客户端取代。当前模型服务见上级 `server.py`，仿真客户端位于 `/disk1/Arena/forklift_arena/tools/Arena_forklift_clint`。本目录仅保留旧流程和离线复核工具，不作为当前启动入口。

# Arena–ACT 三任务仿真评估

主机 `4080`，项目目录 `/home/yyh/project/act`。三个任务共用一个模型服务入口和一个仿真客户端入口；服务端与客户端分别在两个终端运行，每次只启动一辆车。服务端加载所选任务的权重，客户端按同名 YAML 配置初始化 Arena、选择开局、碰撞模式、可视化方式和记录设置。

| 任务 | 配置文件 | 模型端口 | Arena 端口 | 默认记录 |
| --- | --- | ---: | ---: | --- |
| 箱内放货 | `legacy/eval_config/container_unload_task.yaml` | 5557 | 18409 | 开启 |
| 暂存区取托 | `legacy/eval_config/staging_load_task.yaml` | 5558 | 18419 | 开启 |
| 箱内取托并退出 | `legacy/eval_config/container_load_exit_task.yaml` | 5559 | 18420 | 开启 |

## 启动

服务端和客户端的 `--task` 必须一致。两条命令都只需要选择任务，其余选项在对应 YAML 中修改。

箱内放货：

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.server --task container_unload_task
```

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.legacy.pickup_client --task container_unload_task
```

暂存区取托：

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.server --task staging_load_task
```

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.legacy.pickup_client --task staging_load_task
```

箱内取托并退出：

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.server --task container_load_exit_task
```

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.legacy.pickup_client --task container_load_exit_task
```

4080 桌面默认使用 Kit 窗口。无头运行时，在相应 YAML 将 `viz` 改成 `none`。`collision_mode: observe` 保留物理接触并忽略碰撞失败终止，用于诊断；`strict` 使用原生碰撞判定。LeRobot 记录由 YAML 的 `lerobot_record: true` 控制，关闭时设为 `false`。

每次运行完成后会在对应输出目录生成 `lerobot_dataset/`，包含前视 RGB、overview、实测未来轨迹、ACT 16 步预测和碰撞接触标记。日志会打印数据集地址和 Explorer 启动命令。

## 数据集和可视化

数据集保留 simulator_client 识别的 `undistorted_image`、`overview_image`、`pallet_pose_in_robot`、`fork_joint_state`、`robot_pose_in_current`、`fork_joint_trajectory` 字段；ACT 预测写入 `agn.robot_pose_in_current` 和 `agn.fork_joint_trajectory`。末尾不足 16 帧的实测窗口重复最后一个观测状态，并以 `valid_horizon` 标明有效步数。

每个回合完成后，客户端会打印类似下面的命令，在 4080 上启动 LeRobot Dataset Explorer：

```bash
cd /home/yyh/project/simulator_client && .venv/bin/python run_lerobot_dataset_explorer.py --browse-root /disk1/agn_ckps/act_eval_runs/heli_eu/arena_act/本次回合目录/lerobot_dataset --port 8090
```

## 配置项

任务专属参数都在 `eval_Aerna/legacy/eval_config/` 下，文件名与任务名一致。每份 YAML 同时配置 ACT 权重及摘要、模型端口和设备、Arena 版本及端口、任务初始化、步数上限、碰撞模式、窗口模式、输出目录以及 LeRobot 记录。箱内放货配置保留 P05～P08 开局信息，默认选择 P05；调整 `slot` 可切换开局。两个取托任务使用固定训练回合 0 的开局快照，并验证任务类型、首个控制帧和初始化摘要。

`server.py` 只加载配置中的 ACT 模型并监听 ZMQ；`pickup_client.py` 根据 `kind` 分发到对应 Arena 初始化流程，记录推理、控制请求、实测状态与终局结果；`closed_loop.py` 为三类任务共用推理及轨迹控制链路；`export_lerobot.py` 将完成回合转换为 LeRobot v3。
