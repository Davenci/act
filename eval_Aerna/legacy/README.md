> 归档说明：本目录中的 ACT 仿真编排器已由 Arena 通用客户端取代。当前模型服务见上级 `server.py`，仿真客户端位于 `/disk1/Arena/forklift_arena/tools/Arena_forklift_clint`。本目录仅保留旧流程和离线复核工具，不作为当前启动入口。

# 历史 Arena 双端脚本

此目录归档早期标准模式及双线性缩放方案，只用于复查旧实验。当前流程见[上级目录](../README.md)：ACT 只运行模型服务，仿真统一由 Arena 通用客户端启动。

关键词：ACT、Arena、ZMQ、放货（container_unload_task）、standard / near_slot、auto_level

## 架构

```
Arena 评估服务 (TCP 18366, forklift_arena/scripts/evaluate.sh)
        ▲ 长度前缀 JSON + 二进制相机帧（describe / reset / advance / retire）
        │
act_arena_client.py（仿真客户端，act 仓库）
        ▲ ZMQ REQ/REP（tcp://127.0.0.1:5557，multipart JSON + 原始 RGB 字节，批量推理）
        │
act_zmq_server.py（模型服务端，act 仓库，加载 Forklift ACT checkpoint）
```

- 模型输入：Arena 下发的 `front_rgb`（`undistorted_image`，480×640×3 uint8 RGB），服务端按 `infer_from_sim.infer` 同一预处理（PIL bilinear 到 224、`/255`）推理。
- 模型输出：`[N, 16, 7]` 物理单位预测：`[x, y, sin(yaw), cos(yaw), pitch, lift, shift]`。
- 仿真客户端转换（与 AGN `ArenaForkliftClient._trajectory_command` 一致）：
  - `pose = [x, y, atan2(sin, cos)]`，`pose[0] = 0`，坐标系 `frame=body`，`stop_at_goal=false`；
  - `fork_joint_trajectory = pred[:, 4:7]`；`--hold-pitch` 时 pitch 置 `-1`；`--disable-sideshift` 时 shift 置 `0`；
  - 若所有路点 xy 均为 0，则退化为 `fork_target`（保持位置）。
- Arena 以 `--fork-pitch-mode auto_level` 启动时，服务端会把轨迹 pitch 置 0 并逐控制步找平；默认即 auto_level。
- 默认由客户端自动拉起无头 Arena（`--viz none`），结束时自动停止；`--no-launch-arena` 可连接已有 Arena 服务。

## 两条命令

终端 1 —— 启动模型服务端（act 仓库根目录 `/home/yyh/project/act`）：

```bash
cd /home/yyh/project/act
.venv/bin/python -m eval_Aerna.legacy.act_zmq_server \
  --checkpoint /disk1/agn_ckps/act_eval_runs/heli_eu/act-arena-rgb-split-b256-500k-4gpu-20261218_step_000500000.pt \
  --port 5557 \
  --device cuda:0
```

看到 `ACT_ZMQ_READY port=5557 checkpoint=... step=500000 ...` 即就绪。

终端 2 —— 启动仿真客户端（自动拉起无头 Arena 并跑评估）：

```bash
cd /home/yyh/project/act
.venv/bin/python -m eval_Aerna.legacy.act_arena_client \
  --model-port 5557 \
  --task container_unload_task --unload-mode standard \
  --num-envs 3 --num-episodes 3 --max-steps 700 --seed 41 \
  --viz none \
  --output /disk1/agn_ckps/act_eval_runs/heli_eu/<run_name>/standard
```

近箱模式把 `--unload-mode` 换成 `near_slot` 并换输出目录即可。

## 客户端参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model-host` / `--model-port` | `127.0.0.1` / `5557` | ZMQ 模型服务端地址 |
| `--task` | `container_unload_task` | Arena 任务名 |
| `--unload-mode` | 无（Arena 默认 standard） | `standard` / `near_slot`，仅对 `container_unload_task` 生效 |
| `--output` | 必填 | 输出目录，必须不存在或为空 |
| `--num-envs` | `1` | Arena 并行环境数 |
| `--num-episodes` | 等于 `--num-envs` | 总回合数（按完成顺序复用环境） |
| `--max-steps` | `700` | 每回合最大控制步数（同时传给 Arena） |
| `--warmup-steps` | `0` | 开局空命令驻车步数（Arena 保持当前货叉目标、零速） |
| `--seed` | `41` | Arena 启动 seed 与首局 reset seed |
| `--layout-seed` | 无 | 固定 layout seed（与 randomize 互斥，Arena 返回不一致会报错） |
| `--no-eval-randomize` | 随机开启 | 关闭 Arena 场景随机化 |
| `--hold-pitch` | 关 | 下发 pitch=-1（让 Arena 保持/找平） |
| `--disable-sideshift` | 关 | 下发 shift=0 |
| `--save-rgb-every N` | `0` | 每 N 步保存一张前视 RGB 到 `frames/<env>/` |
| `--no-launch-arena` | 自动拉起 | 直接连接已运行在 `--arena-port` 的 Arena 服务 |
| `--arena-root` | `/disk1/Arena` | Arena 仓库 |
| `--isaaclab-root` | `/disk1/Arena/submodules/IsaacLab-Arena` | IsaacLab-Arena 运行时 |
| `--usd-dir` | `/disk1/issc_assets/forklift-arena-db4d0cc.s5eRyN`（或 `FORKLIFT_ARENA_USD_DIR`） | Forklift USD 资产 |
| `--arena-python` | `$ISAACLAB_ARENA_ROOT/.venv/bin/python` | Arena 运行时 Python |
| `--arena-port` | `18366` | Arena 评估端口 |
| `--arena-timeout-s` | `180` | Arena 连接/请求超时 |
| `--ready-timeout` | `300` | 等待 `ARENA_EVAL_READY` 的秒数 |
| `--arena-device` | `cuda:0` | Arena GPU |
| `--viz` | `none` | `none`（无头）或 `kit`（GUI） |
| `--fork-pitch-mode` | `auto_level` | 传给 Arena 并与 `describe` 校验 |
| `--eval-occ` | 关 | 传给 Arena 的 `--eval-occ` |
| `--arena-extra ...` | 无 | 追加给 `evaluate.sh` 的额外参数 |

## 输出产物

- `summary.json`：任务/权重/参数、Arena `describe`、每回合结果（`steps`、`success`、`status`、`termination_terms`、`err`、初始/终态位姿、货叉状态、篇幅）、推理与 `advance` 耗时。
- `episodes/episode_XXX_envY.npz`：逐控制步的 `predictions`（T×16×7）、`rewards`、`terminated/truncated`、`robot_pose_in_world`、`robot_pose_in_container`、`pallet_pose_in_robot`、`fork_joint_state`、`odom_velocity`、`action`、`effective_action`。
- `arena.log`：自动拉起 Arena 时的完整日志（含 `ARENA_EVAL_READY`、`ARENA_EVAL_RESET`）。
- `frames/<env>/`：仅当 `--save-rgb-every > 0` 时生成。

成功判定：`terminated and not truncated and best_reward >= 1.0`。

## ZMQ 协议（服务端 `act_zmq_server.py`）

- 请求 multipart：`[header_json, image_bytes]`
  - `ping`：`{"cmd":"ping","request_id":1}` → `{"ok":true,"pong":true}`
  - `info`：`{"cmd":"info","request_id":2}` → checkpoint、step、device、image_size、horizon、output_dim
  - `infer`：`{"cmd":"infer","request_id":3,"shape":[N,H,W,3],"dtype":"uint8"}` + N 张 uint8 RGB 原始字节
- 响应 multipart：`[reply_json, payload_bytes]`；`infer` 成功时 `payload` 为 float32 `[N,16,7]`（行主序）；失败时 `reply.ok=false`、`reply.error` 给出原因。

## 执行流程与排查

1. 先确认端口空闲：`ss -ltnp | grep -E ':18366|:5557'`；确认输出目录不存在或为空。
2. 先起模型服务端，看到 `ACT_ZMQ_READY` 后再起客户端。
3. 客户端先 ping/info 模型服务端，再拉起 Arena，等待日志出现 `ARENA_EVAL_READY port=18366 envs=N`，再 `describe` 校验 `num_envs` 与 `fork_pitch_mode`。
4. 运行中每回合打印 `START` / `EPISODE`，每 25 步打印 `PROGRESS`；结束后打印 `DONE ... summary=...`。
5. 常见问题：
   - `模型服务端无响应`：模型服务端未启动、端口不一致或 checkpoint 加载失败。
   - `Arena 提前退出`：查看 `--output` 下 `arena.log`；常见为 `FORKLIFT_ARENA_USD_DIR` 未设置/不存在、端口被占用、GPU 显存不足。
   - `Arena advance 失败`：多为命令与观测的 `episode/step` 不匹配或轨迹非法（服务端会在 `arena.log` 记录）。
   - 无法连接已有 Arena：检查 `--no-launch-arena`、`--arena-port`、`--num-envs`、`--fork-pitch-mode` 是否与服务端一致。

## 验证边界

- 该历史工具 只验证“模型输出 → ZMQ → Arena 轨迹命令 → 仿真执行”闭环；模型精度/成功率取决于 checkpoint 与训练数据。
- 自动拉起 Arena 依赖 `/disk1/Arena`、IsaacLab-Arena 运行时和 USD 资产已就绪；客户端不会准备资产。
- 不要用本流程产出 LeRobot 导出数据集；如需回放/录制请另行处理。
