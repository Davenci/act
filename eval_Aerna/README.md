# Arena–ACT 近箱放货评估

适用主机 **4080**。ACT 工作目录 `/home/yyh/project/act`，Arena 工作目录 `/disk1/Arena`。使用各仓库现有 Python 环境。入口从 ACT 仓库根目录按模块运行，结果保存在仓库外。模型服务和仿真客户端互相独立。每次只开一台车、一个货位、一个回合。

按主机上的实际目录名使用 `eval_Aerna`，大小写及拼写须一致。两个命令都在项目根目录执行。`eval_Aerna/` 是代码路径，`/disk1/agn_ckps/act_eval_runs/heli_eu/arena_act/` 是历史及后续结果目录。

## 终端一：模型服务

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.server
```

也可在同一工作目录使用 `bash eval_Aerna/act_eval_server.sh`，参数会传给 `server.py`。

看到 `ACT_ZMQ_READY 127.0.0.1:5557 step=500000` 后保持运行。已有匹配服务时直接运行终端二。该命令只加载模型并监听本机 ZMQ。权重、SHA-256、步数及端口见 `/home/yyh/project/act/eval_Aerna/experiment.json`。客户端握手会检查步数、摘要、采样协议及输入输出形状；旧 `eval_Aerna/legacy/act_eval_server.sh` 使用不同的图像缩放方式，不能配对。

## 终端二：单车仿真客户端

4080 桌面使用 Kit 窗口：

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.client --slots p05 --viz kit
```

桌面也可在同一工作目录使用 `bash eval_Aerna/act_eval_kit.sh --slots p05`。

SSH 无头运行时将 `--viz kit` 改为 `--viz none`。换货位时只需再次运行客户端。客户端先检查服务，再启动本局 Arena，退出后服务可继续使用。新入口在输出根目录加单局锁；请勿同时从旧脚本启动其他仿真。

| 客户端参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--slots` | `p05` | 只接受一个：`p05`、`p06`、`p07`、`p08` |
| `--viz` | `none` | `kit` 显示界面，两者执行相同的闭环评估 |
| `--collision-mode` | `observe` | 接触记日志，保留物理碰撞；正式判定使用 `strict` |
| `--steps` | 700 | 控制步上限，允许 12～700；任务成功、其他失败或越界会提前结束 |
| `--model-port` | 5557 | 对应模型端 `--port`；模型端口冲突时同时改这两处 |
| `--port` | 18409 | 仅供本机 Arena TCP 使用，与模型端口不同 |

## 代码分工

| 路径 | 责任 |
| --- | --- |
| `server.py` | ZMQ 监听、请求校验、计时和返回预测；每个服务实例加载一次权重 |
| `inference.py` | 从根目录 `forklift_model.py` 直接构建 RGB 网络，严格加载参数，执行前向与反归一化，无需训练缓存或日志依赖 |
| `client.py` | 模型握手、单车锁、仿真进程启动和结果目录管理；不加载 PyTorch 或模型 |
| `closed_loop.py` | 每帧请求预测，构造轨迹，记录实测状态和终局判定 |
| `transport.py`、`rgb_input.py` | 通信和 RGB 采样约定 |
| `experiment.json`、`experiment.py` | 共享模型路径、摘要、步数、设备、端口与结果目录 |
| `audit_near_slot.py`、`render_observation.py` | 已完成回合的独立复算与观察视频 |
| `legacy/` | 原根目录的早期双线性模型服务和标准模式客户端，仅供历史复查，不与当前入口混用 |

## 固定开局和判定

Arena 配置：`/disk1/Arena/forklift_arena/scripts/act_eval/near_slot.json`，适配说明见同目录 `README.md`。启动时从本机 Git 导出采集提交 `532aa13c1bf0d0be4abe6f5bd7d81cc4200f6665` 到一次性目录。运行结束后释放临时源码，不依赖历史实验目录。缺少采集提交、运行时版本不匹配、复位或相机校验失败时中止。

数据来源：`/mnt/data/EIC01/arena/dlc/26-12-17/preprocessed/20261217/container_unload_task_split_9_1/test`。本机用已提取的测试回合布局种子和配置重建开局，运行时无需连接云端。任务固定为 `container_unload_task / near_slot`，原生 MPC，10 Hz。仿真全局种子 41，各布局另有独立种子。以下为复现用例，不能代替全测试集成功率。

| 货位 | 测试回合 | 开局已有货位 | 静置拍数 | 采集首个存档时刻 |
| --- | ---: | --- | ---: | ---: |
| P05 | 94 | P07、P08 | 1 | 2 |
| P06 | 56 | P05、P07、P08 | 1 | 2 |
| P07 | 46 | 无 | 10 | 11 |
| P08 | 45 | P07 | 10 | 11 |

`observe` 保留摩擦、承托和物理接触，车体碰撞和禁止接触只记录；初载仍须稳定，终局仍需分离。越界、超时等其他终止条件保留。日志标记 `diagnostic: true`，不得当作正式通过率。`strict` 使用原生任务判定。两种模式都没有预览策略、专家轨迹回放、人工转向或货叉修正规则。

## 推理和控制

1. 客户端将当前 `front_rgb` 的 480×640 RGB 原图发往服务端。服务端按训练规则最近邻采样到 224×224，转换 CHW 并除以 255。模型只接收图像；初始位姿、关节、目标槽与评价数据只用于校验或日志。
2. 使用权重内统计量反归一化，返回 `1×16×7`，依次为 `x, y, sin_yaw, cos_yaw, mast_tilt, lift, sideshift`。车体是当前车体系的相对轨迹，货叉是绝对关节目标，位移单位米、俯仰单位弧度。
3. 静置阶段也记录预测，但仅发送无执行目标的请求。之后每拍重新推理，用 `atan2` 恢复航向，车体第 0 点置为当前原点，提交 16 个车体点和 16 个货叉点。若所有车体点的平面位移均不超过 1e-8 米，只提交货叉首点。
4. 车体第 0 点代表当前，货叉第 0 点代表下一拍。Arena 原生 MPC 按路径进度插值货叉目标，原生队列再延迟 6 拍。模型首点、MPC 指令、生效目标和关节实测值是四个不同量。闭环会累积物理与渲染差异，固定开局并不保证每次轨迹相同。

## 结果和复核

以客户端打印的 `OUTPUT` 为准，每次新建 `/disk1/agn_ckps/act_eval_runs/heli_eu/arena_act/near_slot_<货位>_<模式>_<时间>/`。例中的 `run` 可换成任意本流程已完成的结果目录。

| 文件 | 怎么看 |
| --- | --- |
| `experiment.json`、`near_slot.json`、`openings.json` | 本局模型和仿真配置快照、所选布局 |
| `launch.json`、`arena_runtime.json`、`arena.log` | 实际参数、权重和代码摘要、运行版本、仿真日志 |
| `alignment.json` | `root_error_mm` 是复位三维误差；`frame0_xy_error_cm` 是首个存档时刻平面误差，此时已执行一拍模型动作 |
| `steps.jsonl` | 每帧 `prediction → command → mpc_action → applied → next_fork`、位姿、接触、质量和终止信息。`step` 从 0 计，接触汇总从 1 计 |
| `*_rgb224.npy`、`*.png` | 模型采样输入与部分原图。数组按步数上限预分配，只读取实际完成的步数 |
| `summary.json`、`episodes.json` | 是否为诊断、是否成功、步数、首次接触、触发接触的步数、终止原因与物理证据 |

离线复算不启动仿真。核对每帧模型输出、下发轨迹、状态连续性和留存原图，误差阈值为绝对值 1e-6；生成 `audit.json`。需保留对应权重和原推理设备。复算保留单帧采样数组的内存布局，以避免同样像素在不同张量步幅下出现数值差异。

```bash
cd /home/yyh/project/act
read -r -p "本局 OUTPUT 绝对路径: " run
.venv/bin/python -u -m eval_Aerna.audit_near_slot "$run"
```

观察模式回放：使用实际模型输入和遥测生成 10 Hz 视频，无需重跑仿真。依赖本机 FFmpeg 和 Noto CJK 字体；同名视频已存在时不覆盖。

```bash
cd /home/yyh/project/act
read -r -p "本局 OUTPUT 绝对路径: " run
.venv/bin/python -u -m eval_Aerna.render_observation "$run"
```
