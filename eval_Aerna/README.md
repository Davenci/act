# ACT 模型服务

ACT 仓库负责加载权重、按训练预处理 RGB 图像、执行模型推理，并通过本机 ZMQ 返回预测。仿真初始化、场景配置、碰撞设置、回合管理和数据记录由 Arena 仓库负责。

先在 4080 的 ACT 仓库启动对应模型服务：

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.server --task container_unload_task
```

需要临时换权重时，追加 `--checkpoint /绝对路径/权重.pt`。默认权重和模型端口映射见 `eval_Aerna/models.yaml`。

再从 Arena 仓库启动仿真客户端，两端必须使用同一任务名：

```bash
cd /disk1/Arena/forklift_arena/tools/Arena_forklift_clint && python3 -B -u client.py --task container_unload_task
```

`container_unload_task`、`staging_load_task` 和 `container_load_exit_task` 使用各自任务配置。仿真参数全部由 Arena 客户端管理，不从 ACT 服务端传入。

## 模型服务范围

`server.py` 只管理 ACT 模型服务；`inference.py` 加载模型并执行前向；`rgb_input.py` 固定训练时的 RGB 采样约定；`temporal_ensemble.py` 与 `models.yaml` 管理模型输出时间集成、权重路径和 ZMQ 端口。

服务端固定监听 `127.0.0.1`，使用 `cuda:0`，并返回实际加载的步数和权重摘要用于运行记录。配置不固定权重步数或摘要，因此换权重只需修改模型路径或用 `--checkpoint` 覆盖。

旧的 ACT 仿真编排器和离线结果工具已移到 `eval_Aerna/legacy/` 保存，不是当前仿真入口。当前仿真入口只在 Arena 仓库。
