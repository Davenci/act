---
name: act-arena-eval
description: 在 Arena 叉车仿真中使用独立的 ACT ZMQ 模型服务和 Arena 通用客户端评估模型。
triggers:
  - ACT Arena 评估
  - ACT 仿真评估
  - eval_Aerna.server
  - Arena_forklift_clint
  - 叉车 ACT 在线评估
safety:
  - 未获用户明确授权时，只检查配置并提供命令，不启动 Arena 或真实仿真。
  - 执行前核对任务、权重、Arena 配置、输出目录和端口占用。
  - ACT 服务端只加载模型并监听本机 ZMQ；Arena 客户端独立管理仿真。
  - 不终止已有模型服务或其他仿真进程。
---

# ACT 与 Arena 分离评估

4080 上 ACT 项目目录为 `/home/yyh/project/act`，仿真项目目录为 `/disk1/Arena`。模型默认路径和模型端口映射在 ACT 的 `eval_Aerna/models.yaml`；开局、碰撞模式、可视化、步数、回合数和记录目录由 Arena 通用客户端的任务 YAML 管理。

先在 ACT 目录启动对应任务的模型服务：

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.server --task container_unload_task
```

要临时换权重，可追加 `--checkpoint /绝对路径/权重.pt`。服务出现 `ACT_ZMQ_READY` 后，在另一个终端用 Arena 通用客户端启动同名任务：

```bash
cd /disk1/Arena/forklift_arena/tools/Arena_forklift_clint && python3 -B -u client.py --task container_unload_task
```

放货任务需在两端都使用 `container_unload_task`；暂存区取托和箱内取托并退出分别使用 `staging_load_task` 与 `container_load_exit_task`。不要用 ACT 仓库 `legacy/` 下的旧仿真入口替代 Arena 通用客户端。
