---
name: act-arena-eval
description: 用两条 Python 命令在 Arena 叉车仿真中评估 ACT 模型：ZMQ 模型服务端 + Arena 仿真客户端（自动拉起无头 Arena 评估服务）；包含参数说明、输出格式与常见问题。
triggers:
  - ACT Arena 评估
  - ACT 仿真评估
  - eval_Aerna.server
  - eval_Aerna.client
  - 叉车 ACT 在线评估
safety:
  - 未获用户明确授权时，只检查配置并提供命令，不启动 Arena 或真实仿真。
  - 执行前核对 checkpoint、任务、unload 模式、环境数、回合数、输出目录和端口占用。
  - 客户端只负责本局仿真，不终止已有模型服务或其他仿真进程。
  - 输出目录必须不存在或为空，脚本拒绝覆盖已有结果。
---

# ACT Arena 近箱放货评估

4080 主机工作目录 `/home/yyh/project/act`。先看 [双端手册](../../eval_Aerna/README.md) 和 [实验配置](../../eval_Aerna/experiment.json)。仿真配置在 `/disk1/Arena/forklift_arena/scripts/act_eval/near_slot.json`。模块名严格使用 `eval_Aerna`。

1. 检查模型端口 5557 和 Arena 本机端口 18409、显存及已运行的服务。已有匹配的模型服务时直接复用。模型服务和仿真客户端分别启动。
2. 仅 `container_unload_task`、`near_slot`、一台车、一个回合，P05 至 P08 每次选择一个。默认 `observe` 记录碰撞并保留物理接触；`strict` 使用原生判定。诊断结果不能计入正式通过率。
3. 客户端发送一张 480×640 前视 RGB。服务端最近邻采样至 224×224，返回 16×7 预测。只用原生 MPC，无专家回放或货叉修正。旧版流程归档在 `eval_Aerna/legacy/`，不要混用。

终端一，仅当没有匹配的模型服务时运行：

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.server
```

终端二，按请求选择 `--viz none` 或桌面 `--viz kit`：

```bash
cd /home/yyh/project/act && .venv/bin/python -u -m eval_Aerna.client --slots p05 --viz none
```

核对 `OUTPUT` 目录的 `alignment.json`、`steps.jsonl`、`summary.json` 和 `arena.log`。复算及回放命令见双端手册。报告时区分流程是否完成和放货是否成功。
