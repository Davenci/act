#!/usr/bin/env bash
# 启动 ACT 模型的 ZMQ 服务端（终端 1）。
# 用法：bash eval_Aerna/legacy/act_eval_server.sh [额外参数...]
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -m eval_Aerna.legacy.act_zmq_server \
  --checkpoint /disk1/agn_ckps/act_eval_runs/heli_eu/act-arena-rgb-split-b256-500k-4gpu-20261218_step_000500000.pt \
  --port 5557 \
  --device cuda:0 \
  "$@"
