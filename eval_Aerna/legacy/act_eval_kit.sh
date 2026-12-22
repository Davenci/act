#!/usr/bin/env bash
# 启动 ACT 评估客户端 + 带 kit 画面的 Arena（终端 2，需先启动终端 1）。
# 默认：standard 模式，输出目录按当前时分秒命名；回合失败后保持 kit 窗口，按回车再关闭。
# 用法：bash eval_Aerna/legacy/act_eval_kit.sh [--output <目录>] [--unload-mode near_slot] [客户端其他参数...]
set -euo pipefail
cd "$(dirname "$0")/../.."
OUTPUT="/disk1/agn_ckps/act_eval_runs/heli_eu/act_500k_zmq_kit_$(date +%H%M%S)"
exec .venv/bin/python -m eval_Aerna.legacy.act_arena_client \
  --output "$OUTPUT" \
  --unload-mode standard \
  --fork-pitch-mode model \
  --viz kit \
  --warmup-steps 10 \
  --num-envs 1 \
  --num-episodes 1 \
  --seed 41 \
  --max-steps 700 \
  "$@"
