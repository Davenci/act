#!/usr/bin/env bash
set -euo pipefail
case "${1:---preview}" in
  --preview) flags=() ;;
  --submit) flags=(--yes) ;;
  *) echo 'Usage: act_depth_c_dlc.sh [--preview|--submit]' >&2; exit 2 ;;
esac
agent=/home/yyh/project/aliyun/aliyun_agent
run=act-depth-c-b128-1m-$(date +%Y%m%d-%H%M%S)
cmd=$(mktemp)
trap 'rm -f -- "$cmd"' EXIT
cat > "$cmd" <<EOF
cd /mnt/data/usr/yuanyh/codes/runs/act-depth-c-E3J5Fs/code || exit 1
set -eu
export OUTPUT_DIR=/mnt/data/usr/yuanyh/runs/$run
EOF
cat >> "$cmd" <<'EOF'
export NCCL_IB_DISABLE=1 MLFLOW_ENABLE=1 MLFLOW_EXPERIMENT_ID=11 MLFLOW_TRACKING_URI=https://mlflow.seer-robotics.cn
data=/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/process/261126_train
cache=/mnt/data/usr/yuanyh/cache/act_depth_c_full
python3 -c 'import torch,av,pyarrow,mlflow' || python3 -m pip install --disable-pip-version-check pyarrow av mlflow-skinny
python3 forklift_processed.py --data "$data" --cache "$cache"
torchrun --standalone --nproc_per_node=4 train_forklift_depth.py --backend nccl --data "$data" --cache "$cache" --output "$OUTPUT_DIR" --batch-size 128 --steps 1000000 --save-every 1000 --workers 4 --lr 0.00001
EOF
secret=$agent/.env.secret
auth=()
for key in MLFLOW_TRACKING_USERNAME MLFLOW_TRACKING_PASSWORD; do
  value=$(sed -n "s/^${key}=//p" "$secret" | head -1)
  [[ -n $value ]] || { echo "Missing MLflow configuration: $key" >&2; exit 1; }
  auth+=(--env "$key=$value")
done
"$agent/scripts/pai" dlc create --project opendm --name "$run" --description 'CODE_COMMIT=12868fc / ACT C smoke E3J5Fs snapshot / 4 GPUs / batch 128 / 1M steps' --cmd-file "$cmd" --image plane-gs-registry-vpc.cn-shanghai.cr.aliyuncs.com/eic01/opendm:opendm --gpus 4 --per-gpu-cpu 8 --per-gpu-mem 48 --shm 192Gi --priority 9 "${auth[@]}" "${flags[@]}"
