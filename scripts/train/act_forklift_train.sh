#!/usr/bin/env bash
# ACT forklift training launcher for the configured 4080 PAI submission host.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data_root="/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/train"
cache_root="/mnt/data/usr/yuanyh/cache/act_forklift_decoded"
label=""
resume_checkpoint=""
gpus=2
cpu_per_gpu=8
mem_per_gpu=48
shm=""
priority=9
episodes=3487
steps=10000
batch=8
workers=4
image_size=224
learning_rate=0.00001
mlflow_uri="https://mlflow.seer-robotics.cn"
mlflow_experiment="pretrain-fm"
mlflow_enabled=1
project="opendm"
image="plane-gs-registry-vpc.cn-shanghai.cr.aliyuncs.com/eic01/opendm:opendm"
pai="/home/yyh/project/aliyun/aliyun_agent/scripts/pai"
remote_host="aliyun"
snapshot_root="/mnt/data/usr/yuanyh/codes/runs"
output_root="/mnt/data/usr/yuanyh/runs"
submit=0

usage() {
  cat <<'EOF'
Usage: act_forklift_train.sh --label NAME [options]
  --data PATH             LeRobot dataset root
  --label NAME            unique experiment label
  --gpus N                GPU count (default: 2)
  --cpus-per-gpu N        CPUs per GPU (default: 8)
  --mem-per-gpu GiB       memory per GPU (default: 48)
  --shm SIZE              shared memory (default: total memory)
  --priority N            DLC priority (default: 9)
  --episodes N            episodes (default: 3487)
  --steps N               total target optimizer steps (default: 10000)
  --resume PATH           resume from a checkpoint and continue to total target steps
  --batch N               per-GPU batch size (default: 8)
  --workers N             rolling loaders and dataloader workers per rank (default: 4)
  --cache-root PATH       decoded cache on CPFS
  --image-size N          square input size (default: 224)
  --lr RATE               learning rate (default: 1e-5)
  --mlflow-uri URI        tracking server
  --mlflow-experiment N   experiment name (default: act-forklift)
  --no-mlflow             disable metric logging
  --submit                submit; without it only preview
EOF
}
die() { echo "Error: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) data_root="$2"; shift 2 ;;
    --cache-root) cache_root="$2"; shift 2 ;;
    --label) label="$2"; shift 2 ;;
    --resume) resume_checkpoint="$2"; shift 2 ;;
    --gpus) gpus="$2"; shift 2 ;;
    --cpus-per-gpu) cpu_per_gpu="$2"; shift 2 ;;
    --mem-per-gpu) mem_per_gpu="$2"; shift 2 ;;
    --shm) shm="$2"; shift 2 ;;
    --priority) priority="$2"; shift 2 ;;
    --episodes) episodes="$2"; shift 2 ;;
    --steps) steps="$2"; shift 2 ;;
    --batch) batch="$2"; shift 2 ;;
    --workers) workers="$2"; shift 2 ;;
    --image-size) image_size="$2"; shift 2 ;;
    --lr) learning_rate="$2"; shift 2 ;;
    --mlflow-uri) mlflow_uri="$2"; shift 2 ;;
    --mlflow-experiment) mlflow_experiment="$2"; shift 2 ;;
    --no-mlflow) mlflow_enabled=0; shift ;;
    --submit|--yes) submit=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

[[ -n "$label" ]] || die "--label is required"
[[ "$label" =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid label"
[[ "$data_root" = /* ]] || die "dataset path must be absolute"
for number in "$gpus" "$cpu_per_gpu" "$mem_per_gpu" "$episodes" "$steps" "$batch" "$workers" "$image_size"; do
  [[ "$number" =~ ^[0-9]+$ ]] || die "integer options must be non-negative integers"
done
(( gpus > 0 && episodes > 0 && steps > 0 && batch > 0 )) || die "gpus, episodes, steps and batch must be positive"
[[ -x "$pai" ]] || die "PAI CLI not found: $pai"
[[ -f "$repo_dir/train_forklift.py" ]] || die "train_forklift.py not found in $repo_dir"
if [[ -n "$resume_checkpoint" ]]; then
  [[ "$resume_checkpoint" = /* ]] || die "resume checkpoint path must be absolute"
  ssh "$remote_host" "test -f '$resume_checkpoint'" || die "resume checkpoint not found on shared storage"
fi
[[ -n "$shm" ]] || shm="$((mem_per_gpu * gpus))Gi"

mlflow_user=""
mlflow_password=""
if [[ "$mlflow_enabled" == 1 ]]; then
  secret_file="/home/yyh/project/aliyun/aliyun_agent/.env.secret"
  [[ -f "$secret_file" ]] || die "MLflow credentials file is missing: $secret_file"
  mlflow_user="$(sed -n 's/^MLFLOW_TRACKING_USERNAME=//p' "$secret_file" | head -1)"
  mlflow_password="$(sed -n 's/^MLFLOW_TRACKING_PASSWORD=//p' "$secret_file" | head -1)"
  [[ -n "$mlflow_user" && -n "$mlflow_password" ]] || die "MLflow credentials are not configured"
fi

head_sha="$(git -C "$repo_dir" rev-parse --short=7 HEAD)"
snapshot_name="$(date +%Y%m%d)-$head_sha-$label"
snapshot_dir="$snapshot_root/$snapshot_name"
output_dir="$output_root/$(date +%Y%m%d-%H%M%S)-act-$label"
cmd_dir="$HOME/.cache/act_forklift"
cmd_file="$cmd_dir/cmd-$label.txt"

mkdir -p "$cmd_dir"
if ssh "$remote_host" "test -e '$snapshot_dir'"; then
  die "snapshot already exists: $snapshot_dir; choose a new label"
fi
tar -czf - -C "$repo_dir" --exclude=.git --exclude=outputs --exclude=__pycache__ . |
  ssh "$remote_host" "mkdir -p '$snapshot_dir' && tar -xzf - -C '$snapshot_dir'"

cat > "$cmd_file" <<EOF
cd $snapshot_dir
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_ROOT=$data_root
export OUTPUT_DIR=$output_dir
EOF
if [[ "$mlflow_enabled" == 1 ]]; then
  cat >> "$cmd_file" <<EOF
export MLFLOW_ENABLE=1
export MLFLOW_TRACKING_URI=$mlflow_uri
export MLFLOW_EXPERIMENT_NAME=$mlflow_experiment
export MLFLOW_RUN_NAME=$label
EOF
else
  echo "export MLFLOW_ENABLE=0" >> "$cmd_file"
fi
cat >> "$cmd_file" <<EOF
mkdir -p "\$OUTPUT_DIR"
python3 -m pip install --disable-pip-version-check -q pyarrow av pillow mlflow
torchrun --standalone --nnodes=1 --nproc_per_node=$gpus train_forklift.py --data "\$DATA_ROOT" --cache-root $cache_root --output "\$OUTPUT_DIR" --episodes $episodes --epochs 1 --batch-size $batch --workers $workers --image-size $image_size --lr $learning_rate --max-steps $steps --amp --log-every 10 --save-every 1000 --run-name $label --frames-per-shard 32768 --cache-build-workers 8 --rolling-window 512 \
  $([[ -n "$resume_checkpoint" ]] && echo "--resume $resume_checkpoint")
EOF

description="CODE_COMMIT=$head_sha / act_forklift / $gpus GPU / episodes=$episodes / steps=$steps / batch_per_gpu=$batch / resume=$([[ -n "$resume_checkpoint" ]] && echo yes || echo no) / mlflow=$mlflow_enabled"
pai_args=(dlc create --project "$project" --name "act-$label" --description "$description" --cmd-file "$cmd_file" --gpus "$gpus" --per-gpu-cpu "$cpu_per_gpu" --per-gpu-mem "$mem_per_gpu" --shm "$shm" --priority "$priority" --image "$image")
if [[ "$mlflow_enabled" == 1 ]]; then
  pai_args+=(--env "MLFLOW_ENABLE=1" --env "MLFLOW_TRACKING_URI=$mlflow_uri"
    --env "MLFLOW_EXPERIMENT_NAME=$mlflow_experiment" --env "MLFLOW_RUN_NAME=$label"
    --env "MLFLOW_TRACKING_USERNAME=$mlflow_user" --env "MLFLOW_TRACKING_PASSWORD=$mlflow_password")
fi
[[ $submit == 1 ]] && pai_args+=(--yes)

echo "ACT forklift DLC training"
echo "  source: $repo_dir"
echo "  snapshot: $snapshot_dir"
echo "  dataset: $data_root"
echo "  decoded cache: $cache_root (disk L1 + rolling /dev/shm window)"
echo "  resources: $gpus GPU, $((cpu_per_gpu * gpus)) CPU, $((mem_per_gpu * gpus)) GiB, shm=$shm"
echo "  episodes=$episodes steps=$steps per-GPU-batch=$batch image_size=$image_size"
[[ -n "$resume_checkpoint" ]] && echo "  resume: $resume_checkpoint"
echo "  output: $output_dir"
echo "  MLflow: $([[ $mlflow_enabled == 1 ]] && echo "$mlflow_uri / $mlflow_experiment" || echo disabled)"
echo "  mode: $([[ $submit == 1 ]] && echo SUBMIT || echo PREVIEW ONLY)"
"$pai" "${pai_args[@]}"
