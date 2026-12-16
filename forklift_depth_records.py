"""Rank-zero experiment records. Only JSON documents are uploaded to MLflow."""
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import torch


class DepthRun:
    def __init__(self, args, dataset):
        self.root = args.output / 'records'
        self.online = os.environ.get('MLFLOW_ENABLE') == '1'
        if self.online:
            import mlflow
            self.mlflow = mlflow
            mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])
            mlflow.start_run(experiment_id=os.environ.get('MLFLOW_EXPERIMENT_ID', '11'),
                             run_name=args.output.name)
        self.record('data/info.json', dataset.info)
        self.record('config/train.json', dict(vars(args), world_size=int(os.getenv('WORLD_SIZE', 1)),
                    effective_samples=args.limit_frames or len(dataset), seed=42, loss='smooth_l1',
                    supervised_dims=[0, 1, 2, 3, 5, 6]))
        repo = Path(__file__).resolve().parent
        files = ['train_forklift_depth.py', 'forklift_depth_records.py', 'forklift_processed.py',
                 'forklift_model.py', 'forklift_depth_aug.py']
        revision = subprocess.check_output(['git', '-c', f'safe.directory={repo}', '-C', str(repo),
                                            'rev-parse', 'HEAD'], text=True).strip()
        self.record('source/revision.json', dict(base_commit=revision, sha256={
            name: hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in files}))
        gpus = [dict(index=i, model=torch.cuda.get_device_name(i),
                     bytes=torch.cuda.get_device_properties(i).total_memory,
                     capability=torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]
        self.record('system/runtime.json', dict(gpus=gpus, driver=subprocess.check_output(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines()[0],
            python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
            nccl=torch.cuda.nccl.version(), platform=platform.platform(), hostname=platform.node()))
        self.best = float('inf')

    def record(self, key, data):
        path = self.root/key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str) + '\n')
        if self.online:
            self.mlflow.log_artifact(str(path), artifact_path=str(Path(key).parent))

    def model_config(self, model):
        transformer = model.transformer
        encoder = transformer.encoder.layers[0]
        conv = model.backbone[0].body.conv1
        return {
            'architecture': type(model).__name__,
            'visual_encoder': {'name': 'resnet18', 'channels': ['depth_m', 'pallet_mask'],
                               'input_shape': ['B', conv.in_channels, 224, 224],
                               'stem_width': conv.out_channels, 'kernel': conv.kernel_size,
                               'stride': conv.stride, 'feature_channels': model.input_proj.in_channels,
                               'position_encoding': type(model.backbone[1]).__name__},
            'state': {'field': 'fork_joint_state', 'input_dim': model.state_proj.in_features,
                      'projection_dim': model.state_proj.out_features, 'fusion': 'add to proprio token'},
            'transformer': {'hidden_dim': model.query_embed.embedding_dim,
                            'encoder_layers': len(transformer.encoder.layers),
                            'decoder_layers': len(transformer.decoder.layers),
                            'heads': encoder.self_attn.num_heads, 'feedforward_dim': encoder.linear1.out_features,
                            'dropout': encoder.dropout.p, 'activation': encoder.activation.__name__,
                            'pre_norm': encoder.normalize_before, 'context_tokens': model.context.shape[0],
                            'return_intermediate': transformer.decoder.return_intermediate,
                            'prediction_decoder_index_zero_based': 0},
            'output': {'shape': ['B', model.query_embed.num_embeddings, model.action_head.out_features],
                       'fields': ['x', 'y', 'sin_yaw', 'cos_yaw', 'mast_tilt', 'lift', 'sideshift'],
                       'supervised_indices': [0, 1, 2, 3, 5, 6]},
            'parameters': {'total': sum(p.numel() for p in model.parameters()),
                           'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)},
            'modules': str(model).splitlines(),
        }

    def metrics(self, step, metrics):
        path = self.root/'logs/metrics.jsonl'
        path.parent.mkdir(exist_ok=True)
        with path.open('a') as stream:
            stream.write(json.dumps(dict(step=step, metrics=metrics))+'\n')
        if self.online:
            self.mlflow.log_metrics(metrics, step=step)

    def checkpoint(self, path, step, loss):
        entry = dict(path=str(path.resolve()), step=step, bytes=path.stat().st_size,
                     metric='train/loss', value=loss, selection='minimum among checkpoint steps')
        self.record(f'checkpoints/step_{step:09d}.json', entry)
        if loss < self.best:
            self.best = loss
            self.record('best_checkpoint/reference.json', entry)

    def finish(self, step):
        self.record('logs/summary.json', dict(optimizer_steps=step, best_saved_train_loss=self.best))
        if self.online:
            self.mlflow.log_artifact(str(self.root/'logs/metrics.jsonl'), artifact_path='logs')
            self.mlflow.end_run()
