# 叉车训练工具

从 ACT 仓库根目录运行。4080 上工作目录为 `/home/yyh/project/act`。以下仅说明脚本入口，不自动上传或提交任务。

| 文件 | 用途 |
| --- | --- |
| `act_forklift_train.sh` | 旧 RGB 实验的提交工具。以脚本位置向上两级定位仓库，训练入口仍为根目录 `train_forklift.py`。查看参数使用 `--help`；普通预览也会同步代码快照。 |
| `act_depth_c_dlc.sh` | 历史深度实验 C 的固定云端快照，非当前 Arena 训练配置。 |
| `build_forklift_cache.py` | 旧 RGB 数据缓存构建，实际构建需要训练环境的 `rolling_cache`。 |

```bash
cd /home/yyh/project/act && bash scripts/train/act_forklift_train.sh --help
```

```bash
cd /home/yyh/project/act && .venv/bin/python -m scripts.train.build_forklift_cache --help
```

独立的 Arena 云端训练提交脚本仍在 4080 的 `/disk1/train_scr/scripts/act/`。本次目录整理不修改云端代码或快照。
