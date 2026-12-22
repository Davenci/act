"""Capture ACT decisions for the AGN LeRobot writer and Data Factory viewer."""
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


class EvalRecording:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.staging = tempfile.TemporaryDirectory(dir=self.root)
        self.buffer = Path(self.staging.name)
        self.timings = []
        self.rows = []

    def observation(self, state, header, frames, info):
        arrays = {}
        for name in ("undistorted_image", "undistorted_depth", "undistorted_segment_map"):
            ref = state[name]
            slot = ref["$frame"]
            meta = header["frames"][slot]
            raw = np.frombuffer(frames[1 + slot], dtype=meta["dtype"]).reshape(meta["shape"])[ref["env"]]
            if name == "undistorted_image":
                arrays[name] = np.asarray(Image.fromarray(raw).resize((224, 224), Image.Resampling.BILINEAR))
            else:
                arrays[name] = cv2.resize(raw.astype(np.float32), (224, 224), interpolation=cv2.INTER_NEAREST)
        return arrays, info

    def frame(self, observation, prediction, outcome, inference_s):
        arrays, info = observation
        after, reward, terminated, truncated = outcome
        index = len(self.rows)
        info = dict(info, err=after.get("err"))
        np.savez_compressed(self.buffer / f"{index:08}.npz", **arrays, prediction=prediction,
                            info=json.dumps(info), action=after["command_velocity"], reward=reward,
                            terminated=terminated, truncated=truncated)
        self.rows.append(reward)
        self.timings.append(inference_s)

    def episode(self, record, total):
        index = record["episode"] - 1
        record.update(frame_count=len(self.rows), episode_return=sum(self.rows), best_reward=max(self.rows))
        with (self.root / "run.log").open("a") as log:
            print(f"Result {index+1}/{total}: env=0 episode={index} success={record['success']} "
                  f"reward={record['episode_return']:.9f} best_reward={record['best_reward']:.9f}", file=log)
        for path in sorted(self.buffer.glob("*.npz")):
            folder = self.buffer / str(index)
            folder.mkdir(exist_ok=True)
            path.rename(folder / path.name)
        self.rows.clear()

    def finish(self, records):
        writer = Path(__file__).with_name("act_lerobot_export.py")
        (self.root / "episodes.json").write_text(json.dumps(records, indent=2))
        subprocess.run(["/home/yyh/.venvs/agn-dataset-eval/bin/python", str(writer), str(self.root),
                        str(self.buffer)], check=True)
        successes = sum(r["success"] for r in records)
        np.savez(self.root / "result.npz", avg_success_rate=successes/len(records), total_episodes=len(records),
                 total_failures=len(records)-successes, avg_episode_reward=np.mean([r["episode_return"] for r in records]),
                 avg_pos_error=np.mean([r["position_error_m"] for r in records]), avg_inference_time=np.mean(self.timings))
        self.staging.cleanup()
