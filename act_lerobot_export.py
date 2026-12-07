"""Use the AGN recorder in its own Python environment."""
import json
from pathlib import Path
import sys

import numpy as np


def main():
    # Load the existing recorder together with its pinned LeRobot codecs.
    sys.path.insert(0, "/home/yyh/project/agn")
    from agent.eval.lerobot_recorder import LerobotEvalRecorder

    run, staging = map(Path, sys.argv[1:])
    recorder = LerobotEvalRecorder(run / "lerobot_dataset", resume_pose_field=None)
    records = json.loads((run / "episodes.json").read_text())
    # Keep dataset indices identical to the indices in run.log.
    for index, result in enumerate(records):
        paths = sorted((staging / str(index)).glob("*.npz"))
        if len(paths) != result["frame_count"]:
            raise ValueError(f"Episode {index} has incomplete staging data")
        recorder.start_episode(0)
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                state = {key: data[key] for key in ("undistorted_image", "undistorted_depth", "undistorted_segment_map")}
                prediction = data["prediction"]
                frame = recorder.build_frame(state, json.loads(str(data["info"])), data["action"],
                                             float(data["reward"]), bool(data["terminated"]),
                                             prediction[:, :4], prediction[:, 4:])
                recorder.add_frame(0, frame)
        recorder.end_episode(0, success=result["success"])
    recorder.finalize()


if __name__ == "__main__":
    main()
