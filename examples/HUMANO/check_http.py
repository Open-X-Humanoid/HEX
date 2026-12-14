"""Check a live HEX service with recorded training frames (not an evaluation)."""

import argparse
import json
import os
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import requests

from humano.policy.server import numpy_deserialize, numpy_serialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:22085")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[3]
    humano_root = workspace / "HUMANO"
    if not (humano_root / "src/humano").is_dir():
        humano_root = workspace / "code/HUMANO"
    humano_root = Path(os.environ.get("HUMANO_ROOT", humano_root))
    tasks = json.loads((humano_root / "configs/suites/basic.json").read_text())["tasks"]
    results = []
    args.output.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    def infer(payload):
        started = time.monotonic()
        response = session.post(args.url + "/act", data=json.dumps(payload, default=numpy_serialize), timeout=300)
        response.raise_for_status()
        decoded = json.loads(response.text, object_hook=numpy_deserialize)
        action = np.asarray(decoded["action"])
        assert action.shape == (40, 78) and np.isfinite(action).all(), action.shape
        return action, time.monotonic() - started

    for task in tasks:
        root = humano_root / "data/train/basic" / task
        modality = json.loads((root / "meta/modality.json").read_text())["state"]
        columns = sorted({part.get("original_key", "observation.state") for part in modality.values()} | {"task_index"})
        rows = pq.read_table(root / "data/chunk-000/episode_000000.parquet", columns=columns).slice(0, args.frames).to_pylist()
        instructions = {x["task_index"]: x["task"] for x in map(json.loads, (root / "meta/tasks.jsonl").read_text().splitlines())}
        video = root / "videos/chunk-000/observation.images.ego_view/episode_000000.mp4"
        with av.open(str(video)) as container:
            images = []
            for frame in container.decode(video=0):
                images.append(frame.to_ndarray(format="rgb24"))
                if len(images) == args.frames:
                    break
        assert len(images) == len(rows) == args.frames
        response = session.post(args.url + "/reset", timeout=30)
        response.raise_for_status()
        actions, timings = [], []
        payloads = []
        for image, row in zip(images, rows):
            state = {name: np.asarray(row[part.get("original_key", "observation.state")][part["start"]:part["end"]], dtype=np.float32) for name, part in modality.items()}
            payload = dict(image={"ego_view": image}, instruction=instructions[row["task_index"]], state=state,
                           history={}, condition={}, gt_action=[], dataset_name="sonic", timestamp="0", inference_seed=42)
            action, latency = infer(payload)
            payloads.append(payload)
            actions.append(action)
            timings.append(latency)
        session.post(args.url + "/reset", timeout=30).raise_for_status()
        repeated, _ = infer(payloads[0])
        np.testing.assert_allclose(repeated, actions[0], atol=1e-4, rtol=1e-4)
        np.save(args.output / f"{task}.npy", np.stack(actions))
        results.append(dict(task=task, frames=len(actions), action_shape=[40, 78], finite=True,
                            reset_reproducible=True, latency_seconds=timings))
        (args.output / "summary.json").write_text(json.dumps(dict(source="training episode 0; inference check only, not task evaluation", tasks=results), indent=2))
        print(json.dumps(results[-1]), flush=True)
    session.post(args.url + "/reset", timeout=30).raise_for_status()


if __name__ == "__main__":
    main()
