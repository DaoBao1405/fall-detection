"""Resume dataset preparation, extract missing poses, then tune all six models.

    python -u scripts/run_optimization.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def run(*args: str) -> None:
    print("RUN", " ".join(args), flush=True)
    subprocess.check_call([sys.executable, "-X", "utf8", "-u", *args], cwd=PROJECT)


def main() -> None:
    run("scripts/prepare_urfd_parallel.py", "--out", "data/urfd", "--workers", "4")
    run("-m", "falldet.extract_poses", "--videos", "data/urfd/videos",
        "--segments", "data/urfd/segments.csv", "--out", "data/poses/urfd_all_s10",
        "--weights", "yolo11n-pose.pt", "--imgsz", "640", "--resize-width", "0", "--device", "cpu")
    root = PROJECT / "data/poses/urfd_all_s10"
    with open(PROJECT / "data/urfd/segments.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        path = root / row["label"] / f"{Path(row['video']).stem}_{row['start']}_{row['end']}.npz"
        with np.load(path) as z:
            keypoints = z["keypoints"]
            if (keypoints.shape != (int(row["end"]) - int(row["start"]), 17, 3)
                    or not np.isfinite(keypoints).all() or tuple(z["size"]) != (320, 240)
                    or str(z["group"]) != row["group"]):
                raise ValueError(f"Invalid pose file: {path}")
    if len(list(root.rglob("*.npz"))) != len(rows) or len(rows) != 610:
        raise ValueError("Expected exactly 610 URFD windows")
    metadata = dict(dataset="URFD", cameras=[0], source="RGB half of original MP4", source_size=[320, 240],
                    weights="yolo11n-pose.pt", weights_sha256=hashlib.sha256((PROJECT / "yolo11n-pose.pt").read_bytes()).hexdigest(),
                    imgsz=640, frame_step=1, resize_width=0, window=100, stride=10,
                    fall_rule="down", balanced=False, n_videos=70, n_windows=610)
    (root / "extraction.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("POSE VALIDATION COMPLETE: 610 finite, correctly labelled windows", flush=True)
    run("scripts/optimize_models.py", "--pose-dir", "data/poses/urfd_all_s10",
        "--epochs", "120", "--patience", "25", "--threads", "2")
    print("ALL SIX MODELS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
