"""One-shot Google Colab GPU script: download GMDCSA24 + caucafall + le2i and extract YOLO11n poses.

Produces a compact zip file ``omnifall_poses_3ds.zip`` (~10-15 MB) containing only the
extracted ``.npz`` pose clips (train/val/test x fall/no_fall), ready to unpack into
``data/poses/omnifall/staged_3ds`` on the local laptop.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], env: dict | None = None) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    components = ["GMDCSA24", "caucafall", "le2i"]
    work = Path("/content/fall_omnifall")
    meta = work / "meta"
    poses = work / "poses" / "staged_3ds"
    videos = Path.home() / ".cache" / "omnifall" / "videos"
    meta.mkdir(parents=True, exist_ok=True)

    # 1. Resolve bundled ffmpeg from imageio-ffmpeg
    import imageio_ffmpeg
    env = os.environ.copy()
    env["OMNIFALL_FFMPEG"] = imageio_ffmpeg.get_ffmpeg_exe()

    # 2. Download & prepare videos (fast on Colab datacenter network)
    run(["omnifall", "prepare", *components, "--yes", "--workers", "4"], env=env)

    # 3. Build binary 3.333s cross-subject segment CSV
    csv_path = meta / "staged_3ds.csv"
    run([
        sys.executable, "-m", "falldet.omnifall",
        "--components", *components,
        "--label-map", "binary",
        "--window-sec", "3.333",
        "--out", str(csv_path),
    ], env=env)

    # 4. Extract 2D poses on Colab GPU (cuda:0) using yolo11n-pose.pt (matches webcam model)
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    run([
        sys.executable, "-m", "falldet.extract_poses",
        "--videos", str(videos),
        "--segments", str(csv_path),
        "--out", str(poses),
        "--weights", "yolo11n-pose.pt",
        "--device", device,
        "--imgsz", "640",
        "--resize-width", "640",
    ], env=env)

    # 5. Zip compact .npz poses for quick download back to laptop
    archive = shutil.make_archive("/content/omnifall_poses_3ds", "zip", root_dir=poses)
    size_mb = Path(archive).stat().st_size / (1024 * 1024)
    print(f"\nDONE! Saved compact pose archive: {archive} ({size_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
