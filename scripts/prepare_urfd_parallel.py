"""Download all 70 side-view URFD videos, then write unbalanced windows.

    python scripts/prepare_urfd_parallel.py --out data/urfd --workers 4
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from falldet.urfd import ADLS, FALLS, LABEL_FILES, download, make_segments, read_labels, write_rgb_video


def prepare(out: Path, workers: int) -> None:
    raw, videos = out / "raw", out / "videos"
    for name in LABEL_FILES:
        download(name, raw)
    labels = read_labels(raw)
    videos.mkdir(parents=True, exist_ok=True)

    def one(seq: str) -> tuple[str, int, int]:
        dst = videos / f"{seq}-cam0.mp4"
        if dst.exists():
            cap = cv2.VideoCapture(str(dst))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if n > 0:
                return seq, 0, n
        n = write_rgb_video(download(f"{seq}-cam0.mp4", raw), dst, False)
        if n < 4:
            raise RuntimeError(f"Invalid/empty URFD video: {seq}")
        return seq, 0, n

    built = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, seq) for seq in [*FALLS, *ADLS]]
        for future in as_completed(futures):
            item = future.result()
            built.append(item)
            print(f"prepared {len(built)}/70: {item[0]} ({item[2]} frames)", flush=True)
    built.sort()
    rows = make_segments(built, labels, 100, 10, "down")
    with open(out / "segments.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "label", "start", "end", "group"])
        writer.writeheader()
        writer.writerows(rows)
    print("windows:", {c: sum(r["label"] == c for r in rows) for c in ("fall", "no_fall")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/urfd"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")
    prepare(args.out, args.workers)
