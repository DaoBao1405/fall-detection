"""Real-time fall detection on a video file or webcam.

    python -m falldet.demo --run runs/transformer --source video.mp4 --save out.mp4
    python -m falldet.demo --run runs/transformer --source 0          # webcam

A sliding window of the last --window-sec seconds of poses is classified every
--stride frames. A fall alert fires after --consecutive windows in a row give the
fall class a probability of at least --fall-thr.
"""
from __future__ import annotations

import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch

from .constants import SKELETON
from .metrics import FALL_CLASSES
from .models import load_checkpoint
from .pose import YoloPoseEstimator
from .preprocess import prepare_sequence
from .train import resolve_device
from .realtime import LatestCapture, TimedPoseWindow
from .pose_health import assess_pose, CausalPoseRepair, ObservationAlert


def draw_pose(frame: np.ndarray, kpts: np.ndarray, conf_thr: float, color=(0, 255, 0)) -> None:
    for a, b in SKELETON:
        if kpts[a, 2] >= conf_thr and kpts[b, 2] >= conf_thr:
            cv2.line(frame, tuple(map(int, kpts[a, :2])), tuple(map(int, kpts[b, :2])), color, 2)
    for x, y, c in kpts:
        if c >= conf_thr:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 200, 255), -1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory written by falldet.train")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--source", required=True, help="video path or webcam index")
    ap.add_argument("--weights", default="yolo11m-pose.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--imgsz", type=int, default=640, help="pose detector input size")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads")
    ap.add_argument("--warmup-frames", type=int, default=None,
                    help="frames collected before predictions (default: complete window)")
    ap.add_argument("--max-frames", type=int, default=None, help="optional limit for video checks")
    ap.add_argument("--window-sec", type=float, default=None,
                    help="seconds of poses per prediction (default: seq_len frames of the model)")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--predict-sec", type=float, default=0.2,
                    help="minimum interval between live predictions")
    ap.add_argument("--fall-class", default=None, help="default: 'fall' or 'falling_down'")
    ap.add_argument("--fall-thr", type=float, default=None,
                    help="override checkpoint threshold (legacy checkpoints: 0.7)")
    ap.add_argument("--consecutive", type=int, default=2)
    ap.add_argument("--hold-sec", type=float, default=3.0, help="keep the alert banner on screen")
    ap.add_argument("--save", help="write the annotated video here")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    args = ap.parse_args()

    if min(args.imgsz, args.threads, args.stride, args.consecutive) < 1:
        ap.error("imgsz, threads, stride and consecutive must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        ap.error("max-frames must be positive")
    if args.window_sec is not None and args.window_sec <= 0:
        ap.error("window-sec must be positive")
    if args.predict_sec <= 0:
        ap.error("predict-sec must be positive")
    torch.set_num_threads(args.threads)

    device = resolve_device(args.device)
    model, meta = load_checkpoint(f"{args.run}/{args.checkpoint}", device)
    classes, pre = meta["classes"], meta["preprocess"]
    if args.fall_thr is None:
        args.fall_thr = meta.get("decision_threshold", 0.7)
    if not 0 <= args.fall_thr <= 1:
        ap.error("fall-thr must be between zero and one")
    args.fall_class = args.fall_class or next((c for c in FALL_CLASSES if c in classes), None)
    if args.fall_class not in classes:
        raise SystemExit(f"--fall-class {args.fall_class!r} not in model classes {classes}")
    fall_idx = classes.index(args.fall_class)
    pose_device = None if device.type == "cpu" else ("mps" if device.type == "mps" else 0)
    estimator = YoloPoseEstimator(args.weights, pose_device, imgsz=args.imgsz)

    is_webcam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_webcam else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    # Offline video retains frame-index semantics; live history follows capture time.
    window = deque(maxlen=int(round(args.window_sec * fps)) if args.window_sec and not is_webcam else pre["seq_len"])
    minimum = args.warmup_frames if args.warmup_frames is not None else window.maxlen
    if not 1 <= minimum <= window.maxlen:
        cap.release()
        ap.error("warmup-frames must be between one and the window length")
    writer = None
    repair = CausalPoseRepair(pre["conf_thr"], max_gap=0.2)
    alert = ObservationAlert(args.fall_thr, args.consecutive, args.hold_sec)
    observation_state = 'COLLECTING DATA'
    held_count = 0
    timed_window = TimedPoseWindow(args.window_sec or (pre["seq_len"] - 1) / 30.0,
                                  pre["seq_len"]) if is_webcam else None
    live_capture = LatestCapture(cap) if is_webcam else None
    if is_webcam:
        print(f"LIVE: window={timed_window.seconds:.2f}s; prediction interval >= {args.predict_sec:.2f}s; "
              f"threshold={args.fall_thr:.2f}; consecutive={args.consecutive}; newest camera frame only", flush=True)

    label, prob, streak, alert_until, frame_idx = "...", 0.0, 0, -1.0, 0
    t_start = time.perf_counter()
    last_prediction = -float("inf")
    prediction_count = 0
    fall_probability = None
    while True:
        if is_webcam:
            ok, frame, captured_at = live_capture.read()
        else:
            ok, frame = cap.read()
        if not ok:
            break
        raw_kpts = estimator(frame)
        now = time.perf_counter()
        video_t = now - t_start if is_webcam else frame_idx / fps
        health = assess_pose(raw_kpts, pre["conf_thr"])
        if is_webcam and estimator.track_reacquired:
            repair.reset()
            timed_window = TimedPoseWindow(timed_window.seconds, pre["seq_len"])
            alert.streak = 0
            fall_probability = None
            label, prob = '...', 0.0
            print(f't={video_t:.2f}s TRACK REACQUIRED: cleared stale pose history', flush=True)
        sample_time = captured_at if is_webcam else frame_idx / fps
        kpts, held = repair.update(raw_kpts, sample_time)
        held_count = int(held.sum())
        if is_webcam:
            timed_window.append(captured_at, kpts)
            should_predict = timed_window.ready and now - last_prediction >= args.predict_sec
        else:
            window.append(kpts)
            should_predict = frame_idx % args.stride == 0 and len(window) >= minimum
        if should_predict:
            sequence = timed_window.sequence() if is_webcam else np.stack(window)
            x = prepare_sequence(sequence, pre, frame_size=(frame.shape[1], frame.shape[0]))
            with torch.no_grad():
                probs = torch.softmax(model(torch.from_numpy(x)[None].to(device)), 1)[0].cpu().numpy()
            label, prob = classes[int(probs.argmax())], float(probs.max())
            prediction_count += 1
            fall_probability = float(probs[fall_idx])
            last_prediction = now
            observation_state, triggered = alert.update(video_t, fall_probability, health.reliable)
            streak, alert_until = alert.streak, alert.alert_until
            if triggered:
                print(f"[{video_t:8.2f}s] FALL DETECTED (p={probs[fall_idx]:.2f})")
            if is_webcam:
                visible = health.visible
                print(f"t={video_t:.2f}s P(fall)={fall_probability:.4f} "
                      f"pose={visible}/{len(kpts)} window={timed_window.seconds:.2f}s "
                      f"observations={len(timed_window.history)} "
                      f"capture_age={now - captured_at:.3f}s streak={streak} "
                      f"held={held_count} torso={health.torso_visible}/4 "
                      f"state={observation_state}", flush=True)

        # Draw measured joints only; held joints are never presented as observations.
        draw_pose(frame, raw_kpts, pre["conf_thr"])
        display_label = f"{label} {prob:.2f}" if health.reliable else 'POSE LOST / INSUFFICIENT DATA'
        cv2.putText(frame, display_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        quality_text = f'Pose {health.visible}/17 | torso {health.torso_visible}/4 | held {held_count}'
        cv2.putText(frame, quality_text, (10, frame.shape[0] - 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 200, 255), 1)
        if not health.reliable and video_t > alert_until:
            message = 'POSSIBLE FALL / POSE LOST' if video_t <= alert.suspect_until else 'POSE LOST / INSUFFICIENT DATA'
            cv2.putText(frame, message, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        warming = (f"Collecting {min(timed_window.elapsed, timed_window.seconds):.1f}/{timed_window.seconds:.1f}s"
                   if is_webcam else f"Collecting frames {len(window)}/{minimum}")
        status = (warming if fall_probability is None
                  else f"P(fall)={fall_probability:.2f}  threshold={args.fall_thr:.2f}")
        if is_webcam:
            status += f" | window {timed_window.seconds:.1f}s"
        cv2.putText(frame, status, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        if video_t <= alert_until:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 8)
            cv2.putText(frame, "FALL DETECTED", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("fall detection", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        frame_idx += 1
        if args.max_frames is not None and frame_idx >= args.max_frames:
            break

    if live_capture is not None:
        live_capture.close()
    else:
        cap.release()
    if writer is not None:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t_start
    print(f"{frame_idx} frames in {elapsed:.1f}s ({frame_idx / max(elapsed, 1e-9):.1f} FPS)")
    print(f"{prediction_count} predictions; fall threshold {args.fall_thr:.6f}; pose imgsz {args.imgsz}")


if __name__ == "__main__":
    main()
