"""Real-time fall detection on a video file or webcam (improved 2026-12-02 runtime).

Supports single-model or lightweight multi-model ensemble (--runs), ObservationGuard
with brief-loss grace period, smooth TimedPoseWindow resampling, EMA + hysteresis
FallDecision, optional audio beep alert, and live FPS overlay.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from dataclasses import asdict

import cv2
import numpy as np
import torch

from .constants import BODY15_SKELETON
from .metrics import FALL_CLASSES
from .models import load_checkpoint
from .pose import YoloPoseEstimator
from .preprocess import mask_low_confidence, prepare_sequence, to_body15
from .train import resolve_device
from .realtime import LatestCapture, TimedPoseWindow
from .observation import FallDecision, ObservationGuard, QualityConfig
from .diagnostics import DiagnosticRecorder


def draw_pose(frame: np.ndarray, kpts: np.ndarray, conf_thr: float, color=(0, 255, 0)) -> None:
    for a, b in BODY15_SKELETON:
        if kpts[a, 2] >= conf_thr and kpts[b, 2] >= conf_thr:
            cv2.line(frame, tuple(map(int, kpts[a, :2])), tuple(map(int, kpts[b, :2])), color, 2)
    for x, y, c in kpts:
        if c >= conf_thr:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 200, 255), -1)


def play_alarm_async(repeats: int = 3) -> None:
    """Play a distinct two-tone fall alarm in a background daemon thread (never blocks FPS)."""
    def _alarm():
        try:
            import winsound
            for _ in range(repeats):
                winsound.Beep(1400, 180)
                winsound.Beep(950, 180)
        except Exception:
            try:
                import winsound
                winsound.MessageBeep(winsound.MB_ICONHAND)
            except Exception:
                pass
    threading.Thread(target=_alarm, daemon=True).start()


def save_alert_snapshot(frame: np.ndarray, alert_dir: str | Path, prob: float) -> Path:
    """Save an annotated JPEG snapshot when FALL DETECTED triggers."""
    out_dir = Path(alert_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = out_dir / f"fall_{stamp}_p{int(round(prob * 100)):02d}.jpg"
    cv2.imwrite(str(out_path), frame)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="single run directory written by falldet.train")
    ap.add_argument("--runs", nargs="+", help="one or more run directories (ensemble average)")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--source", required=True, help="video path or webcam index")
    ap.add_argument("--weights", default="yolo11n-pose.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pose-device", default=None, help="override pose device, e.g. intel:gpu, cpu, 0")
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
    ap.add_argument("--target-fps", type=int, default=30,
                    help="requested webcam capture FPS (default: 30)")
    ap.add_argument("--fall-class", default=None, help="default: 'fall' or 'falling_down'")
    ap.add_argument("--fall-thr", type=float, default=None,
                    help="override checkpoint threshold (default: 0.5)")
    ap.add_argument("--reset-thr", type=float, default=0.4,
                    help="hysteresis lower threshold to reset streak")
    ap.add_argument("--ema-alpha", type=float, default=0.65,
                    help="EMA smoothing weight for new predictions (1.0 disables smoothing)")
    ap.add_argument("--consecutive", type=int, default=2)
    ap.add_argument("--hold-sec", type=float, default=3.0, help="keep the alert banner on screen")
    ap.add_argument("--high-suspected-thr", type=float, default=0.75)
    ap.add_argument("--high-suspected-hold", type=float, default=10.0)
    ap.add_argument("--no-beep", action="store_true", help="disable audio alarm on FALL DETECTED")
    ap.add_argument("--alert-dir", default=None, help="directory to auto-save JPEG snapshots on FALL DETECTED")
    ap.add_argument("--alert-cooldown", type=float, default=5.0, help="seconds between alarm/snapshot triggers")
    ap.add_argument("--save", help="write the annotated video here")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--quality-config", help="JSON observation quality operating settings")
    ap.add_argument("--diagnostic-dir", help="record raw/annotated video and per-frame pose telemetry")
    args = ap.parse_args()

    run_dirs = list(args.runs) if args.runs else ([args.run] if args.run else [])
    if not run_dirs:
        ap.error("Provide --run or --runs")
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
    loaded = [load_checkpoint(f"{r}/{args.checkpoint}", device) for r in run_dirs]
    models_list = [m for m, _ in loaded]
    meta = loaded[0][1]
    classes, pre = meta["classes"], meta["preprocess"]
    for _, m_meta in loaded[1:]:
        if m_meta["classes"] != classes or m_meta["preprocess"] != pre:
            raise SystemExit("Ensemble checkpoints must share identical classes and preprocess settings")

    if args.fall_thr is None:
        args.fall_thr = meta.get("decision_threshold", 0.5)
    if not 0 <= args.fall_thr <= 1:
        ap.error("fall-thr must be between zero and one")
    args.fall_class = args.fall_class or next((c for c in FALL_CLASSES if c in classes), None)
    if args.fall_class not in classes:
        raise SystemExit(f"--fall-class {args.fall_class!r} not in model classes {classes}")
    fall_idx = classes.index(args.fall_class)
    pose_device = (args.pose_device if args.pose_device is not None
                   else (None if device.type == "cpu" else ("mps" if device.type == "mps" else 0)))
    estimator = YoloPoseEstimator(args.weights, pose_device, imgsz=args.imgsz)

    is_webcam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW) if is_webcam else cv2.VideoCapture(args.source)
    if is_webcam and not cap.isOpened():
        cap = cv2.VideoCapture(int(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {args.source}")
    if is_webcam:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, float(args.target_fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    fps = cap.get(cv2.CAP_PROP_FPS) or float(args.target_fps)
    if not np.isfinite(fps) or fps <= 0:
        fps = float(args.target_fps)
    if is_webcam:
        cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"CAM: {cam_w}x{cam_h} @ {fps:.1f} FPS (requested {args.target_fps} FPS)", flush=True)
    if args.warmup_frames is not None and not 1 <= args.warmup_frames <= pre["seq_len"]:
        cap.release()
        ap.error("warmup-frames must be between one and seq_len")
    window_seconds = args.window_sec or (pre["seq_len"] - 1) / 30.0
    quality_options = {}
    if args.quality_config:
        with open(args.quality_config, encoding="utf-8") as f:
            quality_options = json.load(f)
    guard = ObservationGuard(QualityConfig(window_seconds=window_seconds, confidence=pre["conf_thr"], **quality_options))
    decision = FallDecision(
        threshold=args.fall_thr,
        consecutive=args.consecutive,
        hold_seconds=args.hold_sec,
        ema_alpha=args.ema_alpha,
        reset_threshold=min(args.reset_thr, args.fall_thr),
        high_suspected_threshold=max(args.high_suspected_thr, args.fall_thr),
        high_suspected_hold_seconds=max(args.high_suspected_hold, args.hold_sec),
    )
    model_label = "+".join(m_meta["model_name"] for _, m_meta in loaded)
    recorder = DiagnosticRecorder(args.diagnostic_dir, {
        'runs': run_dirs, 'model_label': model_label, 'source': args.source,
        'threshold': args.fall_thr, 'reset_threshold': decision.reset_threshold,
        'ema_alpha': decision.ema_alpha, 'window_seconds': window_seconds,
        'quality_options': quality_options, 'classes': classes, 'preprocess': pre
    }) if args.diagnostic_dir else None
    writer = None
    timed_window = TimedPoseWindow(window_seconds, pre["seq_len"])
    live_capture = LatestCapture(cap) if is_webcam else None
    if is_webcam:
        print(f"LIVE [{model_label}]: window={timed_window.seconds:.2f}s; predict>={args.predict_sec:.2f}s; "
              f"thr={args.fall_thr:.2f}/reset={decision.reset_threshold:.2f}; ema={decision.ema_alpha:.2f}; "
              f"consecutive={args.consecutive}; brief_loss={guard.config.brief_loss_seconds:.2f}s", flush=True)

    frame_idx = 0
    t_start = time.perf_counter()
    last_prediction = -float("inf")
    last_beep = -float("inf")
    prediction_count = 0
    previous_state = None
    last_quality_log = -float("inf")
    fps_ema = 0.0
    prev_loop_t = t_start
    while True:
        if recorder is not None and recorder.stop_requested:
            print('Diagnostic STOP requested; finalizing videos', flush=True)
            break
        if is_webcam:
            ok, frame, captured_at = live_capture.read()
        else:
            ok, frame = cap.read()
        if not ok:
            break
        raw_frame = frame.copy() if recorder is not None else None
        sample_time = captured_at if is_webcam else frame_idx / fps
        kpts = estimator(frame, timestamp=sample_time)
        display_kpts = to_body15(mask_low_confidence(kpts[None], pre["conf_thr"]))[0]
        visible = int((display_kpts[:, 2] >= pre["conf_thr"]).sum())
        now = time.perf_counter()
        loop_dt = max(now - prev_loop_t, 1e-6)
        fps_ema = (1.0 / loop_dt) if frame_idx == 0 else (0.15 * (1.0 / loop_dt) + 0.85 * fps_ema)
        prev_loop_t = now
        video_t = now - t_start if is_webcam else frame_idx / fps

        observation = guard.observe(display_kpts, sample_time, track_changed=estimator.track_changed)
        decision.observe(observation)
        if observation.reset_window:
            timed_window = TimedPoseWindow(window_seconds, pre["seq_len"])
            last_prediction = -float("inf")
        if observation.reliable:
            timed_window.append(sample_time, kpts)
        eligible = observation.ready and timed_window.ready
        if is_webcam:
            should_predict = eligible and now - last_prediction >= args.predict_sec
        else:
            should_predict = eligible and frame_idx % args.stride == 0
        triggered_alert = False
        if should_predict:
            sequence = timed_window.sequence(max_interp_gap=0.25, conf_thr=pre["conf_thr"])
            x = prepare_sequence(sequence, pre, frame_size=(frame.shape[1], frame.shape[0]))
            inp = torch.from_numpy(x)[None].to(device)
            with torch.no_grad():
                p_list = [float(torch.softmax(m(inp), 1)[0, fall_idx].cpu()) for m in models_list]
            fall_probability = float(np.mean(p_list))
            prediction_count += 1
            last_prediction = now
            if decision.predict(video_t, fall_probability, observation):
                triggered_alert = True
                print(f"[{video_t:8.2f}s] FALL DETECTED (p_raw={fall_probability:.2f}, p_ema={decision.probability:.2f})")
            print(f"t={video_t:.2f}s P(raw)={fall_probability:.4f} P(ema)={decision.probability:.4f} "
                  f"pose={visible}/15 streak={decision.streak} valid={observation.valid_fraction:.3f} "
                  f"fps={fps_ema:.1f} state={decision.state(video_t, observation)}", flush=True)

        state = decision.state(video_t, observation)
        if state != previous_state or (not eligible and video_t - last_quality_log >= 0.5):
            print(f"OBS t={video_t:.2f}s state={state} pose={visible}/15 "
                  f"torso={observation.torso}/4 leg={observation.leg}/4 "
                  f"valid={observation.valid_fraction:.3f} trusted={observation.trusted_seconds:.2f}s "
                  f"reason={observation.reason} reset={observation.reset_window}", flush=True)
            last_quality_log = video_t
        previous_state = state

        draw_pose(frame, display_kpts, pre["conf_thr"])
        if state == 'FALL DETECTED':
            color = (0, 0, 255)
        elif 'CHECK' in state:
            color = (0, 128, 255)
        elif not observation.ready:
            color = (0, 200, 255)
        else:
            color = (255, 255, 255)
        cv2.putText(frame, state, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.putText(frame, f"[{model_label}] BODY15: {visible}/15 | {fps_ema:.1f} FPS",
                    (10, frame.shape[0] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        status = (f"Trusted {min(observation.trusted_seconds, window_seconds):.1f}/{window_seconds:.1f}s"
                  if decision.probability is None
                  else f"P(ema)={decision.probability:.3f} raw={decision.raw_probability:.3f} thr={args.fall_thr:.2f}")
        cv2.putText(frame, status, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        if state == 'FALL DETECTED':
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 8)
            cv2.putText(frame, "FALL DETECTED", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if triggered_alert and video_t - last_beep >= args.alert_cooldown:
            last_beep = video_t
            if not args.no_beep:
                play_alarm_async()
            if args.alert_dir:
                saved_img = save_alert_snapshot(frame, args.alert_dir, decision.probability or 0.0)
                print(f"[{video_t:8.2f}s] Saved alert snapshot: {saved_img}", flush=True)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if recorder is not None:
            cv2.putText(frame, 'REC ' + recorder.current_marker, (10, frame.shape[0] - 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            recorder.write(raw_frame, frame, sample_time, {
                'elapsed_seconds': video_t, 'source_frame_index': frame_idx,
                'observation': asdict(observation), 'state': state,
                'p_fall': decision.probability, 'p_fall_raw': decision.raw_probability,
                'new_prediction': bool(should_predict), 'streak': decision.streak,
                'keypoints_coco17': kpts.tolist(), 'keypoints_body15': display_kpts.tolist(),
            })
        if not args.no_show:
            cv2.imshow("fall detection (improved)", frame)
            key = cv2.waitKey(1) & 0xFF
            if recorder is not None and ord('0') <= key <= ord('6'):
                recorder.marker(chr(key), video_t)
            if key in (27, ord("q")):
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
    if recorder is not None:
        recorder.close(completed=True)
    if not args.no_show:
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t_start
    print(f"{frame_idx} frames in {elapsed:.1f}s ({frame_idx / max(elapsed, 1e-9):.1f} FPS)")
    print(f"{prediction_count} predictions; fall threshold {args.fall_thr:.6f}; pose imgsz {args.imgsz}")


if __name__ == "__main__":
    main()
