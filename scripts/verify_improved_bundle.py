"""Run 10 end-to-end test cases against the improved 30 FPS room-invariant webcam bundle."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "webcam_ready/20261202_improved"
sys.path.insert(0, str(BUNDLE / "runtime"))

from falldet.models import load_checkpoint
from falldet.observation import FallDecision, ObservationGuard, QualityConfig
from falldet.pose import YoloPoseEstimator
from falldet.preprocess import mask_low_confidence, prepare_sequence, to_body15
from falldet.realtime import TimedPoseWindow


def main() -> None:
    settings = json.loads((BUNDLE / "settings.json").read_text(encoding="utf-8"))
    qopts = json.loads((BUNDLE / "quality.json").read_text(encoding="utf-8"))
    choice = settings["default_model"]
    members = settings["ensemble_members"] if choice == "ensemble" else [choice]
    loaded = [load_checkpoint(BUNDLE / settings["models"][n]["run"] / "best.pt", "cpu") for n in members]
    ms = [m for m, _ in loaded]
    meta = loaded[0][1]
    pre = meta["preprocess"]
    fall_idx = meta["classes"].index("fall")
    print(f"Loaded bundle: model={choice} ({members}), in_dim={meta['in_dim']}, norm_mode={pre['norm_mode']}, use_conf={pre['use_conf']}, extra={pre['extra']}", flush=True)

    est = YoloPoseEstimator(str(BUNDLE / settings["pose_weights"]), settings["pose_device"], imgsz=settings["pose_imgsz"])

    def load_vid(p, min_f=130):
        cap = cv2.VideoCapture(str(ROOT / p))
        fs = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fs.append(f)
        cap.release()
        return (fs + [fs[-1]] * max(0, min_f - len(fs)))[:150]

    f_fall = load_vid("data/urfd/videos/fall-11-cam0.mp4", 130)
    f_adl = load_vid("data/urfd/videos/adl-02-cam0.mp4", 150)
    for f in f_adl[:5]:
        _ = est(f, 0.0)

    est.reset()
    t0 = time.perf_counter()
    k_fall = [est(f, i / 30.0) for i, f in enumerate(f_fall)]
    fps_fall = len(f_fall) / (time.perf_counter() - t0)

    est.reset()
    t0 = time.perf_counter()
    k_adl = [est(f, i / 30.0) for i, f in enumerate(f_adl)]
    fps_adl = len(f_adl) / (time.perf_counter() - t0)

    sz = (f_adl[0].shape[1], f_adl[0].shape[0])
    clean = k_adl[int(np.argmax([(to_body15(mask_low_confidence(k[None], 0.3))[0, :, 2] >= 0.3).sum() for k in k_adl]))].copy()

    def pick_of(cls):
        best = None
        for p in sorted((ROOT / "data/poses/omnifall/staged_3ds/test" / cls).glob("*.npz")):
            with np.load(p) as z:
                k, s = z["keypoints"].astype(np.float32), tuple(int(v) for v in z["size"])
            b15 = to_body15(mask_low_confidence(k, 0.3))
            vis = int((b15[..., 2] >= 0.3).sum(axis=1).min())
            if len(k) >= 90 and (best is None or vis > best[0]):
                best = (vis, p.name, k, s)
        return best

    _, of_fall_name, of_fall_k, of_fall_sz = pick_of("fall")
    _, of_adl_name, of_adl_k, of_adl_sz = pick_of("no_fall")

    def ext(k, n=130):
        return k[:n] if len(k) >= n else np.concatenate([k, np.repeat(k[-1:], n - len(k), axis=0)], axis=0)

    def new_room(k):
        out = k.copy()
        vis = out[..., 2] > 0
        out[..., 0] = np.where(vis, out[..., 0] * 0.65 + 260.0, 0.0)
        out[..., 1] = np.where(vis, out[..., 1] * 0.65 + 140.0, 0.0)
        return out

    def run_stream(stream):
        guard = ObservationGuard(QualityConfig(window_seconds=settings["window_sec"], confidence=pre["conf_thr"], **qopts))
        dec = FallDecision(
            threshold=0.5, reset_threshold=settings["reset_thr"], ema_alpha=settings["ema_alpha"],
            consecutive=settings["consecutive"], hold_seconds=settings["hold_sec"],
            high_suspected_threshold=settings["high_suspected_thr"],
            high_suspected_hold_seconds=settings["high_suspected_hold"],
        )
        win = TimedPoseWindow(settings["window_sec"], pre["seq_len"])
        last_p, states, alerts, p_vals = -1e9, [], [], []
        for t, kpts, size, tc, ov_p in stream:
            b15 = to_body15(mask_low_confidence(kpts[None], pre["conf_thr"]))[0]
            obs = guard.observe(b15, t, track_changed=tc)
            dec.observe(obs)
            if obs.reset_window:
                win = TimedPoseWindow(settings["window_sec"], pre["seq_len"])
                last_p = -1e9
            if obs.reliable:
                win.append(t, kpts)
            if obs.ready and win.ready and t - last_p >= settings["predict_sec"]:
                if ov_p is not None:
                    p_raw = ov_p
                else:
                    seq = win.sequence(max_interp_gap=0.25, conf_thr=pre["conf_thr"])
                    x = prepare_sequence(seq, pre, frame_size=size)
                    inp = torch.from_numpy(x)[None]
                    with torch.no_grad():
                        p_raw = float(np.mean([float(torch.softmax(m(inp), 1)[0, fall_idx]) for m in ms]))
                last_p = t
                if dec.predict(t, p_raw, obs):
                    alerts.append(round(t, 2))
                p_vals.append(round(dec.probability, 4))
            st = dec.state(t, obs)
            if not states or states[-1][1] != st:
                states.append((round(t, 2), st))
        return states, alerts, p_vals

    results = []
    st, al, pv = run_stream([(i / 30.0, k_adl[i], sz, False, None) for i in range(len(k_adl))])
    results.append(("TC-01 URFD ADL video (OpenVINO FP16 480)", len(al) == 0 and st[-1][1] == "NO FALL",
                    f"{fps_adl:.1f} FPS, P(ema)={pv[:3]}, end={st[-1][1]}"))

    st, al, pv = run_stream([(i / 30.0, k_fall[i], sz, False, None) for i in range(len(k_fall))])
    results.append(("TC-02 URFD Fall video (OpenVINO FP16 480)", len(al) >= 1,
                    f"{fps_fall:.1f} FPS, P(ema)={pv[:3]}, alert={al}"))

    of_f = ext(of_fall_k, 130)
    st, al, pv = run_stream([(i / 30.0, of_f[i], of_fall_sz, False, None) for i in range(len(of_f))])
    results.append((f"TC-03 OmniFall Fall ({of_fall_name[:22]})", len(al) >= 1,
                    f"P(ema)={pv[:3]}, alert={al}"))

    of_f_nr = new_room(of_f)
    st, al, pv = run_stream([(i / 30.0, of_f_nr[i], (1280, 720), False, None) for i in range(len(of_f_nr))])
    results.append(("TC-04 OmniFall Fall NEW ROOM (16:9, 0.65x, +140y)", len(al) >= 1,
                    f"P(ema)={pv[:3]}, alert={al}"))

    of_a_nr = new_room(ext(of_adl_k, 130))
    st, al, pv = run_stream([(i / 30.0, of_a_nr[i], (1280, 720), False, None) for i in range(len(of_a_nr))])
    results.append(("TC-05 OmniFall ADL NEW ROOM (16:9, 0.65x, +140y)", len(al) == 0 and st[-1][1] == "NO FALL",
                    f"P(ema)={pv[:3]}, end={st[-1][1]}"))

    k_blur = [np.zeros_like(k) if 95 <= i < 99 else k for i, k in enumerate(k_fall)]
    st, al, _ = run_stream([(i / 30.0, k_blur[i], sz, False, None) for i in range(len(k_blur))])
    results.append(("TC-06 Fast Fall + 0.13s blur at impact", len(al) >= 1, f"alert={al}"))

    s7 = [(i / 30.0, (np.where(np.isin(np.arange(17), [7, 8, 9, 10])[:, None], 0.0, clean)
                      if 105 <= i < 115 else clean.copy()), sz, False, 0.02) for i in range(130)]
    st, al, _ = run_stream(s7)
    results.append(("TC-07 Brief 4-arm-joint drop (no false reset)",
                    len(al) == 0 and [s[1] for s in st] == ["COLLECTING DATA", "NO FALL"],
                    f"states={[s[1] for s in st]}"))

    s8 = [(i / 30.0, (np.where(np.isin(np.arange(17), [13, 14, 15, 16])[:, None], 0.0, clean)
                      if 105 <= i < 125 else clean.copy()), sz, False, 0.02) for i in range(150)]
    st, al, _ = run_stream(s8)
    results.append(("TC-08 Missing lower body (>0.25s)",
                    len(al) == 0 and "POSE LOST / INSUFFICIENT DATA" in [s[1] for s in st],
                    f"states={[s[1] for s in st]}"))

    t, s9 = 0.0, []
    for i in range(130):
        if i == 105:
            t += 0.7
        s9.append((t, clean.copy(), sz, False, 0.02))
        t += 1 / 30.0
    st, al, _ = run_stream(s9)
    results.append(("TC-09 Sampling gap (0.7s lag)",
                    len(al) == 0 and "RECOVERING POSE" in [s[1] for s in st],
                    f"states={[s[1] for s in st]}"))

    s10 = [(i / 30.0, (np.zeros_like(clean) if 106 <= i < 440 else clean.copy()),
            sz, False, (0.85 if 100 <= i < 106 else 0.05)) for i in range(450)]
    st, al, _ = run_stream(s10)
    results.append(("TC-10 Suspected fall (P=0.85) + pose lost -> CHECK 10s",
                    len(al) == 0 and "POSSIBLE FALL / POSE LOST (CHECK)" in [s[1] for s in st],
                    f"states={st}"))

    # TC-11 & TC-12: Real CLI end-to-end via launch_improved_webcam.py (--no-show --no-beep --alert-dir)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # Write 130-frame extended fall video and 150-frame adl video so full 3.3s window triggers
        fall_mp4, adl_mp4 = tmp / "fall_test.mp4", tmp / "adl_test.mp4"
        for out_p, frs in [(fall_mp4, f_fall), (adl_mp4, f_adl)]:
            h, w = frs[0].shape[:2]
            wr = cv2.VideoWriter(str(out_p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
            for fr in frs:
                wr.write(fr)
            wr.release()

        alert_fall_dir = tmp / "alerts_fall"
        p1 = subprocess.run([
            sys.executable, "-u", str(ROOT / "scripts/launch_improved_webcam.py"),
            "--source", str(fall_mp4), "--no-show", "--no-beep", "--alert-dir", str(alert_fall_dir),
        ], capture_output=True, text=True)
        snaps_fall = sorted(alert_fall_dir.glob("fall_*.jpg")) if alert_fall_dir.exists() else []
        ok11 = p1.returncode == 0 and "FALL DETECTED" in p1.stdout and len(snaps_fall) >= 1 and snaps_fall[0].stat().st_size > 1000
        results.append(("TC-11 Real CLI Fall -> FALL DETECTED + alert snapshot saved",
                        ok11, f"rc={p1.returncode}, snapshots={len(snaps_fall)}"))

        alert_adl_dir = tmp / "alerts_adl"
        p2 = subprocess.run([
            sys.executable, "-u", str(ROOT / "scripts/launch_improved_webcam.py"),
            "--source", str(adl_mp4), "--no-show", "--no-beep", "--alert-dir", str(alert_adl_dir),
        ], capture_output=True, text=True)
        snaps_adl = sorted(alert_adl_dir.glob("fall_*.jpg")) if alert_adl_dir.exists() else []
        ok12 = p2.returncode == 0 and "FALL DETECTED" not in p2.stdout and len(snaps_adl) == 0
        results.append(("TC-12 Real CLI ADL -> NO FALL + 0 false alert snapshots",
                        ok12, f"rc={p2.returncode}, snapshots={len(snaps_adl)}"))

    print("\n=== 12-CASE ROOM-INVARIANT 30 FPS + ALERT TEST REPORT ===")
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, info in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} | {info}")
    print(f"\nTOTAL: {passed}/{len(results)} PASSED")


if __name__ == "__main__":
    main()
