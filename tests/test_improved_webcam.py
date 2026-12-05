"""Tests for the improved 2026-12-02 webcam runtime."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np

RUNTIME = Path(__file__).resolve().parents[1] / "webcam_ready" / "20261202_improved" / "runtime" / "falldet"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"improved_{name}", RUNTIME / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _good_body15() -> np.ndarray:
    pts = np.zeros((15, 3), np.float32)
    pts[:, 0] = 320.0
    pts[:, 1] = np.linspace(100.0, 400.0, 15)
    pts[:, 2] = 0.9
    return pts


def test_brief_loss_grace_period_preserves_window():
    obs_mod = _load("observation")
    guard = obs_mod.ObservationGuard(obs_mod.QualityConfig(
        window_seconds=3.3, brief_loss_seconds=0.25, abrupt_drop=5,
    ))
    good = _good_body15()
    lost = np.zeros((15, 3), np.float32)

    # Collect 3.4s of good pose
    for i in range(103):
        o = guard.observe(good, i / 30.0)
    assert o.ready is True

    # Brief 0.15s dip (4 frames) must NOT reset window
    for i in range(103, 107):
        o = guard.observe(lost, i / 30.0)
        assert o.reliable is False
        assert o.reset_window is False

    # Recovering within 0.25s immediately returns to READY without 3.3s wait
    o = guard.observe(good, 107 / 30.0)
    assert o.reliable is True
    assert o.reset_window is False
    assert o.ready is True

    # Sustained loss > 0.25s MUST reset window
    reset_seen = False
    for i in range(108, 125):
        o = guard.observe(lost, i / 30.0)
        if o.reset_window:
            reset_seen = True
    assert reset_seen is True
    o_rec = guard.observe(good, 125 / 30.0)
    assert o_rec.ready is False
    assert o_rec.state == "RECOVERING POSE"


def test_timed_pose_window_smooth_linear_interpolation():
    rt_mod = _load("realtime")
    win = rt_mod.TimedPoseWindow(seconds=1.0, samples=11)
    # 5 samples at 0.25s intervals moving linearly from y=100 to y=200
    for k in range(5):
        t = k * 0.25
        pose = np.zeros((17, 3), np.float32)
        pose[:, 0] = 300.0
        pose[:, 1] = 100.0 + 100.0 * t
        pose[:, 2] = 0.9
        # Keep joint 0 missing on odd frames so it must NOT be fabricated
        if k % 2 == 1:
            pose[0] = 0.0
        win.append(t, pose)
    seq = win.sequence(max_interp_gap=0.25, conf_thr=0.3)
    assert seq.shape == (11, 17, 3)
    # Visible joint 5 should follow smooth linear trajectory (100, 110, ..., 200)
    expected_y = np.linspace(100.0, 200.0, 11)
    assert np.allclose(seq[:, 5, 1], expected_y, atol=1e-4)
    # Missing joint 0 must stay 0 when bracketing frame is missing
    assert (seq[:, 0, 2] == 0.0).any()


def test_fall_decision_ema_hysteresis_and_high_suspected_check():
    obs_mod = _load("observation")
    dec = obs_mod.FallDecision(
        threshold=0.5, reset_threshold=0.4, ema_alpha=0.65,
        consecutive=2, hold_seconds=3.0,
        high_suspected_threshold=0.75, high_suspected_hold_seconds=10.0,
    )
    ready_obs = obs_mod.Observation(True, True, False, 15, 4, 4, 1.0, 3.5, "READY", "ok")
    brief_obs = obs_mod.Observation(False, False, False, 0, 0, 0, 0.95, 3.5, "POSE LOST / INSUFFICIENT DATA", "missing_torso")
    reset_obs = obs_mod.Observation(False, False, True, 0, 0, 0, 0.8, 0.0, "POSE LOST / INSUFFICIENT DATA", "missing_torso")

    # Initial low prob -> NO FALL
    assert dec.predict(3.3, 0.05, ready_obs) is False
    assert dec.state(3.3, ready_obs) == "NO FALL"

    # Single spike 0.65 -> EMA = 0.65*0.65 + 0.35*0.05 = 0.44 < 0.5 -> suppressed!
    assert dec.predict(3.5, 0.65, ready_obs) is False
    assert dec.streak == 0
    assert dec.state(3.5, ready_obs) == "NO FALL"

    # High real fall probability 0.95 -> EMA = 0.65*0.95 + 0.35*0.44 = 0.7715 >= 0.75
    assert dec.predict(3.7, 0.95, ready_obs) is False
    assert dec.streak == 1
    assert dec.state(3.7, ready_obs) == "POSSIBLE FALL"

    # Brief dip (reset_window=False) preserves streak!
    dec.observe(brief_obs)
    assert dec.streak == 1

    # Sustained pose loss right after high-confidence suspected fall -> extended CHECK state
    dec.observe(reset_obs)
    assert dec.state(7.0, reset_obs) == "POSSIBLE FALL / POSE LOST (CHECK)"
    assert dec.state(14.0, reset_obs) == "POSE LOST / INSUFFICIENT DATA"


def test_save_alert_snapshot(tmp_path):
    import sys
    sys.path.insert(0, str(RUNTIME.parent))
    from falldet.demo import save_alert_snapshot
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    saved = save_alert_snapshot(frame, tmp_path / "alerts", 0.91)
    assert saved.is_file()
    assert saved.name.startswith("fall_") and saved.name.endswith("_p91.jpg")
    assert saved.stat().st_size > 500

