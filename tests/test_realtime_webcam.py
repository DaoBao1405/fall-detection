"""Check time alignment when inference is slower than the training frame rate."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


source = Path(__file__).resolve().parents[1] / 'webcam_ready/20261120/runtime/falldet/realtime.py'
spec = importlib.util.spec_from_file_location('webcam_realtime_under_test', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
TimedPoseWindow = module.TimedPoseWindow


@pytest.mark.parametrize('fps', [6, 11, 30])
def test_live_window_is_seconds_not_processed_frame_count(fps):
    window = TimedPoseWindow(3.3, 100)
    for stamp in np.arange(0, 10 + 0.5 / fps, 1 / fps):
        window.append(float(stamp), np.full((17, 3), stamp))
    sequence = window.sequence()
    assert sequence.shape == (100, 17, 3)
    expected = np.linspace(window.history[-1][0] - 3.3, window.history[-1][0], 100)
    np.testing.assert_allclose(sequence[:, 0, 0], expected, atol=1 / fps)
    assert len(window.history) <= int(3.3 * fps) + 3


def test_warmup_requires_actual_elapsed_time():
    window = TimedPoseWindow(3.3, 100)
    pose = np.ones((17, 3))
    for stamp in np.linspace(0, 3.2, 101):
        window.append(float(stamp), pose)
    assert not window.ready
    with pytest.raises(ValueError):
        window.sequence()
    window.append(3.31, pose)
    assert window.ready


def test_missing_pose_is_not_interpolated_into_visible_joints():
    window = TimedPoseWindow(3.3, 100)
    window.append(0, np.ones((17, 3)))
    window.append(1, np.zeros((17, 3)))
    window.append(3.3, np.ones((17, 3)))
    values = window.sequence()
    assert (values.sum(axis=(1, 2)) == 0).any()
    assert set(np.unique(values)) == {0, 1}


def test_equal_clock_ticks_replace_pose_without_crashing_or_inventing_elapsed_time():
    window = TimedPoseWindow(3.3, 100)
    window.append(1.0, np.ones((17, 3)))
    window.append(1.0, np.zeros((17, 3)))
    assert len(window.history) == 1 and window.elapsed == 0
    assert not window.ready and not window.history[-1][1].any()


def test_capture_discards_frames_accumulated_during_inference():
    import queue

    class Camera:
        released = False

        def __init__(self):
            self.frames = queue.Queue()

        def read(self):
            frame = self.frames.get(timeout=2)
            return frame is not None, frame

        def release(self):
            self.released = True
            self.frames.put(None)

    camera = Camera()
    capture = module.LatestCapture(camera)
    try:
        camera.frames.put(np.full((2, 2, 3), 1))
        assert capture.read()[1][0, 0, 0] == 1
        camera.frames.put(np.full((2, 2, 3), 2))
        camera.frames.put(np.full((2, 2, 3), 3))
        with capture.condition:
            assert capture.condition.wait_for(lambda: capture.serial >= 3, timeout=2)
        ok, frame, stamp = capture.read()
        assert ok and frame[0, 0, 0] == 3
    finally:
        camera.frames.put(None)
        capture.close()
    assert camera.released and not capture.thread.is_alive()
