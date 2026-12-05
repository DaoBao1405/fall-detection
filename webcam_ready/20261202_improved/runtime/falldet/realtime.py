"""Bound live history by capture time, independently of inference throughput."""
from collections import deque
import threading
import time

import numpy as np


class TimedPoseWindow:
    def __init__(self, seconds, samples):
        if seconds <= 0 or samples < 2:
            raise ValueError('positive duration and at least two samples required')
        self.seconds = float(seconds)
        self.samples = int(samples)
        self.history = deque()
        self.first_time = None

    def append(self, timestamp, pose):
        if self.history and timestamp < self.history[-1][0]:
            raise ValueError('capture timestamps must increase')
        if self.history and timestamp == self.history[-1][0]:
            self.history[-1] = (timestamp, pose.copy())
            return
        if self.first_time is None:
            self.first_time = timestamp
        self.history.append((timestamp, pose.copy()))
        cutoff = timestamp - self.seconds
        while len(self.history) > 2 and self.history[1][0] <= cutoff:
            self.history.popleft()

    @property
    def elapsed(self):
        return 0.0 if self.first_time is None else self.history[-1][0] - self.first_time

    @property
    def ready(self):
        return len(self.history) >= 2 and self.elapsed >= self.seconds

    def sequence(self, max_interp_gap=0.25, conf_thr=0.3):
        """Resample onto a uniform grid with linear interpolation across small gaps.

        Interpolating only when both bracketing frames observe the same joint within
        ``max_interp_gap`` avoids sawtooth velocity spikes at 10-15 FPS on CPU while
        never fabricating absent keypoints.
        """
        if not self.ready:
            raise ValueError('not enough elapsed capture time')
        stamps = np.array([entry[0] for entry in self.history], dtype=np.float64)
        poses = np.stack([entry[1] for entry in self.history]).astype(np.float32)
        grid = np.linspace(stamps[-1] - self.seconds, stamps[-1], self.samples)
        right = np.searchsorted(stamps, grid).clip(0, len(stamps) - 1)
        left = (right - 1).clip(0)
        nearest = np.where(abs(grid - stamps[left]) <= abs(stamps[right] - grid), left, right)
        out = poses[nearest].copy()
        if max_interp_gap <= 0:
            return out
        dt = stamps[right] - stamps[left]
        can_interp = (left != right) & (dt > 1e-6) & (dt <= max_interp_gap)
        if np.any(can_interp):
            idx = np.flatnonzero(can_interp)
            alpha = ((grid[idx] - stamps[left[idx]]) / dt[idx]).astype(np.float32)[:, None, None]
            p_l = poses[left[idx]]
            p_r = poses[right[idx]]
            both_vis = (p_l[..., 2] >= conf_thr) & (p_r[..., 2] >= conf_thr)
            interp = (1.0 - alpha) * p_l + alpha * p_r
            out[idx] = np.where(both_vis[..., None], interp, out[idx])
        return out


class LatestCapture:
    """Drain the camera continuously and retain only its newest frame."""

    def __init__(self, cap):
        self.cap = cap
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.latest = None
        self.serial = 0
        self.consumed = 0
        self.thread = threading.Thread(target=self._capture, daemon=True)
        self.thread.start()

    def _capture(self):
        try:
            while not self.stopped.is_set():
                ok, frame = self.cap.read()
                stamp = time.perf_counter()
                if not ok:
                    break
                with self.condition:
                    self.serial += 1
                    self.latest = (frame, stamp)
                    self.condition.notify_all()
        finally:
            self.stopped.set()
            with self.condition:
                self.condition.notify_all()

    def read(self, timeout=3.0):
        with self.condition:
            self.condition.wait_for(
                lambda: self.serial > self.consumed or self.stopped.is_set(), timeout)
            if self.serial == self.consumed:
                return False, None, None
            self.consumed = self.serial
            return True, *self.latest

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=1.0)
        self.cap.release()
        self.thread.join(timeout=1.0)
