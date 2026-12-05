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

    def sequence(self):
        if not self.ready:
            raise ValueError('not enough elapsed capture time')
        stamps = np.array([entry[0] for entry in self.history])
        grid = np.linspace(stamps[-1] - self.seconds, stamps[-1], self.samples)
        right = np.searchsorted(stamps, grid).clip(0, len(stamps) - 1)
        left = (right - 1).clip(0)
        indices = np.where(abs(grid - stamps[left]) <= abs(stamps[right] - grid), left, right)
        # Repeat the closest measured pose; preserve absent keypoints as zeros.
        return np.stack([self.history[int(i)][1] for i in indices])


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
