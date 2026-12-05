"""Causal short-gap repair and separate observation/alert states.

Thresholds are experimental settings, not calibrated visibility guarantees.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseHealth:
    visible: int
    body_visible: int
    torso_visible: int
    reliable: bool


def assess_pose(pose, conf_thr=0.3):
    finite = np.isfinite(pose).all(axis=1)
    valid = finite & (pose[:, 2] >= conf_thr)
    body = int(valid[[0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]].sum())
    torso = int(valid[[5, 6, 11, 12]].sum())
    return PoseHealth(int(valid.sum()), body, torso, body >= 6 and torso >= 3)


class CausalPoseRepair:
    """Hold only recently observed joints; never extend the hold with held data."""
    def __init__(self, conf_thr=0.3, max_gap=0.2):
        self.conf_thr = conf_thr
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.last_pose = None
        self.last_seen = None
        self.last_time = None

    def update(self, pose, timestamp):
        if self.last_time is not None and timestamp < self.last_time:
            raise ValueError('timestamps must not go backwards')
        self.last_time = timestamp
        pose = np.asarray(pose, dtype=np.float32)
        if self.last_pose is None:
            self.last_pose = np.zeros_like(pose)
            self.last_seen = np.full(len(pose), -np.inf)
        valid = np.isfinite(pose).all(axis=1) & (pose[:, 2] >= self.conf_thr)
        out = np.zeros_like(pose)
        out[valid] = pose[valid]
        self.last_pose[valid] = pose[valid]
        self.last_seen[valid] = timestamp
        held = ~valid & (timestamp - self.last_seen <= self.max_gap + 1e-9)
        out[held] = self.last_pose[held]
        return out, held


class ObservationAlert:
    """Missing pose means unknown; a confirmed alert survives temporary pose loss."""
    def __init__(self, threshold=0.5, consecutive=2, hold_sec=3.0):
        self.threshold = threshold
        self.consecutive = consecutive
        self.hold_sec = hold_sec
        self.streak = 0
        self.alert_until = -np.inf
        self.suspect_until = -np.inf

    def update(self, timestamp, probability, reliable):
        triggered = False
        if reliable:
            high = probability >= self.threshold
            self.streak = self.streak + 1 if high else 0
            if high:
                self.suspect_until = timestamp + self.hold_sec
            if self.streak >= self.consecutive:
                triggered = self.streak == self.consecutive
                self.alert_until = timestamp + self.hold_sec
        else:
            self.streak = 0
        if timestamp <= self.alert_until:
            state = 'FALL DETECTED'
        elif not reliable and timestamp <= self.suspect_until:
            state = 'POSSIBLE FALL / POSE LOST'
        elif not reliable:
            state = 'POSE LOST / INSUFFICIENT DATA'
        elif probability >= self.threshold:
            state = 'POSSIBLE FALL'
        else:
            state = 'NO FALL'
        return state, triggered
