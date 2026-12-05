"""Separate measured-pose quality from fall classification and confirmed alerts.

Improved 2026-12-02 runtime:
- Adds a short grace period (`brief_loss_seconds`) so 1-2 blurry frames during a fast
  fall do not wipe the entire 3.3s pose window.
- Adds EMA smoothing, hysteresis (`reset_threshold`), and extended high-confidence
  suspected-fall persistence (`POSSIBLE FALL / POSE LOST (CHECK)`).
"""
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QualityConfig:
    window_seconds: float = 3.3
    confidence: float = 0.3
    min_visible: int = 8
    min_torso: int = 3
    min_leg: int = 1
    require_mid_hip: bool = True
    abrupt_drop: int = 5
    drop_period: float = 0.4
    max_sample_gap: float = 0.5
    min_valid_fraction: float = 0.9
    brief_loss_seconds: float = 0.25


@dataclass(frozen=True)
class Observation:
    reliable: bool
    ready: bool
    reset_window: bool
    visible: int
    torso: int
    leg: int
    valid_fraction: float
    trusted_seconds: float
    state: str
    reason: str


class ObservationGuard:
    """Check BODY15 and isolate action history across sustained pose discontinuities."""

    def __init__(self, config=None):
        self.config = config or QualityConfig()
        c = self.config
        if (c.window_seconds <= 0 or not 0 < c.confidence <= 1
                or not 1 <= c.min_visible <= 15 or not 1 <= c.min_torso <= 4
                or not 0 <= c.min_leg <= 4 or c.abrupt_drop <= 0
                or min(c.drop_period, c.max_sample_gap) <= 0
                or not 0 < c.min_valid_fraction <= 1
                or c.brief_loss_seconds < 0):
            raise ValueError('Invalid observation quality settings')
        self.history = deque()
        self.recent_counts = deque()
        self.trusted_since = None
        self.loss_since = None
        self.last_timestamp = None
        self.ever_ready = False
        self.had_loss = False

    def observe(self, body15, timestamp, track_changed=False):
        c = self.config
        if not np.isfinite(timestamp) or (self.last_timestamp is not None and timestamp < self.last_timestamp):
            raise ValueError('Capture timestamps must be finite and nondecreasing')
        if np.shape(body15) != (15, 3):
            raise ValueError('ObservationGuard requires measured BODY15 (15, 3)')
        valid = np.isfinite(body15).all(axis=1) & (body15[:, 2] >= c.confidence)
        visible = int(valid.sum())
        torso = int(valid[[2, 5, 9, 12]].sum())
        leg = int(valid[[10, 11, 13, 14]].sum())
        while self.recent_counts and self.recent_counts[0][0] < timestamp - c.drop_period:
            self.recent_counts.popleft()
        reference = max((count for _, count in self.recent_counts), default=visible)
        abrupt = reference - visible >= c.abrupt_drop
        gap = self.last_timestamp is not None and timestamp - self.last_timestamp > c.max_sample_gap
        if gap or track_changed:
            self.recent_counts.clear()
            abrupt = False
        anchor_ok = not c.require_mid_hip or bool(valid[8])
        reliable = visible >= c.min_visible and torso >= c.min_torso and leg >= c.min_leg and anchor_ok and not abrupt
        reason = ('track_changed' if track_changed else 'sampling_gap' if gap else
                  'abrupt_pose_loss' if abrupt else 'missing_torso' if torso < c.min_torso else
                  'missing_mid_hip' if not anchor_ok else
                  'missing_lower_body' if leg < c.min_leg else 'too_few_joints' if visible < c.min_visible else 'ok')

        if reliable and not gap and not track_changed:
            self.loss_since = None
            if self.trusted_since is None:
                self.trusted_since = timestamp
            sustained_loss = False
        else:
            if self.loss_since is None:
                self.loss_since = timestamp
            sustained_loss = (timestamp - self.loss_since) > c.brief_loss_seconds

        reset = gap or track_changed or sustained_loss or (self.trusted_since is None and not reliable)
        if reset:
            self.trusted_since = timestamp if (reliable and not gap and not track_changed) else None
            if gap or track_changed or sustained_loss:
                self.had_loss = True
                if not reliable:
                    self.loss_since = timestamp

        self.recent_counts.append((timestamp, visible))
        self.history.append((timestamp, reliable and not gap and not track_changed))
        cutoff = timestamp - c.window_seconds
        while len(self.history) > 2 and self.history[1][0] <= cutoff:
            self.history.popleft()
        entries = list(self.history)
        duration = good_duration = 0.0
        for (start, good), (end, _) in zip(entries, entries[1:]):
            span = max(0.0, min(end, timestamp) - max(start, cutoff))
            duration += span
            if good:
                good_duration += min(span, c.max_sample_gap)
        fraction = good_duration / duration if duration else float(reliable)
        trusted = max(0.0, timestamp - self.trusted_since) if self.trusted_since is not None else 0.0
        ready = reliable and trusted + 1e-9 >= c.window_seconds and fraction >= c.min_valid_fraction
        if ready:
            self.ever_ready = True
        state = ('READY' if ready else 'POSE LOST / INSUFFICIENT DATA' if not reliable else
                 'RECOVERING POSE' if self.had_loss or self.ever_ready else 'COLLECTING DATA')
        self.last_timestamp = timestamp
        return Observation(reliable, ready, reset, visible, torso, leg, fraction, trusted, state, reason)


class FallDecision:
    """Only trusted sequences confirm new falls; EMA + hysteresis reduce flicker."""

    def __init__(self, threshold=0.5, consecutive=2, hold_seconds=3.0,
                 ema_alpha=0.65, reset_threshold=0.4,
                 high_suspected_threshold=0.75, high_suspected_hold_seconds=10.0):
        if (not 0 <= threshold <= 1 or not 0 <= reset_threshold <= threshold
                or not 0 < ema_alpha <= 1 or consecutive < 1 or hold_seconds <= 0
                or not threshold <= high_suspected_threshold <= 1
                or high_suspected_hold_seconds < hold_seconds):
            raise ValueError('Invalid fall decision settings')
        self.threshold = float(threshold)
        self.reset_threshold = float(reset_threshold)
        self.ema_alpha = float(ema_alpha)
        self.consecutive = int(consecutive)
        self.hold_seconds = float(hold_seconds)
        self.high_suspected_threshold = float(high_suspected_threshold)
        self.high_suspected_hold_seconds = float(high_suspected_hold_seconds)
        self.streak = 0
        self.confirmed_until = -np.inf
        self.suspected_until = -np.inf
        self.high_suspected_until = -np.inf
        self.probability = None
        self.raw_probability = None

    def observe(self, observation):
        # Preserve streak & EMA across brief (<= brief_loss_seconds) dips; clear on real reset.
        if observation.reset_window:
            self.streak = 0
            self.probability = None
            self.raw_probability = None

    def predict(self, timestamp, probability, observation):
        self.observe(observation)
        if not observation.ready:
            return False
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Fall probability must be finite and in [0, 1]')
        raw = float(probability)
        self.raw_probability = raw
        if self.probability is None:
            self.probability = raw
        else:
            self.probability = self.ema_alpha * raw + (1.0 - self.ema_alpha) * self.probability

        if self.probability >= self.threshold:
            self.streak += 1
            self.suspected_until = timestamp + self.hold_seconds
            if max(self.probability, raw) >= self.high_suspected_threshold:
                self.high_suspected_until = timestamp + self.high_suspected_hold_seconds
        elif self.probability < self.reset_threshold:
            self.streak = 0
            self.high_suspected_until = -np.inf

        triggered = self.streak >= self.consecutive and timestamp > self.confirmed_until
        if self.streak >= self.consecutive:
            self.confirmed_until = timestamp + self.hold_seconds
        return triggered

    def state(self, timestamp, observation):
        if timestamp <= self.confirmed_until:
            return 'FALL DETECTED'
        if not observation.ready:
            if timestamp <= self.high_suspected_until:
                return 'POSSIBLE FALL / POSE LOST (CHECK)'
            if timestamp <= self.suspected_until:
                return 'POSSIBLE FALL / POSE LOST'
            return observation.state
        if self.probability is None:
            return 'ANALYZING'
        return 'POSSIBLE FALL' if self.probability >= self.threshold else 'NO FALL'
