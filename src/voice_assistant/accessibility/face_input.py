"""Camera-independent gaze calibration, dwell, and facial gesture logic.

Coordinates are normalized within a preview grid. These signals are not a
medical device, and must not be used to actuate desktop controls without an
explicitly armed consumer.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class FaceSignals:
    """Iris ratios, a face position, and MediaPipe blendshape scores."""
    gaze_x: float
    gaze_y: float
    head_x: float
    head_y: float
    shapes: Mapping[str, float]


def iris_ratios(landmarks) -> tuple[float, float, float, float]:
    """Extract mirrored-camera iris ratios and nose position from 478 landmarks."""
    if len(landmarks) < 478:
        raise ValueError('Face landmarks do not include iris points')
    def point(index):
        p = landmarks[index]
        return float(p.x), float(p.y)
    def eye(iris, a, b, top, bottom):
        ix, iy = point(iris)
        ax, _ = point(a); bx, _ = point(b)
        _, ty = point(top); _, by = point(bottom)
        width = abs(bx - ax); height = abs(by - ty)
        if width < .005 or height < .002:
            raise ValueError('Eye landmarks are not usable')
        return ((ix - min(ax, bx)) / width, (iy - min(ty, by)) / height)
    a = eye(468, 33, 133, 159, 145)
    b = eye(473, 362, 263, 386, 374)
    nose = point(1)
    values = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, nose[0], nose[1])
    if not all(math.isfinite(x) for x in values):
        raise ValueError('Invalid landmarks')
    return values


class GazeCalibration:
    """Fit an affine map from 2-D iris ratios to positions in a single grid."""
    def __init__(self):
        self.samples: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self._matrix: np.ndarray | None = None

    def add(self, observed: tuple[float, float], target: tuple[float, float]):
        if not all(math.isfinite(v) for v in (*observed, *target)):
            raise ValueError('Calibration points must be finite')
        self.samples.append((observed, target))
        self._matrix = None

    def fit(self):
        if len(self.samples) < 5:
            raise ValueError('Capture all five calibration points')
        x = np.array([[*src, 1.] for src, _ in self.samples], dtype=np.float64)
        y = np.array([dst for _, dst in self.samples], dtype=np.float64)
        if np.linalg.matrix_rank(x) < 3 or np.ptp(x[:, 0]) < .015 or np.ptp(x[:, 1]) < .015:
            raise ValueError('Eye movement was too small; look directly at each target and retry')
        self._matrix = np.linalg.lstsq(x, y, rcond=None)[0]
        err = np.linalg.norm(x @ self._matrix - y, axis=1)
        if float(np.max(err)) > .55:
            self._matrix = None
            raise ValueError('Calibration was inconsistent; retry and keep your head still')

    def map(self, point: tuple[float, float]) -> tuple[float, float] | None:
        if self._matrix is None:
            return None
        result = np.array([*point, 1.]) @ self._matrix
        if not np.isfinite(result).all() or np.any(result < -.15) or np.any(result > 1.15):
            return None  # do not select an edge when gaze is far outside calibration
        return tuple(float(v) for v in np.clip(result, 0., .999999))


class DwellSelector:
    def __init__(self, dwell_s: float = 1., max_gap_s: float = .4):
        if not .5 <= dwell_s <= 1.5:
            raise ValueError('Dwell must be between 0.5 and 1.5 seconds')
        self.dwell_s = dwell_s
        self.max_gap_s = max_gap_s
        self.reset()

    def reset(self):
        self.target = None
        self.started = None
        self.last = None
        self.fired = False

    def update(self, target: int | None, now: float) -> tuple[float, bool]:
        if not math.isfinite(now):
            self.reset()
            return 0., False
        if target is None or (self.last is not None and (now < self.last or now - self.last > self.max_gap_s)):
            self.reset()
        if target is None:
            return 0., False
        if target != self.target:
            self.target, self.started, self.fired = target, now, False
        self.last = now
        progress = min(1., max(0., (now - self.started) / self.dwell_s))
        fire = progress >= 1. and not self.fired
        if fire:
            self.fired = True
        return progress, fire


class FacialGestures:
    """Debounced double-blink, brow raise and mouth opening events."""
    def __init__(self, threshold: float = .65, hold_s: float = .6, double_s: float = 1.2):
        self.threshold, self.hold_s, self.double_s = threshold, hold_s, double_s
        self.reset()

    def reset(self):
        self.closed_at = None
        self.last_blink = None
        self.holds = {'brow': None, 'mouth': None}
        self.latched = {'brow': False, 'mouth': False}
        self.last = None

    def update(self, shapes: Mapping[str, float] | None, now: float) -> list[str]:
        if shapes is not None and any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in shapes.values()):
            shapes = None
        if not math.isfinite(now):
            shapes = None
        if shapes is None or (self.last is not None and (now < self.last or now - self.last > .5)):
            self.reset()
        if shapes is None:
            return []
        self.last = now
        events = []
        blink = min(shapes.get('eyeBlinkLeft', 0.), shapes.get('eyeBlinkRight', 0.))
        if blink >= self.threshold and self.closed_at is None:
            self.closed_at = now
        elif blink < self.threshold * .6 and self.closed_at is not None:
            duration = now - self.closed_at
            self.closed_at = None
            if .06 <= duration <= .65:
                if self.last_blink is not None and now - self.last_blink <= self.double_s:
                    events.append('select'); self.last_blink = None
                else:
                    self.last_blink = now
        if self.last_blink is not None and now - self.last_blink > self.double_s:
            self.last_blink = None
        for key, score, event in (('brow', shapes.get('browInnerUp', 0.), 'wake'),
                                  ('mouth', shapes.get('jawOpen', 0.), 'stop')):
            if score >= self.threshold:
                if self.holds[key] is None:
                    self.holds[key] = now
                if not self.latched[key] and now - self.holds[key] >= self.hold_s:
                    events.append(event); self.latched[key] = True
            elif score < self.threshold * .6:
                self.holds[key] = None; self.latched[key] = False
        return events
