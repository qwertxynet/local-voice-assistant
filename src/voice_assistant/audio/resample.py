"""Small stateful resampler to 16 kHz mono float32.

Uses a windowed-sinc low-pass FIR (anti-aliasing) followed by linear
interpolation at the target rate. Keeps filter and phase state across blocks
so a continuous stream has no clicks at block boundaries.
"""
from __future__ import annotations

import numpy as np


def _lowpass(cutoff: float, taps: int) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * cutoff * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


class StreamResampler:
    def __init__(self, src_rate: int, dst_rate: int = 16000, taps: int = 63):
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.passthrough = self.src_rate == self.dst_rate
        self.step = self.src_rate / self.dst_rate
        # cutoff as fraction of src rate; keep 90% of the destination Nyquist
        self._h = _lowpass(0.45 * self.dst_rate / self.src_rate, taps) if self.step > 1 else None
        self._fir_tail = np.zeros(taps - 1, dtype=np.float32)
        self._prev = np.zeros(1, dtype=np.float32)   # last filtered sample of previous block
        self._pos = 0.0                              # next output position, relative to _prev[0]

    def process(self, block: np.ndarray) -> np.ndarray:
        x = np.asarray(block, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if self.passthrough or x.size == 0:
            return x
        if self._h is not None:
            padded = np.concatenate([self._fir_tail, x])
            y = np.convolve(padded, self._h, mode="valid").astype(np.float32)
            self._fir_tail = padded[-(len(self._h) - 1):]
        else:
            y = x
        # Signal positions: index 0 = previous block's last sample, 1.. = y
        sig = np.concatenate([self._prev, y])
        last = sig.size - 1
        positions = np.arange(self._pos, last, self.step)
        out = np.interp(positions, np.arange(sig.size), sig).astype(np.float32)
        self._pos = (positions[-1] + self.step - last) if positions.size else self._pos - last
        self._prev = sig[-1:]
        return out
