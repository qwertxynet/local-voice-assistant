"""Microphone capture via PortAudio (sounddevice).

The PortAudio callback does as little as possible: it copies the block into a
thread-safe queue. Resampling to 16 kHz mono happens on the consumer side.
"""
from __future__ import annotations

import logging
import queue
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from .resample import StreamResampler

log = logging.getLogger(__name__)
TARGET_RATE = 16000


@dataclass
class InputDevice:
    index: int
    name: str
    hostapi: str
    default_rate: int

    @property
    def label(self) -> str:
        return f"{self.name} ({self.hostapi})"


def list_input_devices() -> list[InputDevice]:
    hostapis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] < 1:
            continue
        api = hostapis[d["hostapi"]]["name"]
        # WDM-KS endpoints are flaky with shared access; hide them
        if "WDM-KS" in api:
            continue
        out.append(InputDevice(i, d["name"], api, int(d["default_samplerate"])))
    return out


def resolve_device(label: str | None) -> InputDevice | None:
    """Map a saved device label to a current device; None = system default."""
    if not label:
        return None
    for dev in list_input_devices():
        if dev.label == label:
            return dev
    log.warning("Saved input device %r not found; using system default", label)
    return None


# Some mics (measured: the 3591's ALC3204 internal mic on Linux) emit a loud
# burst for the first ~0.5 s after opening, which the VAD took for speech
# ("Huh? Hey."). Blank that stretch instead of dropping it, so timing is kept.
SETTLE_S = 0.6


class MicCapture:
    def __init__(self, device: InputDevice | None = None, block_ms: int = 32):
        self.device = device
        self.block_ms = block_ms
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=500)
        self.overflows = 0
        self.dropped = 0
        self._stream: sd.InputStream | None = None
        self._resampler: StreamResampler | None = None
        self._settle_left = 0  # output samples still to blank after opening

    def _callback(self, indata, frames, time_info, status):  # PortAudio thread
        if status.input_overflow:
            self.overflows += 1
        try:
            self.q.put_nowait(indata.copy())
        except queue.Full:
            self.dropped += 1

    def start(self) -> None:
        idx = self.device.index if self.device else None
        # Prefer asking PortAudio for 16 kHz (MME/DirectSound resample natively);
        # fall back to the device's native rate and resample ourselves.
        last_err = None
        info = sd.query_devices(idx, "input")
        for rate in (TARGET_RATE, int(info["default_samplerate"])):
            try:
                blocksize = int(rate * self.block_ms / 1000)
                stream = sd.InputStream(
                    device=idx, channels=1, samplerate=rate, dtype="float32",
                    blocksize=blocksize, callback=self._callback, latency="low",
                )
                stream.start()
                self._stream = stream
                self._resampler = StreamResampler(rate, TARGET_RATE)
                self._settle_left = int(SETTLE_S * TARGET_RATE)
                log.info("Mic open: %s @ %d Hz", info["name"], rate)
                return
            except Exception as e:  # PortAudioError, ValueError
                last_err = e
        raise RuntimeError(f"Could not open microphone {info['name']!r}: {last_err}")

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    @property
    def running(self) -> bool:
        return self._stream is not None and self._stream.active

    def read(self, timeout: float = 0.1) -> np.ndarray | None:
        """Next block as 16 kHz mono float32, or None on timeout."""
        try:
            block = self.q.get(timeout=timeout)
        except queue.Empty:
            return None
        assert self._resampler is not None
        out = self._resampler.process(block)
        if self._settle_left > 0:
            n = min(self._settle_left, len(out))
            out[:n] = 0.0
            self._settle_left -= n
        return out
