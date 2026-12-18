"""The phone as one more microphone and one more speaker for the voice core.

- ``PhoneSource`` is an ``AudioSource``: 16 kHz PCM16 blocks arriving over the WebSocket.
- ``PhoneSink`` is an ``AudioSink``: the same queue/mixer as the laptop speaker, run on a
  real-time clock, and each mixed block goes to the phone. Segment start/end therefore keep
  meaning "when it was played", so "what you heard" tracking and interrupting still work.
- ``RoutingSink`` sends speech to whichever device you're using: the laptop or the phone.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

import numpy as np

from ..audio.output import _QueueMixer

log = logging.getLogger(__name__)

IN_RATE = 16000
OUT_RATE = 24000


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(a: np.ndarray) -> bytes:
    return (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class PhoneSource:
    """Mic audio from the phone. Blocks arrive already at 16 kHz mono (the page resamples)."""

    def __init__(self, maxsize: int = 400):
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.active = False

    def feed(self, data: bytes) -> None:
        if not self.active or len(data) < 2:
            return
        try:
            self.q.put_nowait(pcm16_to_float(data[: len(data) // 2 * 2]))
        except queue.Full:
            self.dropped += 1

    def start(self) -> None:
        while not self.q.empty():
            self.q.get_nowait()
        self.active = True

    def stop(self) -> None:
        self.active = False

    def read(self, timeout: float = 0.1) -> np.ndarray | None:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


class PhoneSink(_QueueMixer):
    """Plays to the phone. ``send(bytes)`` gets PCM16 24 kHz blocks; ``on_flush()`` is called when
    speech is cut, so the phone drops what it has buffered."""

    def __init__(self, send: Callable[[bytes], None] = lambda b: None,
                 on_flush: Callable[[], None] = lambda: None,
                 sample_rate: int = OUT_RATE, block_ms: int = 40):
        self._init_mixer(sample_rate)
        self.send = send
        self.on_flush = on_flush
        self.block = int(sample_rate * block_ms / 1000)
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self) -> None:
        if self._t is None:
            self._t = threading.Thread(target=self._run, name="phone-sink", daemon=True)
            self._t.start()

    def _run(self) -> None:
        nxt = time.perf_counter()
        while not self._stop.is_set():
            if self.busy:
                out = self._mix(self.block)
                try:
                    self.send(float_to_pcm16(out))
                except Exception:  # noqa: BLE001  (phone gone: the hub drops it)
                    log.debug("phone send failed", exc_info=True)
                nxt += self.block / self.sample_rate
                time.sleep(max(0.0, nxt - time.perf_counter()))
            else:
                time.sleep(0.01)
                nxt = time.perf_counter()

    def flush(self):
        res = super().flush()
        with self._lock:
            self._items.clear()        # no fade tail: the phone fades its own buffer out
        try:
            self.on_flush()
        except Exception:  # noqa: BLE001
            pass
        return res

    def close(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(2)
        self._notifier.close()


class RoutingSink:
    """One sink for the speaker, two outputs. All of the speaker's segment events come from the
    output that's in use, because both share one ``events`` object."""

    def __init__(self, local, phone: PhoneSink):
        self.local, self.phone = local, phone
        self.sample_rate = local.sample_rate
        self.events = local.events
        phone.events = self.events
        self.route = "laptop"

    @property
    def current(self):
        return self.phone if self.route == "phone" else self.local

    def set_route(self, route: str) -> None:
        route = "phone" if route == "phone" else "laptop"
        if route != self.route:
            old = self.current
            self.route = route
            if old.busy:
                old.flush()

    def start(self) -> None:
        self.local.start()
        self.phone.start()

    def close(self) -> None:
        self.local.close()
        self.phone.close()

    def enqueue(self, seg_id, audio) -> None:
        self.current.enqueue(seg_id, audio)

    def flush(self):
        other = self.local if self.current is self.phone else self.phone
        res = self.current.flush()
        if other.busy:
            other.flush()
        return res

    def set_gain(self, gain: float) -> None:
        self.local.set_gain(gain)
        self.phone.set_gain(gain)

    @property
    def busy(self) -> bool:
        return self.local.busy or self.phone.busy
