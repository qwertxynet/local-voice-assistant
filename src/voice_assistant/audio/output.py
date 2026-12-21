"""Audio output sinks.

``AudioSink`` is what the speaker plays through. ``SpeakerSink`` is the local
sound card; a phone client (Phase 6) will be another sink that streams the same
segments over a WebSocket. ``VirtualSink`` "plays" on a clock, for tests and
headless runs.

A sink plays *segments* (one per synthesized phrase) in order and reports when
each starts and ends, so the speaker knows exactly how much of a reply was heard.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class SinkEvents:
    on_start: Callable[[object, float], None] = lambda seg_id, t: None   # t = perf_counter
    on_end: Callable[[object, float], None] = lambda seg_id, t: None


class AudioSink(Protocol):
    sample_rate: int
    events: SinkEvents

    def start(self) -> None: ...
    def close(self) -> None: ...
    def enqueue(self, seg_id: object, audio: np.ndarray) -> None: ...
    def flush(self) -> tuple[object | None, float]:
        """Silence now and drop everything queued. Returns (segment playing, seconds of it played)."""
    def set_gain(self, gain: float) -> None: ...
    @property
    def busy(self) -> bool: ...


class _Item:
    __slots__ = ("seg_id", "audio", "pos", "started")

    def __init__(self, seg_id, audio):
        self.seg_id, self.audio, self.pos, self.started = seg_id, audio, 0, False


class _Notifier:
    """Delivers start/end events off the audio thread."""

    def __init__(self, sink):
        self.sink = sink
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.t = threading.Thread(target=self._run, name="sink-events", daemon=True)
        self.t.start()

    def post(self, kind, seg_id, t):
        self.q.put((kind, seg_id, t))

    def close(self):
        self.q.put(None)

    def _run(self):
        while (ev := self.q.get()) is not None:
            kind, seg_id, t = ev
            try:
                (self.sink.events.on_start if kind == "start" else self.sink.events.on_end)(seg_id, t)
            except Exception:  # noqa: BLE001
                log.exception("sink event handler failed")


FADE_S = 0.012  # fade on flush so a cut doesn't click


class _QueueMixer:
    """Shared queue/gain logic: pull `frames` samples of mixed output."""

    def _init_mixer(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.events = SinkEvents()
        self._items: deque[_Item] = deque()
        self._lock = threading.Lock()
        self._gain = 1.0
        self._target_gain = 1.0
        self._notifier = _Notifier(self)

    def enqueue(self, seg_id, audio):
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        with self._lock:
            self._items.append(_Item(seg_id, a))

    def set_gain(self, gain: float) -> None:
        self._target_gain = float(max(0.0, min(1.0, gain)))

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._items)

    def flush(self):
        with self._lock:
            playing, played = None, 0.0
            if self._items and self._items[0].started:
                cur = self._items[0]
                playing, played = cur.seg_id, cur.pos / self.sample_rate
                n = int(FADE_S * self.sample_rate)
                tail = cur.audio[cur.pos:cur.pos + n].copy()
                tail *= np.linspace(1.0, 0.0, len(tail), dtype=np.float32)
                fade = _Item(None, tail)
                fade.started = True
                self._items.clear()
                if len(tail):
                    self._items.append(fade)
            else:
                self._items.clear()
            return playing, played

    def _mix(self, frames: int) -> np.ndarray:
        out = np.zeros(frames, dtype=np.float32)
        now = time.perf_counter()
        with self._lock:
            filled = 0
            while filled < frames and self._items:
                it = self._items[0]
                if not it.started:
                    it.started = True
                    if it.seg_id is not None:
                        self._notifier.post("start", it.seg_id, now)
                n = min(frames - filled, len(it.audio) - it.pos)
                out[filled:filled + n] = it.audio[it.pos:it.pos + n]
                it.pos += n
                filled += n
                if it.pos >= len(it.audio):
                    self._items.popleft()
                    if it.seg_id is not None:
                        self._notifier.post("end", it.seg_id, now)
        g0, g1 = self._gain, self._target_gain
        if g0 != g1:  # ramp over this block to avoid zipper noise
            out *= np.linspace(g0, g1, frames, dtype=np.float32)
            self._gain = g1
        elif g0 != 1.0:
            out *= g0
        return out


class SpeakerSink(_QueueMixer):
    """Local speakers via PortAudio. The stream stays open while the app runs:
    no start-up delay per reply, and the device never suspends mid-conversation."""

    def __init__(self, device: str | int | None = None, sample_rate: int = 24000, block_ms: int = 20):
        self._init_mixer(sample_rate)
        self.device = device
        self.block_ms = block_ms
        self._stream = None
        self._ratio = 1.0  # device rate / sample_rate when the device can't do our rate

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return
        info = sd.query_devices(self.device, "output")
        last = None
        for rate in (self.sample_rate, int(info["default_samplerate"])):
            try:
                stream = sd.OutputStream(device=self.device, channels=1, samplerate=rate, dtype="float32",
                                         blocksize=int(rate * self.block_ms / 1000),
                                         callback=self._callback, latency="low")
                stream.start()
                self._stream, self._ratio = stream, rate / self.sample_rate
                log.info("Speaker open: %s @ %d Hz", info["name"], rate)
                return
            except Exception as e:  # noqa: BLE001
                last = e
        raise RuntimeError(f"Could not open speaker {info['name']!r}: {last}")

    def enqueue(self, seg_id, audio):
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if self._ratio != 1.0 and len(a):
            n = int(round(len(a) * self._ratio))
            a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
        super().enqueue(seg_id, a)

    def flush(self):
        playing, played = super().flush()
        return playing, played / self._ratio

    def _callback(self, outdata, frames, time_info, status):  # PortAudio thread
        outdata[:, 0] = self._mix(frames)

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._notifier.close()


class VirtualSink(_QueueMixer):
    """Plays on a clock instead of a sound card. ``speed`` > 1 runs faster than real time."""

    def __init__(self, sample_rate: int = 24000, speed: float = 1.0, block_ms: int = 10):
        self._init_mixer(sample_rate)
        self.speed = speed
        self.block = int(sample_rate * block_ms / 1000)
        self.played: list[np.ndarray] = []
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self) -> None:
        if self._t is None:
            self._t = threading.Thread(target=self._run, name="virtual-sink", daemon=True)
            self._t.start()

    def _run(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            out = self._mix(self.block)
            if np.any(out):
                self.played.append(out)
            nxt += self.block / self.sample_rate / self.speed
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def close(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(2)
        self._notifier.close()


def list_output_labels() -> list[str]:
    """Speaker devices as 'name (host API)', like the microphone list."""
    import sounddevice as sd

    apis = sd.query_hostapis()
    return [f"{d['name']} ({apis[d['hostapi']]['name']})" for d in sd.query_devices()
            if d["max_output_channels"] > 0 and "WDM-KS" not in apis[d["hostapi"]]["name"]]


def resolve_output(label: str | None) -> int | None:
    """Saved speaker label -> device index; None = system default."""
    if not label:
        return None
    import sounddevice as sd

    apis = sd.query_hostapis()
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] > 0 and f"{d['name']} ({apis[d['hostapi']]['name']})" == label:
            return i
    log.warning("Saved speaker %r not found; using system default", label)
    return None
