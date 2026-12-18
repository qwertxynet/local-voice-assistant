"""Listening pipeline: mic -> streaming VAD -> turn endpointing -> streaming STT.

Framework-free (plain threads + callbacks) so it can be tested without Qt and
reused later by the voice conversation loop (Phase 2/3).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .audio.endpointing import Endpointer
from .audio.vad import StreamingVad
from .config import Settings, data_dir
from .stt.engine import SttEngine
from .stt.streaming import StreamingTranscriber, TranscriptUpdate

log = logging.getLogger(__name__)


class AudioSource(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def read(self, timeout: float = 0.1) -> np.ndarray | None: ...


class ArraySource:
    """Plays a 16 kHz float32 array as if it were a live mic (tests, simulation)."""

    def __init__(self, audio: np.ndarray, block: int = 512, realtime: bool = True):
        self.audio = np.asarray(audio, dtype=np.float32)
        self.block = block
        self.realtime = realtime
        self._pos = 0
        self._t0 = 0.0
        self.finished = threading.Event()

    def start(self) -> None:
        self._pos = 0
        self._t0 = time.perf_counter()

    def stop(self) -> None:
        pass

    def read(self, timeout: float = 0.1) -> np.ndarray | None:
        if self._pos >= self.audio.size:
            self.finished.set()
            time.sleep(min(timeout, 0.01))
            return None
        if self.realtime:
            due = self._t0 + (self._pos + self.block) / 16000
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        chunk = self.audio[self._pos:self._pos + self.block]
        self._pos += self.block
        return chunk


@dataclass
class PipelineCallbacks:
    on_state: Callable[[str], None] = lambda s: None            # idle|loading|listening|hearing|error
    on_level: Callable[[float, float, bool], None] = lambda rms, p, sp: None
    on_speech_start: Callable[[int], None] = lambda utt: None
    on_speech_end: Callable[[int], None] = lambda utt: None
    on_transcript: Callable[[TranscriptUpdate], None] = lambda u: None
    on_error: Callable[[str], None] = lambda msg: None
    on_info: Callable[[str], None] = lambda msg: None


@dataclass
class LatencyStats:
    finals: list[float] = field(default_factory=list)     # end of speech -> final text (ms)
    partials: list[float] = field(default_factory=list)   # submit -> partial text (ms)

    @staticmethod
    def _p(values: list[float], q: float) -> float | None:
        if not values:
            return None
        return float(np.percentile(values, q))

    def summary(self) -> dict:
        return {
            "final_count": len(self.finals),
            "final_p50_ms": self._p(self.finals, 50),
            "final_p90_ms": self._p(self.finals, 90),
            "partial_count": len(self.partials),
            "partial_p50_ms": self._p(self.partials, 50),
        }


class ListeningPipeline:
    def __init__(self, settings: Settings, callbacks: PipelineCallbacks,
                 engine_factory: Callable[[Settings], SttEngine] | None = None,
                 source_factory: Callable[[Settings], AudioSource] | None = None,
                 metrics_path=None):
        self.settings = settings
        self.cb = callbacks
        self._engine_factory = engine_factory or _default_engine_factory
        self._source_factory = source_factory or _default_source_factory
        self._engine: SttEngine | None = None
        self._engine_key: tuple | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._source: AudioSource | None = None
        self.transcriber: StreamingTranscriber | None = None
        self.stats = LatencyStats()
        self.metrics_path = metrics_path or (data_dir() / "metrics.jsonl")
        self._utt_id = 0

    # -- lifecycle -----------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="listen-pipeline", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
        self._thread = None

    def update_settings(self, settings: Settings) -> None:
        """Takes effect at the next start(); the STT model reloads only if STT settings changed."""
        self.settings = settings

    # -- internals -----------------------------------------------------------
    def _ensure_engine(self) -> SttEngine:
        s = self.settings.stt
        key = (s.model, s.device, s.compute_type, s.cpu_threads)
        if self._engine is None or self._engine_key != key:
            self.cb.on_state("loading")
            self.cb.on_info(f"Loading speech model {s.model} on {s.device} (first run downloads it)...")
            self._engine = None
            engine = self._engine_factory(self.settings)
            warm = getattr(engine, "warmup", None)
            if warm:
                warm()
            self._engine, self._engine_key = engine, key
            self.cb.on_info(f"Speech model ready: {engine.name}")
        return self._engine

    def _on_update(self, u: TranscriptUpdate) -> None:
        if u.final:
            self.stats.finals.append(u.latency_ms)
            self._log_metric({"type": "stt_final", "latency_ms": round(u.latency_ms, 1),
                              "stt_ms": round(u.stt_ms, 1), "audio_s": round(u.audio_seconds, 2),
                              "engine": getattr(self._engine, "name", "?")})
        else:
            self.stats.partials.append(u.latency_ms)
        self.cb.on_transcript(u)

    def _log_metric(self, rec: dict) -> None:
        rec["ts"] = time.time()
        try:
            with open(self.metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    def _run(self) -> None:
        try:
            engine = self._ensure_engine()
            if self._stop.is_set():
                self.cb.on_state("idle")
                return
            vad = StreamingVad()
            endpointer = Endpointer(self.settings.vad)
            self.transcriber = StreamingTranscriber(engine, self._on_update, self.cb.on_error)
            self.transcriber.start()
            self._source = self._source_factory(self.settings)
            self._source.start()
        except Exception as e:
            log.exception("Pipeline start failed")
            self.cb.on_error(str(e))
            self.cb.on_state("error")
            return

        self.cb.on_state("listening")
        partial_every = self.settings.stt.partial_interval_ms / 1000
        last_partial = 0.0
        try:
            while not self._stop.is_set():
                block = self._source.read(timeout=0.1)
                if block is None:
                    continue
                for frame, prob in vad.process(block):
                    rms = float(np.sqrt(np.mean(frame * frame)))
                    for ev in endpointer.push(frame, prob):
                        if ev.kind == "speech_start":
                            self._utt_id += 1
                            last_partial = time.perf_counter()
                            self.cb.on_state("hearing")
                            self.cb.on_speech_start(self._utt_id)
                        else:  # speech_end | forced_end
                            self.transcriber.submit_final(self._utt_id, ev.audio, time.perf_counter())
                            self.cb.on_speech_end(self._utt_id)
                            if not endpointer.in_speech:
                                self.cb.on_state("listening")
                    self.cb.on_level(rms, prob, endpointer.in_speech)
                # Once you've gone quiet a final is likely imminent: don't start a
                # partial that the final would have to queue behind.
                if (endpointer.in_speech and endpointer.trailing_silence_ms < 250
                        and time.perf_counter() - last_partial >= partial_every):
                    last_partial = time.perf_counter()
                    self.transcriber.submit_partial(self._utt_id, endpointer.utterance_audio)
            # Session stopped mid-sentence: still transcribe what was said.
            if endpointer.in_speech and endpointer.utterance_seconds > 0.3:
                self.transcriber.submit_final(self._utt_id, endpointer.utterance_audio, time.perf_counter())
                self.cb.on_speech_end(self._utt_id)
        except Exception as e:
            log.exception("Pipeline loop failed")
            self.cb.on_error(f"Audio pipeline error: {e}")
        finally:
            try:
                self._source.stop()
            except Exception:
                pass
            # let queued finals finish, then stop the worker
            deadline = time.perf_counter() + 15
            while self.transcriber and not self.transcriber.idle() and time.perf_counter() < deadline:
                time.sleep(0.05)
            if self.transcriber:
                self.transcriber.stop()
            summary = self.stats.summary()
            if summary["final_count"]:
                self._log_metric({"type": "session_summary", **summary})
            self.cb.on_state("idle")


def _default_engine_factory(settings: Settings) -> SttEngine:
    from .stt.engine import FasterWhisperEngine

    models = data_dir() / "models"
    models.mkdir(exist_ok=True)
    return FasterWhisperEngine(settings.stt, download_root=str(models))


def _default_source_factory(settings: Settings) -> AudioSource:
    from .audio.capture import MicCapture, resolve_device

    return MicCapture(resolve_device(settings.audio.input_device), settings.audio.block_ms)
