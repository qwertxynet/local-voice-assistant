"""Runs STT off the audio thread.

Finals are queued and always processed, in order. Partials use a single
"latest wins" slot: if the engine is busy, older partial requests are simply
replaced, so live text never falls behind your voice.

If the engine has a separate ``partial_engine`` (live captions on the NPU, finals on the GPU), partials get
their own worker thread, so a final never waits behind a caption.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .engine import SttEngine

log = logging.getLogger(__name__)


@dataclass
class _Job:
    utt_id: int
    audio: np.ndarray
    final: bool
    submitted: float          # perf_counter when submitted
    speech_end: float | None  # perf_counter when the turn ended (finals)


@dataclass
class TranscriptUpdate:
    utt_id: int
    text: str
    final: bool
    stt_ms: float             # engine time
    latency_ms: float         # finals: end of speech -> text ready; partials: submit -> ready
    audio_seconds: float


class StreamingTranscriber:
    def __init__(self, engine: SttEngine, on_update: Callable[[TranscriptUpdate], None],
                 on_error: Callable[[str], None] | None = None):
        self.engine = engine
        self.on_update = on_update
        self.on_error = on_error or (lambda msg: log.error(msg))
        self._finals: deque[_Job] = deque()
        self._partial: _Job | None = None
        self._finalized: set[int] = set()
        self._cv = threading.Condition()
        self._stop = False
        self._busy = False
        self._cap_busy = False
        self._caption_engine = getattr(engine, "partial_engine", None)
        self._thread = threading.Thread(target=self._run, name="stt-worker", daemon=True)
        self._cap_thread = threading.Thread(target=self._run, args=(True,), name="stt-captions", daemon=True) \
            if self._caption_engine is not None else None

    def start(self) -> None:
        self._thread.start()
        if self._cap_thread is not None:
            self._cap_thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout)
        if self._cap_thread is not None:
            self._cap_thread.join(timeout)

    # -- producers (audio thread) -------------------------------------------
    def submit_partial(self, utt_id: int, audio: np.ndarray) -> None:
        with self._cv:
            if utt_id in self._finalized:
                return
            self._partial = _Job(utt_id, audio, False, time.perf_counter(), None)
            self._cv.notify_all()       # two workers may be waiting (finals, captions)

    def submit_final(self, utt_id: int, audio: np.ndarray, speech_end: float | None = None) -> None:
        with self._cv:
            self._finalized.add(utt_id)
            if self._partial and self._partial.utt_id == utt_id:
                self._partial = None
            now = time.perf_counter()
            self._finals.append(_Job(utt_id, audio, True, now, speech_end or now))
            self._cv.notify_all()       # two workers may be waiting (finals, captions)

    @property
    def busy(self) -> bool:
        return self._busy or self._cap_busy

    def idle(self) -> bool:
        with self._cv:
            return not self._busy and not self._cap_busy and not self._finals and self._partial is None

    # -- worker --------------------------------------------------------------
    def _next_job(self, captions: bool = False) -> _Job | None:
        split = self._caption_engine is not None
        with self._cv:
            if captions:                       # caption worker: partials only
                while not self._stop and self._partial is None:
                    self._cv.wait()
            elif split:                        # final worker when captions have their own: finals only
                while not self._stop and not self._finals:
                    self._cv.wait()
            else:
                while not self._stop and not self._finals and self._partial is None:
                    self._cv.wait()
            if self._stop:
                return None
            if self._finals and not captions:
                job = self._finals.popleft()
            else:
                job, self._partial = self._partial, None
            if captions:
                self._cap_busy = True
            else:
                self._busy = True
            return job

    def _run(self, captions: bool = False) -> None:
        engine = self._caption_engine if captions else self.engine
        while True:
            job = self._next_job(captions)
            if job is None:
                return
            try:
                if job.audio.size < 1600:  # <0.1 s: nothing useful to transcribe
                    res_text, stt_s, audio_s = "", 0.0, job.audio.size / 16000
                else:
                    res = engine.transcribe(job.audio, final=job.final)
                    res_text, stt_s, audio_s = res.text, res.seconds, res.audio_seconds
                # Drop a partial that finished after its final was queued.
                if not job.final and job.utt_id in self._finalized:
                    continue
                ref = job.speech_end if job.final else job.submitted
                self.on_update(TranscriptUpdate(
                    job.utt_id, res_text, job.final, stt_s * 1000,
                    (time.perf_counter() - ref) * 1000, audio_s,
                ))
            except Exception as e:  # never let the worker die silently
                log.exception("STT failed")
                self.on_error(f"Speech recognition error: {e}")
            finally:
                with self._cv:
                    if captions:
                        self._cap_busy = False
                    else:
                        self._busy = False
