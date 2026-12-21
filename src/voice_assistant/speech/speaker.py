"""Speaks streaming replies: chunk -> synthesize -> play, interruptible at any time.

It also keeps track of what was actually *heard*: each phrase is a segment, and
the sink reports when a segment starts and ends. When the user interrupts, the
spoken text is the finished segments plus the played fraction of the current
one, so the conversation history can record what the user really heard.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from ..audio.output import AudioSink
from ..config import VoiceSettings
from .chunker import SentenceChunker

log = logging.getLogger(__name__)


@dataclass
class SpeakerCallbacks:
    on_speaking: Callable[[bool], None] = lambda on: None
    on_first_audio: Callable[[int, float], None] = lambda rid, t: None   # t = perf_counter
    on_reply_spoken: Callable[[int], None] = lambda rid: None            # finished without interruption
    on_info: Callable[[str], None] = lambda msg: None
    on_error: Callable[[str], None] = lambda msg: None


@dataclass
class SpokenReport:
    reply_id: int
    spoken: str          # what the user heard
    complete: bool       # True if nothing was cut off


@dataclass
class _Seg:
    rid: int
    idx: int
    text: str
    dur: float | None = None
    state: str = "queued"          # queued | ready | playing | done | dropped
    ended_at: float | None = None
    queued_at: float = field(default_factory=time.perf_counter)
    synth_ms: float | None = None


@dataclass
class _Reply:
    rid: int
    chunker: SentenceChunker = field(default_factory=SentenceChunker)
    segs: list[_Seg] = field(default_factory=list)
    gen_done: bool = False
    active: bool = True


class _AsyncCallbacks:
    """Runs callbacks on one event thread, in order, never under the speaker's lock
    (callers may hold their own locks and call back into the speaker)."""

    def __init__(self, cb: SpeakerCallbacks):
        self._cb = cb
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._run, name="speaker-events", daemon=True).start()

    def __getattr__(self, name):
        fn = getattr(self._cb, name)
        return lambda *a: self._q.put((fn, a))

    def _run(self):
        while True:
            fn, a = self._q.get()
            try:
                fn(*a)
            except Exception:  # noqa: BLE001
                log.exception("speaker callback failed")


class Speaker:
    def __init__(self, settings: VoiceSettings, sink: AudioSink, engine_factory: Callable,
                 callbacks: SpeakerCallbacks | None = None):
        self.s = settings
        self.sink = sink
        self.engine_factory = engine_factory
        self.cb = _AsyncCallbacks(callbacks or SpeakerCallbacks())
        self.engine = None
        self._lock = threading.RLock()
        self._reply: _Reply | None = None
        self._epoch = 0
        self._q: queue.Queue = queue.Queue()
        self._speaking = False
        self._recent: list[_Seg] = []    # finished segments, for echo detection
        self._ready = threading.Event()
        self.sink.events.on_start = self._on_seg_start
        self.sink.events.on_end = self._on_seg_end
        self._thread = threading.Thread(target=self._run, name="tts", daemon=True)
        self._started = False

    # -- lifecycle -------------------------------------------------------------
    def start(self) -> None:
        if not self._started:
            self._started = True
            self.sink.start()
            self._thread.start()

    def close(self) -> None:
        self.stop()
        self._q.put(None)
        if self._started:
            self._thread.join(3)
        self.sink.close()

    def update_settings(self, settings: VoiceSettings) -> None:
        self.s = settings
        if self.engine is not None and hasattr(self.engine, "settings"):
            self.engine.settings = settings  # voice and speed apply per phrase

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    # -- feeding -----------------------------------------------------------------
    def begin(self, rid: int) -> None:
        with self._lock:
            if self._reply is not None and self._reply.active and self._reply.rid != rid:
                self.stop()
            self._reply = _Reply(rid)

    def feed(self, rid: int, text: str) -> None:
        with self._lock:
            r = self._reply
            if r is None or r.rid != rid or not r.active:
                return
            for piece in r.chunker.push(text):
                self._queue(r, piece)

    def end(self, rid: int) -> None:
        with self._lock:
            r = self._reply
            if r is None or r.rid != rid or not r.active:
                return
            for piece in r.chunker.flush():
                self._queue(r, piece)
            r.gen_done = True
            self._update_speaking()

    def _queue(self, r: _Reply, text: str) -> None:
        seg = _Seg(r.rid, len(r.segs), text)
        r.segs.append(seg)
        self._q.put((self._epoch, seg))
        self._update_speaking()

    # -- interruption ------------------------------------------------------------
    def stop(self) -> SpokenReport | None:
        """Silence immediately. Returns what the user heard of the current reply."""
        with self._lock:
            self._epoch += 1
            playing, played = self.sink.flush()
            r = self._reply
            self.sink.set_gain(1.0)
            if r is None or not r.active:
                self._update_speaking()
                return None
            r.active = False
            heard = []
            complete = True
            for seg in r.segs:
                if seg.state == "done":
                    heard.append(seg.text)
                    continue
                complete = False
                if (seg.rid, seg.idx) == playing and seg.dur:
                    words = seg.text.split()
                    n = int(len(words) * min(1.0, played / seg.dur))
                    if n:
                        heard.append(" ".join(words[:n]))
                    seg.ended_at = time.perf_counter()
                    self._recent.append(seg)
                seg.state = "dropped"
            if not r.gen_done:
                complete = False
            self._update_speaking()
            return SpokenReport(r.rid, " ".join(heard).strip(), complete)

    def set_ducked(self, ducked: bool) -> None:
        self.sink.set_gain(self.s.duck_gain if ducked else 1.0)

    @property
    def speaking(self) -> bool:
        with self._lock:
            return self._speaking

    @property
    def current_reply(self) -> int | None:
        with self._lock:
            return self._reply.rid if self._reply is not None and self._reply.active else None

    def recent_text(self, seconds: float = 4.0) -> str:
        """Text being played now or finished in the last few seconds (for echo checks)."""
        now = time.perf_counter()
        with self._lock:
            parts = [s.text for s in self._recent if s.ended_at and now - s.ended_at < seconds]
            if self._reply is not None:
                parts += [s.text for s in self._reply.segs if s.state in ("playing", "ready")]
            self._recent = [s for s in self._recent if s.ended_at and now - s.ended_at < 30]
            return " ".join(parts)

    # -- internals ---------------------------------------------------------------
    def _update_speaking(self) -> None:
        r = self._reply
        on = bool(r is not None and r.active and (not r.gen_done or
                  any(s.state in ("queued", "ready", "playing") for s in r.segs)))
        if on != self._speaking:
            self._speaking = on
            self.cb.on_speaking(on)
            if not on and r is not None and r.active and r.gen_done:
                r.active = False
                self.cb.on_reply_spoken(r.rid)

    def _run(self) -> None:
        try:
            self.engine = self.engine_factory(self.s, self.cb.on_info)
            self._ready.set()
            self.cb.on_info(f"Voice ready: {getattr(self.engine, 'name', 'tts')}")
        except Exception as e:  # noqa: BLE001
            log.exception("TTS engine failed to load")
            self.cb.on_error(f"Voice output unavailable: {e}")
            return
        while (job := self._q.get()) is not None:
            epoch, seg = job
            if epoch != self._epoch:
                continue
            try:
                t0 = time.perf_counter()
                audio = self.engine.synthesize(seg.text)
                seg.synth_ms = (time.perf_counter() - t0) * 1000
            except Exception as e:  # noqa: BLE001
                log.exception("TTS failed for %r", seg.text)
                self.cb.on_error(f"Speech synthesis failed: {e}")
                audio = None
            with self._lock:
                if epoch != self._epoch or seg.state != "queued":
                    continue
                if audio is None or not len(audio):
                    seg.state = "done"
                    seg.ended_at = time.perf_counter()
                    self._update_speaking()
                    continue
                seg.dur = len(audio) / self.engine.sample_rate
                seg.state = "ready"
                self.sink.enqueue((seg.rid, seg.idx), audio)

    def _find(self, seg_id) -> _Seg | None:
        r = self._reply
        if r is None or not isinstance(seg_id, tuple) or seg_id[0] != r.rid:
            return None
        rid, idx = seg_id
        return r.segs[idx] if idx < len(r.segs) else None

    def _on_seg_start(self, seg_id, t: float) -> None:
        with self._lock:
            seg = self._find(seg_id)
            if seg is None or seg.state != "ready":
                return
            seg.state = "playing"
            if seg.idx == 0:
                log.info("First phrase %r: waited %.0f ms in queue+synth (synth %.0f ms), %d words",
                         seg.text, (t - seg.queued_at) * 1000, seg.synth_ms or -1, len(seg.text.split()))
                self.cb.on_first_audio(seg.rid, t)

    def _on_seg_end(self, seg_id, t: float) -> None:
        with self._lock:
            seg = self._find(seg_id)
            if seg is None or seg.state not in ("playing", "ready"):
                return
            seg.state = "done"
            seg.ended_at = t
            self._recent.append(seg)
            self._update_speaking()
