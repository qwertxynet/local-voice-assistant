"""Turn-taking: who is talking, interruptions, the "stop" command, echo.

Inputs come from the listening pipeline (speech start/end, partial and final
transcripts), the conversation agent (reply tokens) and the speaker (when audio
starts). The manager decides:

* **Barge-in.** You start talking while the assistant speaks: its voice ducks at
  once; it stops when the interruption is confirmed (see ``VoiceSettings.barge_in``),
  the reply generation is cancelled, and history keeps only what you heard.
* **Stop.** "stop", "shut up", "be quiet"… silence it without asking the model.
  Only the spoken reply is cancelled: background work (Phase 5) is left alone.
* **Echo.** Without echo cancellation the mic hears the assistant. Transcripts
  that mostly repeat what it just said are ignored instead of answered.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

from .config import VoiceSettings, data_dir
from .llm.conversation import AgentCallbacks
from .speech.speaker import SpeakerCallbacks

log = logging.getLogger(__name__)

STOP_PHRASES = {
    "stop", "stop it", "stop talking", "stop stop", "please stop", "ok stop", "okay stop",
    "shut up", "be quiet", "quiet", "hush", "enough", "thats enough", "silence", "stop please",
    "alright stop", "all right stop", "never mind", "nevermind",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower().replace("'", "")).strip()


def is_stop_command(text: str) -> bool:
    n = re.sub(r"\s+", " ", _norm(text))
    return n in STOP_PHRASES


_COMMON = {"the", "a", "an", "and", "or", "to", "of", "in", "on", "is", "it", "its", "i", "you",
           "that", "this", "for", "with", "be", "are", "so", "just", "but", "at", "do", "me", "my"}


def echo_score(heard: str, spoken: str) -> float:
    """Share of the heard words that the assistant itself just said (filler words ignored)."""
    h = _norm(heard).split()
    content = [w for w in h if w not in _COMMON]
    h = content or h
    s = set(_norm(spoken).split())
    if not h or not s:
        return 0.0
    return sum(w in s for w in h) / len(h)


@dataclass
class TurnCallbacks:
    on_barge_in: Callable[[int, str], None] = lambda rid, spoken: None   # reply cut off, text heard
    on_stopped: Callable[[str], None] = lambda reason: None              # "stop" command / button
    on_echo_ignored: Callable[[str], None] = lambda text: None
    on_voice_latency: Callable[[int, float, bool], None] = lambda rid, ms, from_speech: None
    on_speaking: Callable[[bool], None] = lambda on: None


class TurnManager:
    def __init__(self, settings: VoiceSettings, callbacks: TurnCallbacks | None = None, metrics_path=None):
        self.s = settings
        self.cb = callbacks or TurnCallbacks()
        self.agent = None
        self.speaker = None
        self.divert: Callable[[str], bool] | None = None
        self._say_id = 0
        self.metrics_path = metrics_path or (data_dir() / "metrics.jsonl")
        self._lock = threading.RLock()
        self._barge_utt: int | None = None
        self._barge_confirmed = False
        self._ended_utts: set[int] = set()
        self._timer: threading.Timer | None = None
        self._barge_t0: float | None = None
        self._pending_t0: tuple[float, bool] | None = None   # (time, from_speech) for the next reply
        self._reply_t0: dict[int, tuple[float, bool]] = {}
        self._first_token_logged: set[int] = set()

    def update_settings(self, settings: VoiceSettings) -> None:
        self.s = settings

    @property
    def voice_on(self) -> bool:
        return self.speaker is not None and self.s.enabled

    # -- wiring ------------------------------------------------------------------
    def wrap_agent_callbacks(self, ui: AgentCallbacks) -> AgentCallbacks:
        def start(rid):
            log.info("Reply %d started", rid)
            with self._lock:
                if self._pending_t0 is not None:
                    self._reply_t0[rid] = self._pending_t0
                    self._pending_t0 = None
            if self.voice_on:
                self.speaker.begin(rid)
            ui.on_reply_start(rid)

        def token(rid, chunk):
            if rid not in self._first_token_logged:
                self._first_token_logged.add(rid)
                log.info("Reply %d first token", rid)
            if self.voice_on:
                self.speaker.feed(rid, chunk)
            ui.on_token(rid, chunk)

        def done(rid, text, m):
            if self.voice_on:
                self.speaker.end(rid)
            ui.on_reply_done(rid, text, m)

        return AgentCallbacks(on_state=ui.on_state, on_reply_start=start, on_token=token,
                              on_reply_done=done, on_error=ui.on_error, on_recall=ui.on_recall,
                              on_tool=ui.on_tool)

    def wrap_speaker_callbacks(self, ui: SpeakerCallbacks) -> SpeakerCallbacks:
        def first_audio(rid, t):
            with self._lock:
                t0 = self._reply_t0.pop(rid, None)
            if t0 is not None:
                ms = (t - t0[0]) * 1000
                self._log({"type": "voice_reply", "reply_id": rid, "ms": round(ms, 1),
                           "from": "speech_end" if t0[1] else "submit"})
                self.cb.on_voice_latency(rid, ms, t0[1])
            ui.on_first_audio(rid, t)

        def speaking(on):
            self.cb.on_speaking(on)
            ui.on_speaking(on)

        return SpeakerCallbacks(on_speaking=speaking, on_first_audio=first_audio,
                                on_reply_spoken=ui.on_reply_spoken, on_info=ui.on_info, on_error=ui.on_error)

    # -- pipeline inputs -----------------------------------------------------------
    def speech_started(self, utt: int) -> None:
        with self._lock:
            if not (self.voice_on and self.speaker.speaking) or self.s.barge_in == "off":
                return
            self._barge_utt, self._barge_confirmed = utt, False
            self._barge_t0 = time.perf_counter()
            self.speaker.set_ducked(True)
            if self.s.barge_in == "fast":
                self._timer = threading.Timer(self.s.barge_confirm_ms / 1000, self._confirm_fast, (utt,))
                self._timer.daemon = True
                self._timer.start()

    def speech_ended(self, utt: int) -> None:
        with self._lock:
            self._ended_utts.add(utt)
            if len(self._ended_utts) > 50:
                self._ended_utts = set(sorted(self._ended_utts)[-20:])

    def _confirm_fast(self, utt: int) -> None:
        with self._lock:
            if self._barge_utt == utt and not self._barge_confirmed and utt not in self._ended_utts:
                self._interrupt("barge-in")

    def partial(self, utt: int, text: str) -> None:
        with self._lock:
            if self._barge_utt != utt or self._barge_confirmed or not _norm(text):
                return
            if is_stop_command(text) or not self._is_echo(text):
                self._interrupt("barge-in")

    def final(self, utt: int, text: str, speech_end: float | None = None) -> str:
        """Handle a finished utterance. Returns "sent", "stop", "echo" or "empty"."""
        text = text.strip()
        with self._lock:
            barge = self._barge_utt == utt
            pending = barge and not self._barge_confirmed
            if not _norm(text):
                if pending:
                    self._cancel_barge()
                return "empty"
            if is_stop_command(text):
                self._interrupt("stop", notify_stop=True)
                return "stop"
            if pending and self._is_echo(text):
                self._cancel_barge()
                self.cb.on_echo_ignored(text)
                return "echo"
            if not barge and self.voice_on and self.speaker.speaking and self._is_echo(text):
                self.cb.on_echo_ignored(text)
                return "echo"
            if pending or (self.voice_on and self.speaker.speaking):
                self._interrupt("barge-in")
            if barge:
                self._barge_utt = None
            self._pending_t0 = (speech_end, True) if speech_end else (time.perf_counter(), False)
        if self.divert is not None and self.divert(text):
            return "diverted"             # e.g. Hermes Direct is open: the words go there, unchanged
        self.agent.submit(text, speech_end=speech_end)
        return "sent"

    def say(self, text: str) -> None:
        """Speak text that isn't a reply from the chat model (Hermes Direct)."""
        if not (self.voice_on and text.strip()):
            return
        self._say_id += 1
        rid = 1_000_000 + self._say_id
        self.speaker.begin(rid)
        self.speaker.feed(rid, text)
        self.speaker.end(rid)

    def typed(self, text: str, images: list[str] | tuple[str, ...] | None = None) -> None:
        text = text.strip()
        if not text:
            return
        with self._lock:
            if self.voice_on and self.speaker.speaking:
                self._interrupt("typed")
            self._pending_t0 = (time.perf_counter(), False)
        self.agent.submit(text, images=images)

    def stop_all(self) -> None:
        """Stop button / Esc: silence and cancel the reply."""
        with self._lock:
            self._interrupt("stop", notify_stop=True)

    # -- internals -----------------------------------------------------------------
    def _is_echo(self, text: str) -> bool:
        if not self.voice_on:
            return False
        recent = self.speaker.recent_text()
        words = _norm(text).split()
        if not recent or not words:
            return False
        if len(words) == 1:
            return words[0] in set(_norm(recent).split())
        return echo_score(text, recent) >= 0.6

    def _cancel_barge(self) -> None:
        if self._timer:
            self._timer.cancel()
        self._barge_utt, self._barge_confirmed = None, False
        if self.voice_on:
            self.speaker.set_ducked(False)

    def _interrupt(self, reason: str, notify_stop: bool = False) -> None:
        if notify_stop or reason == "stop":
            try:
                from .fasttools import stop_desktop_control
                stop_desktop_control()
            except Exception:
                pass
        if self._timer:
            self._timer.cancel()
        if self._barge_utt is not None:
            self._barge_confirmed = True
        t0, self._barge_t0 = self._barge_t0, None
        report = self.speaker.stop() if self.voice_on else None
        if self.agent is not None:
            self.agent.cancel_reply()
        if report is not None and not report.complete:
            self.agent.set_spoken(report.reply_id, report.spoken)
            rec = {"type": "interrupt", "reason": reason, "reply_id": report.reply_id,
                   "heard_words": len(report.spoken.split())}
            if t0 is not None and reason == "barge-in":
                # from the moment your speech was detected (VAD already needed min_speech_ms)
                rec["after_speech_start_ms"] = round((time.perf_counter() - t0) * 1000)
            self._log(rec)
            self.cb.on_barge_in(report.reply_id, report.spoken)
        if notify_stop:
            self.cb.on_stopped(reason)

    def _log(self, rec: dict) -> None:
        rec = {"ts": time.time(), **rec}
        try:
            with open(self.metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass
