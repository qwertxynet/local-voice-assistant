"""Turn detection from per-frame VAD probabilities.

Pure logic (no audio I/O, no models) so it is fully unit-testable.

Events produced by :meth:`Endpointer.push`:
* ``("speech_start", None)``     - your turn began (pre-roll included in audio)
* ``("speech_end", audio)``      - your turn ended; ``audio`` is the full utterance
* ``("forced_end", audio)``      - utterance hit the max length and was cut
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..config import VadSettings

SAMPLE_RATE = 16000


@dataclass
class EndpointEvent:
    kind: str
    audio: np.ndarray | None = None


class Endpointer:
    def __init__(self, settings: VadSettings, frame_samples: int = 512):
        self.s = settings
        self.frame = frame_samples
        self.frame_ms = frame_samples * 1000 / SAMPLE_RATE
        self.reset()

    # -- helpers -------------------------------------------------------------
    def _frames(self, ms: float) -> int:
        return max(1, int(round(ms / self.frame_ms)))

    def reset(self) -> None:
        self.in_speech = False
        self._preroll: deque[np.ndarray] = deque(maxlen=self._frames(self.s.pre_roll_ms))
        self._candidate: list[np.ndarray] = []   # frames while deciding if speech is real
        self._speech_run = 0
        self._silence_run = 0
        self._utterance: list[np.ndarray] = []

    @property
    def utterance_audio(self) -> np.ndarray:
        if not self._utterance:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._utterance)

    @property
    def trailing_silence_ms(self) -> float:
        """How long you've been quiet within the current turn."""
        return self._silence_run * self.frame_ms if self.in_speech else 0.0

    @property
    def utterance_seconds(self) -> float:
        return len(self._utterance) * self.frame / SAMPLE_RATE

    # -- main ----------------------------------------------------------------
    def push(self, frame: np.ndarray, prob: float) -> list[EndpointEvent]:
        events: list[EndpointEvent] = []
        is_speech = prob >= self.s.speech_threshold
        # hysteresis: once speaking, require a clearly lower prob to count as silence
        is_silence = prob < max(0.0, self.s.speech_threshold - 0.15)

        if not self.in_speech:
            if is_speech:
                self._speech_run += 1
                self._candidate.append(frame)
                if self._speech_run >= self._frames(self.s.min_speech_ms):
                    self.in_speech = True
                    self._utterance = list(self._preroll) + self._candidate
                    self._preroll.clear()
                    self._candidate = []
                    self._silence_run = 0
                    events.append(EndpointEvent("speech_start"))
            else:
                # a too-short blip: fold it back into the pre-roll window
                for f in self._candidate:
                    self._preroll.append(f)
                self._candidate = []
                self._speech_run = 0
                self._preroll.append(frame)
            return events

        # in speech
        self._utterance.append(frame)
        if is_silence:
            self._silence_run += 1
        elif is_speech:
            self._silence_run = 0
        if self._silence_run >= self._frames(self.s.end_silence_ms):
            events.append(EndpointEvent("speech_end", self._finish(trim_frames=self._silence_run)))
        elif self.utterance_seconds >= self.s.max_utterance_s:
            events.append(EndpointEvent("forced_end", self._finish(trim_frames=0)))
            # still speaking: the next frames start a fresh utterance immediately
            self.in_speech = True
            self._utterance = []
            events.append(EndpointEvent("speech_start"))
        return events

    def _finish(self, trim_frames: int) -> np.ndarray:
        # keep ~200 ms of the trailing silence so word endings are not clipped
        keep = self._frames(200)
        frames = self._utterance
        if trim_frames > keep:
            frames = frames[: len(frames) - (trim_frames - keep)]
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        self.in_speech = False
        self._utterance = []
        self._speech_run = 0
        self._silence_run = 0
        self._candidate = []
        return audio
