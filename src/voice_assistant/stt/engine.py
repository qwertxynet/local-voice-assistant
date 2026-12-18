"""Speech-to-text engines.

``SttEngine`` is the interface the rest of the app uses, so faster-whisper can
later be swapped for whisper.cpp or an NPU backend without touching callers.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..config import SttSettings

log = logging.getLogger(__name__)


@dataclass
class SttResult:
    text: str
    seconds: float          # wall time spent transcribing
    audio_seconds: float


class SttEngine(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, *, final: bool) -> SttResult: ...


# Whisper sometimes "hears" these in near-silence or noise.
_HALLUCINATIONS = {
    "", "you", "thank you.", "thanks for watching!", "thank you for watching.",
    "bye.", ".", "thank you", "thanks for watching.",
}


class FasterWhisperEngine:
    def __init__(self, settings: SttSettings, download_root: str | None = None):
        from faster_whisper import WhisperModel

        self.settings = settings
        device = settings.device
        compute = settings.compute_type
        if device == "auto":
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        if device == "cpu" and compute in ("float16", "int8_float16"):
            compute = "int8"
        t = time.perf_counter()
        self._model = WhisperModel(
            settings.model, device=device, compute_type=compute,
            cpu_threads=settings.cpu_threads, download_root=download_root,
        )
        if device == "cuda":
            # Missing CUDA libraries (e.g. cuBLAS) only fail on the first transcribe,
            # so probe now and fall back to the CPU instead of failing mid-conversation.
            try:
                list(self._model.transcribe(np.zeros(8000, dtype=np.float32), language="en")[0])
            except Exception as e:  # noqa: BLE001
                log.warning("CUDA speech recognition failed (%s); falling back to CPU", e)
                device, compute = "cpu", "int8"
                self._model = WhisperModel(
                    settings.model, device=device, compute_type=compute,
                    cpu_threads=settings.cpu_threads, download_root=download_root,
                )
        self.load_seconds = time.perf_counter() - t
        self.name = f"faster-whisper {settings.model} ({device}/{compute})"
        log.info("Loaded %s in %.1fs", self.name, self.load_seconds)

    def warmup(self) -> None:
        self.transcribe(np.zeros(16000, dtype=np.float32), final=True)

    def transcribe(self, audio: np.ndarray, *, final: bool) -> SttResult:
        t = time.perf_counter()
        segments, _info = self._model.transcribe(
            audio,
            language=self.settings.language or None,
            beam_size=self.settings.final_beam_size if final else 1,
            without_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,  # our own streaming VAD already gated the audio
        )
        parts = []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            parts.append(seg.text.strip())
        text = " ".join(p for p in parts if p).strip()
        if text.lower() in _HALLUCINATIONS:
            text = ""
        return SttResult(text, time.perf_counter() - t, audio.size / 16000)
