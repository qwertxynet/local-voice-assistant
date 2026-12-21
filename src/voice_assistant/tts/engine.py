"""Text-to-speech engines.

``TtsEngine`` is the interface the speaker uses, so Kokoro can later be swapped
(Piper, Chatterbox, a cloud voice) without touching callers.

Kokoro (82M, ONNX) was chosen from measurements (docs/STATUS.md): on the 3591's
RTX 1000 Ada a full sentence takes ~110 ms, on its CPU ~1 s. Chatterbox needs
2-3 GB of VRAM the 6 GB GPU doesn't have next to the 4B chat model and Whisper.
"""
from __future__ import annotations

import logging
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from ..config import VoiceSettings

log = logging.getLogger(__name__)

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"
KOKORO_FILES = {"kokoro-v1.0.onnx": 325_505_369, "voices-v1.0.bin": 28_214_398}
# English voices, for the settings dialog (a = US, b = UK; f/m = female/male).
ENGLISH_VOICES = [
    "am_michael", "am_fenrir", "am_puck", "am_echo", "am_eric", "am_liam", "am_onyx", "am_adam",
    "bm_george", "bm_fable", "bm_lewis", "bm_daniel",
    "af_heart", "af_bella", "af_nicole", "af_sarah", "af_nova", "bf_emma", "bf_isabella",
]


class TtsEngine(Protocol):
    name: str
    sample_rate: int

    def synthesize(self, text: str) -> np.ndarray: ...


_MD = re.compile(r"[*_#`>|~]+")
_URL = re.compile(r"https?://\S+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")


def speakable(text: str) -> str:
    """Strip what shouldn't be read aloud (markdown, emoji, raw URLs)."""
    text = _URL.sub("the link", text)
    text = _MD.sub("", text)
    text = _EMOJI.sub("", text)
    text = text.replace("—", ", ").replace("–", ", ")
    return re.sub(r"\s+", " ", text).strip()


def ensure_kokoro_files(model_dir: Path, on_progress: Callable[[str], None] = lambda m: None) -> None:
    """Download the Kokoro model + voices on first use (not bundled: spec forbids shipping weights)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, size in KOKORO_FILES.items():
        dest = model_dir / name
        if dest.exists() and dest.stat().st_size == size:
            continue
        on_progress(f"Downloading voice model {name} ({size // 1_000_000} MB)…")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(KOKORO_RELEASE + name, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        if tmp.stat().st_size != size:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Download of {name} was incomplete")
        tmp.replace(dest)


def _cuda_provider_available() -> bool:
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    try:  # onnxruntime-gpu >= 1.21: load the pip-installed CUDA/cuDNN libraries
        ort.preload_dlls()
    except Exception as e:  # noqa: BLE001
        log.info("onnxruntime preload_dlls: %s", e)
    return True





class KokoroEngine:
    sample_rate = 24000

    def __init__(self, settings: VoiceSettings, model_dir: Path,
                 on_progress: Callable[[str], None] = lambda m: None):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        self.settings = settings
        ensure_kokoro_files(model_dir, on_progress)
        ort.set_default_logger_severity(3)  # constant-folding warnings are noise
        want_gpu = settings.device in ("auto", "cuda") and _cuda_provider_available()
        t = time.perf_counter()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8 if sys.platform != "win32" else 4
        # The GPU is shared with the chat model and speech recognition (6 GB on the 3591). ONNX Runtime's default
        # arena grows in power-of-two chunks and keeps them, which starved Whisper ("CUDA out of memory", seen
        # live 2026-12-18). Grow only as needed.
        cuda_opts = {"arena_extend_strategy": "kSameAsRequested"}
        providers = ([("CUDAExecutionProvider", cuda_opts)] if want_gpu else []) + ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(model_dir / "kokoro-v1.0.onnx"), so, providers=providers)
        self._tts = Kokoro.from_session(sess, str(model_dir / "voices-v1.0.bin"))
        device = "cuda" if sess.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        self._tts.create("Ready.", voice=settings.voice)  # warm-up (first CUDA run is slow)
        self.load_seconds = time.perf_counter() - t
        self.name = f"Kokoro {settings.voice} ({device})"
        log.info("Loaded %s in %.1fs", self.name, self.load_seconds)

    def synthesize(self, text: str) -> np.ndarray:
        text = speakable(text)
        if not text:
            return np.zeros(0, dtype=np.float32)
        audio, sr = self._tts.create(text, voice=self.settings.voice, speed=self.settings.speed)
        assert sr == self.sample_rate
        return np.asarray(audio, dtype=np.float32)
