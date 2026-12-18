"""Benchmark Kokoro TTS variants on this machine.

    python tools/bench_tts.py [model_dir] [voice]

Measures time-to-audio for a short first chunk and a full sentence, and the
real-time factor (synthesis time / audio length; < 1 means faster than speech).
Saves samples to docs/benchmarks/tts-samples/ so the voices can be listened to.
"""
from __future__ import annotations

import json, os, platform, statistics, sys, time, wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "models" / "kokoro"
VOICE = sys.argv[2] if len(sys.argv) > 2 else "am_michael"
TEXTS = [
    "Yeah, fair point.",
    "Start with one tiny thing: clear just the left side of the desk.",
    "Honestly, keeping a laptop plugged in all the time wears the battery faster, so cap the charge at eighty percent if you can.",
]


def save(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())


def run(model: str, threads: int, provider: str) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    t = time.perf_counter()
    sess = ort.InferenceSession(str(MODEL_DIR / model), so, providers=[provider])
    tts = Kokoro.from_session(sess, str(MODEL_DIR / "voices-v1.0.bin"))
    tts.create("Warm up.", voice=VOICE)
    load = time.perf_counter() - t
    rows = []
    for i, text in enumerate(TEXTS):
        times = []
        for _ in range(3):
            t = time.perf_counter()
            audio, sr = tts.create(text, voice=VOICE)
            times.append(time.perf_counter() - t)
        dur = len(audio) / sr
        rows.append({"words": len(text.split()), "synth_ms": round(statistics.median(times) * 1000),
                     "audio_s": round(dur, 2), "rtf": round(statistics.median(times) / dur, 3)})
        if threads == THREADS[0]:
            save(ROOT / "docs" / "benchmarks" / "tts-samples" / f"{model.replace('.onnx', '')}-{VOICE}-{i}.wav", audio, sr)
    return {"model": model, "provider": provider, "threads": threads, "load_s": round(load, 1), "rows": rows}


THREADS = [4, 8]
if __name__ == "__main__":
    results = []
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    print("machine:", platform.node(), "| providers:", providers, "| voice:", VOICE)
    for model in ("kokoro-v1.0.onnx", "kokoro-v1.0.int8.onnx", "kokoro-v1.0.fp16.onnx"):
        for threads in THREADS:
            try:
                r = run(model, threads, "CPUExecutionProvider")
            except Exception as e:  # noqa: BLE001
                r = {"model": model, "threads": threads, "error": str(e)[:200]}
            results.append(r)
            print(json.dumps(r), flush=True)
    out = ROOT / "docs" / "benchmarks" / f"tts-{platform.node()}.json"
    out.write_text(json.dumps(results, indent=1))
    print("saved", out)
