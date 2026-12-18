"""Benchmark speech-recognition configs on this machine.

Each config runs in its own subprocess with a timeout, so a hung GPU run
cannot block the rest. Uses the real-speech fixtures in tests/fixtures.

    python tools/bench_stt.py                       # default matrix
    python tools/bench_stt.py base.en:cpu:int8 small.en:cuda:float32
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ["tiny.en:cpu:int8", "base.en:cpu:int8", "small.en:cpu:int8",
           "tiny.en:cuda:float32", "base.en:cuda:float32"]
EXPECT = {
    "hello.wav": "hello there can you hear me clearly",
    "weather.wav": "what is the weather going to be like tomorrow afternoon",
    "project.wav": "remind me to finish the homepage for the client website before friday",
}


def _norm(t: str) -> list[str]:
    return "".join(c for c in t.lower() if c.isalnum() or c.isspace()).split()


def _wer(ref: str, hyp: str) -> float:
    r, h = _norm(ref), _norm(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)] / max(1, len(r))


def run_one(spec: str) -> dict:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
    import numpy as np
    import psutil
    from conftest import load_wav
    from voice_assistant.config import SttSettings
    from voice_assistant.stt.engine import FasterWhisperEngine

    model, device, compute = spec.split(":")
    eng = FasterWhisperEngine(SttSettings(model=model, device=device, compute_type=compute))
    eng.warmup()
    lat, wers, audio_s = [], [], 0.0
    for name, ref in EXPECT.items():
        audio = load_wav(name)
        for _ in range(3):
            r = eng.transcribe(audio, final=True)
            lat.append(r.seconds)
        audio_s += audio.size / 16000
        wers.append(_wer(ref, r.text))
    rss = psutil.Process().memory_info().rss / 2**20
    return {"config": spec, "load_s": round(eng.load_seconds, 1),
            "median_ms": round(float(np.median(lat)) * 1000), "max_ms": round(max(lat) * 1000),
            "rtf": round(sum(lat) / 3 / audio_s, 3), "wer": round(sum(wers) / len(wers), 3),
            "rss_mb": round(rss)}


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        print("RESULT " + json.dumps(run_one(sys.argv[2])), flush=True)
        return
    specs = sys.argv[1:] or DEFAULT
    results = []
    print(f"Machine: {platform.node()}  {platform.processor()}")
    for spec in specs:
        t = time.perf_counter()
        try:
            p = subprocess.run([sys.executable, __file__, "--one", spec], capture_output=True,
                               text=True, timeout=240)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            res = json.loads(line[7:]) if line else {"config": spec, "error": (p.stderr.strip().splitlines() or ["?"])[-1][:160]}
        except subprocess.TimeoutExpired:
            res = {"config": spec, "error": f"timed out after {time.perf_counter() - t:.0f}s"}
        results.append(res)
        print(json.dumps(res), flush=True)
    out = ROOT / "docs" / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"stt-{platform.node()}-{stamp}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
