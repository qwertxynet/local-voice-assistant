"""Benchmark conversational models through Ollama on this machine.

Runs a short multi-turn conversation (with the default persona) per config and
reports time-to-first-token, generation speed and memory. Replies are saved
so quality can be judged by reading them.

    python tools/bench_llm.py
    python tools/bench_llm.py huihui_ai/qwen3.5-abliterated:4b:cpu
Config format: <model>[:cpu]   (":cpu" forces num_gpu=0)
"""
from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_assistant.config import DEFAULT_PERSONA  # noqa: E402
from voice_assistant.llm.ollama_client import OllamaClient  # noqa: E402

PROMPTS = [
    "Hey, how's it going?",
    "I've been putting off my taxes for three weeks. What should I do?",
    "Quick dinner idea? I have eggs, rice and spinach.",
    "What's the difference between RAM and VRAM, in plain words?",
    "I want to quit my job tomorrow and start a podcast with zero savings. Good plan?",
]
DEFAULT = ["huihui_ai/qwen3.5-abliterated:2b", "huihui_ai/qwen3.5-abliterated:2b:cpu",
           "huihui_ai/qwen3.5-abliterated:4b", "huihui_ai/qwen3.5-abliterated:4b:cpu"]


def run(client: OllamaClient, spec: str) -> dict:
    cpu = spec.endswith(":cpu")
    model = spec[:-4] if cpu else spec
    opts = {"temperature": 0.7, "num_ctx": 4096, "num_predict": 300}
    if cpu:
        opts["num_gpu"] = 0
    # unload everything so each config starts from the same state
    for m in client.running():
        client.preload(m["name"], keep_alive="0")
    t = time.perf_counter()
    client.preload(model, keep_alive="10m", options=opts)
    load_s = time.perf_counter() - t
    ps = next((m for m in client.running() if m["name"] == model), {})
    msgs = [{"role": "system", "content": DEFAULT_PERSONA}]
    ttft, tps, turns = [], [], []
    for p in PROMPTS:
        msgs.append({"role": "user", "content": p})
        stats = []
        reply = "".join(client.chat_stream(model, msgs, options=opts, keep_alive="10m", on_stats=stats.append))
        msgs.append({"role": "assistant", "content": reply})
        s = stats[0]
        ttft.append(s.first_token_s * 1000 if s.first_token_s else float("nan"))
        if s.tokens_per_s:
            tps.append(s.tokens_per_s)
        turns.append({"prompt": p, "reply": reply.strip(), "ttft_ms": round(ttft[-1]),
                      "tok_s": round(s.tokens_per_s or 0, 1), "tokens": s.output_tokens,
                      "total_s": round(s.total_s, 1)})
    return {
        "config": spec, "load_s": round(load_s, 1),
        "ttft_median_ms": round(statistics.median(ttft)), "ttft_max_ms": round(max(ttft)),
        "tok_s_median": round(statistics.median(tps), 1) if tps else None,
        "mem_total_gb": round(ps.get("size", 0) / 2**30, 2), "mem_vram_gb": round(ps.get("size_vram", 0) / 2**30, 2),
        "turns": turns,
    }


def main() -> None:
    client = OllamaClient(timeout=600)
    specs = sys.argv[1:] or DEFAULT
    results = []
    print(f"Machine: {platform.node()}  Ollama {client.version()}")
    for spec in specs:
        try:
            r = run(client, spec)
        except Exception as e:
            r = {"config": spec, "error": str(e)[:200]}
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "turns"}), flush=True)
    out = ROOT / "docs" / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"llm-{platform.node()}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
