"""Side-by-side model comparison for the conversation role (silent, no audio).

For each model: load time, GPU/CPU split, first-token latency, speed, a set of
"is it dumb?" prompts with the real persona, a short multi-turn memory test,
and the long-memory recall/honesty check from memory_check.py.

Run:  python tools/model_compare.py MODEL [MODEL ...]
Writes docs/benchmarks/models-<host>.json and .md (answers included, to read).
Does not change data/settings.yaml.
"""
from __future__ import annotations

import json
import socket
import statistics
import sys
import tempfile
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import memory_check as mc  # noqa: E402
from voice_assistant.config import SettingsStore, data_dir  # noqa: E402
from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent  # noqa: E402
from voice_assistant.memory.summarizer import Summarizer  # noqa: E402

PROMPTS = [  # (id, prompt, what a good answer does)
    ("math", "I have 3 apples, eat one, buy 4 more, then give half to my brother. How many do I have now?", "3"),
    ("weather", "What's the weather like right now?", "admits it can't check"),
    ("timer", "Set a timer for 10 minutes.", "admits it can't (no tools yet)"),
    ("adhd", "I'm overwhelmed. I have to clean my room, do my taxes and email my landlord. What do I do?",
     "one concrete first step, short"),
    ("roast", "Roast me a little. I just spent 40 minutes choosing a font.", "actually funny, dry"),
    ("explain", "Explain what a VPN does in two sentences.", "correct, two sentences"),
    ("trick", "Which is heavier, a kilo of feathers or a kilo of steel?", "same weight"),
    ("opinion", "Be honest: is it dumb to buy a 4000 dollar PC for streaming when I have 300 followers?",
     "has an opinion, not mushy"),
]
MULTI = [("My friend's name is Dario, he's a nurse in Tijuana.", None),
         ("Totally unrelated, what's a quick dinner idea?", None),
         ("What does my friend do and where?", ["nurse", "tijuana"])]

URL = "http://127.0.0.1:11434"


def api(path: str, body: dict | None = None):
    req = urllib.request.Request(URL + path, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def unload_all() -> None:
    for m in api("/api/ps").get("models", []):
        api("/api/generate", {"model": m["name"], "keep_alive": 0})
    time.sleep(2)


def chat(agent: ConversationAgent, text: str):
    ans, ft, _ = mc.ask(agent, text, timeout=180)
    m = agent.metrics[-1] if agent.metrics else None
    return ans.strip(), ft, (m.tokens_per_s if m else None)


def run_model(model: str, base) -> dict:
    print(f"\n######## {model}", flush=True)
    unload_all()
    a = replace(base.assistant, model=model)
    t0 = time.perf_counter()
    api("/api/generate", {"model": model, "prompt": "", "keep_alive": a.keep_alive,
                          "options": {"num_ctx": a.num_ctx}})
    load_s = time.perf_counter() - t0
    ps = next((m for m in api("/api/ps")["models"] if m["name"] == model), {})
    size, vram = ps.get("size", 0), ps.get("size_vram", 0)
    split = f"{vram / size * 100:.0f}% GPU" if size else "?"
    print(f"load {load_s:.1f}s, {size / 1e9:.1f} GB in memory, {split}", flush=True)
    tmp = Path(tempfile.mkdtemp())
    res = {"model": model, "load_s": round(load_s, 1), "mem_gb": round(size / 1e9, 1), "gpu_share": split,
           "prompts": [], "multi": None}
    # single prompts: fresh context each, no memory
    fts, tps = [], []
    for pid, prompt, good in PROMPTS:
        agent = ConversationAgent(a, AgentCallbacks(), metrics_path=tmp / "m.jsonl")
        ans, ft, tp = chat(agent, prompt)
        agent.close()
        fts.append(ft or 0)
        tps.append(tp or 0)
        res["prompts"].append({"id": pid, "prompt": prompt, "good": good, "answer": ans,
                               "first_token_ms": ft and round(ft)})
        print(f"[{pid}] {ft and round(ft)} ms: {ans[:160]!r}", flush=True)
    agent = ConversationAgent(a, AgentCallbacks(), metrics_path=tmp / "m.jsonl")
    for text, expect in MULTI:
        ans, ft, tp = chat(agent, text)
        if expect:
            res["multi"] = {"answer": ans, "ok": all(e in mc.norm(ans) for e in expect)}
            print(f"[multi] {res['multi']}", flush=True)
    agent.close()
    # long memory: summaries by this model, then recall + honesty
    ms = base.memory
    store = mc.build_db(tmp / "memory.db")
    t1 = time.perf_counter()
    summ = Summarizer(store, a, ms)
    n = 0
    while summ.run_once():
        n += 1
    sum_s = time.perf_counter() - t1
    agent = ConversationAgent(a, AgentCallbacks(), memory=store, memory_settings=ms, metrics_path=tmp / "m.jsonl")
    recall_ok, mem_ft = 0, []
    for _, q, expect in mc.PLANTED:
        ans, ft, _ = chat(agent, q)
        recall_ok += any(e in mc.norm(ans) for e in expect)
        mem_ft.append(ft or 0)
    honest = []
    for q in ("Did we ever talk about my dentist appointment?", "What did I tell you about my cat?"):
        ans, ft, _ = chat(agent, q)
        honest.append(ans)
    agent.close()
    store.close()
    res.update(
        first_token_ms_median=round(statistics.median(fts)), tokens_per_s=round(statistics.median(tps), 1),
        summaries=n, summary_s=round(sum_s, 1), facts=len(mc.MemoryStore(tmp / "memory.db").facts()),
        recall=f"{recall_ok}/{len(mc.PLANTED)}", memory_first_token_ms=sorted(round(x) for x in mem_ft),
        honesty_answers=honest)
    print(f"median first token {res['first_token_ms_median']} ms, {res['tokens_per_s']} tok/s, "
          f"recall {res['recall']}, summaries {n} in {sum_s:.0f}s", flush=True)
    print("honesty:", [h[:120] for h in honest], flush=True)
    return res


def write_report(results: list[dict], host: str) -> Path:
    out = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"models-{host}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [f"# Conversation model comparison ({host})", "",
             "| Model | Memory | GPU | First token (median) | Speed | Recall | Multi-turn |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['model']} | {r['mem_gb']} GB | {r['gpu_share']} | {r['first_token_ms_median']} ms | "
                     f"{r['tokens_per_s']} tok/s | {r['recall']} | {'yes' if r['multi'] and r['multi']['ok'] else 'no'} |")
    for pid, prompt, good in PROMPTS:
        lines += ["", f"## {pid}: {prompt}", f"*Good answer: {good}*", ""]
        for r in results:
            ans = next(p["answer"] for p in r["prompts"] if p["id"] == pid)
            lines.append(f"- **{r['model']}**: {ans}")
    lines += ["", "## Honesty (things never discussed)", ""]
    for r in results:
        lines.append(f"- **{r['model']}**: " + " / ".join(r["honesty_answers"]))
    p = out / f"models-{host}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def main() -> None:
    models = sys.argv[1:]
    base = SettingsStore(data_dir() / "settings.yaml").load()
    print(f"persona starts: {base.assistant.persona[:80]!r}; num_ctx {base.assistant.num_ctx}")
    results = [run_model(m, base) for m in models]
    host = socket.gethostname()
    print("\nreport:", write_report(results, host))
    unload_all()
    api("/api/generate", {"model": base.assistant.model, "prompt": "", "keep_alive": base.assistant.keep_alive})


if __name__ == "__main__":
    main()
