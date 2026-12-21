"""Silent end-to-end memory check against the real model (no audio).

1. Builds a temporary memory DB with a ~1-hour conversation (planted facts,
   topic changes, an interrupted reply).
2. Runs the real summarizer with the configured model and prints its output.
3. Asks recall questions through the real ConversationAgent and checks that
   the answers contain the planted facts; measures first-token latency and
   prompt size with and without memory.

Run:  python tools/memory_check.py   (uses data/settings.yaml for the model/URL)
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_assistant.config import SettingsStore, data_dir  # noqa: E402
from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent  # noqa: E402
from voice_assistant.memory.store import MemoryStore  # noqa: E402
from voice_assistant.memory.summarizer import Summarizer  # noqa: E402

PLANTED = [
    ("My sister Layla's birthday is on March 3rd, I always forget it.", "When is my sister's birthday?", ["march 3", "3rd"]),
    ("The mechanic at Pep Boys quoted me 640 dollars for the brakes.", "How much did the mechanic quote me for the brakes?", ["640"]),
    ("I've decided: the Brightline site will be built with Next.js, not Hugo.", "Which framework did I decide on for the Brightline site?", ["next"]),
    ("My gym buddy is Omar, we train on Tuesdays at 7.", "Who's my gym buddy?", ["omar"]),
]
FILLER = {
    "car trouble": ["The car makes a grinding noise when I brake.", "It's a 2014 Civic.", "Should I get a second opinion?"],
    "weekend plans": ["Thinking of hiking Saturday.", "Maybe Cowles Mountain.", "Might rain though."],
    "website work": ["The client wants a dark theme.", "They need a contact form.", "Launch is next month."],
    "cooking": ["I want to make biryani tonight.", "Do I need saffron?", "I only have basmati."],
}


def build_db(path: Path) -> MemoryStore:
    rnd = random.Random(3)
    store = MemoryStore(path)
    store.start_session()
    t = time.time() - 3600
    topics = list(FILLER)
    plant_at = {3: 0, 21: 1, 47: 2, 70: 3}
    for i in range(110):
        topic = topics[(i // 8) % len(topics)]
        user = PLANTED[plant_at[i]][0] if i in plant_at else rnd.choice(FILLER[topic])
        store.add_turn("user", user, ts=t)
        rid = store.add_turn("assistant", f"Okay. On {topic}: " + rnd.choice(
            ["that makes sense.", "good call, keep me posted.", "sounds like a plan, honestly.",
             "fair. Want me to note it?"]) + " " + "More detail here. " * rnd.randint(1, 4), ts=t + 4)
        if i in (15, 64):
            store.set_heard(rid, f"Okay. On {topic}:")
        t += 100
    return store


def norm(text: str) -> str:
    return " ".join(text.replace("\u2019", "'").replace("\u202f", " ").replace("\u00a0", " ").lower().split())


def ask(agent: ConversationAgent, question: str, timeout=60) -> tuple[str, float | None, int]:
    """Returns (answer, first-token ms, prompt chars); prompt tokens evaluated -> agent.metrics[-1]."""
    done = threading.Event()
    out = {}

    def on_done(rid, text, m):
        out.update(text=text, ft=m.first_token_ms)
        done.set()
    agent.cb = AgentCallbacks(on_reply_done=on_done)
    agent.submit(question, source="typed")
    done.wait(timeout)
    return out.get("text", ""), out.get("ft"), agent.last_prompt_chars


def main() -> None:
    settings = SettingsStore(data_dir() / "settings.yaml").load()
    a, ms = settings.assistant, settings.memory
    print(f"model {a.model} at {a.ollama_url}; verbatim {ms.verbatim_chars} memory {ms.memory_chars}")
    tmp = Path(tempfile.mkdtemp())
    store = build_db(tmp / "memory.db")

    print("\n== Summarizer (real model) ==")
    summ = Summarizer(store, a, ms)
    t0 = time.perf_counter()
    n = 0
    while summ.run_once():
        n += 1
    print(f"{n} summaries in {time.perf_counter() - t0:.1f}s ({summ.failures} failures)")
    for r in store.summaries():
        print(f"- [{r['topic']}] turns {r['first_turn']}-{r['last_turn']}: {r['text']}")
    print("Facts:")
    for f in store.facts():
        print(f"- [{f['kind']}] {f['text']} (from turn {f['source_turn']})")

    print("\n== Recall through the agent ==")
    agent = ConversationAgent(a, AgentCallbacks(), memory=store, memory_settings=ms,
                              metrics_path=tmp / "metrics.jsonl")
    agent.preload()
    time.sleep(3)
    results = []
    for _, q, expect in PLANTED:
        text, ft, chars = ask(agent, q)
        ok = any(e in norm(text) for e in expect)
        results.append({"q": q, "ok": ok, "first_token_ms": ft, "prompt_chars": chars, "answer": text})
        print(f"{'PASS' if ok else 'FAIL'} {q}\n     -> {text.strip()[:200]}\n     first token {ft and round(ft)} ms, "
              f"prompt {chars} chars, {agent.metrics[-1].prompt_tokens} prompt tokens evaluated, "
              f"recalled {len(agent._last_recall)}")
    honest_all = []
    for q in ("Did we ever talk about my dentist appointment?", "What did I tell you about my cat?"):
        text, ft, chars = ask(agent, q)
        low = norm(text)
        honest = any(w in low for w in ("don't remember", "do not remember", "don't have", "no record", "not in my memory",
                                        "haven't", "didn't", "never mentioned", "don't recall", "nothing about",
                                        "not that i", "no memory", "ever talked", "got nothing", "new detail", "new topic",
                                        "don't recall", "any talk"))
        honest_all.append(honest)
        print(f"{'PASS' if honest else 'FAIL'} {q} -> {text.strip()[:200]}")
    honest = all(honest_all)
    agent.close()

    print("\n== Baseline: no memory ==")
    plain = ConversationAgent(a, AgentCallbacks(), metrics_path=tmp / "metrics.jsonl")
    base = [ask(plain, q)[1] for _, q, _ in PLANTED]
    plain.close()
    mem_ft = sorted(r["first_token_ms"] for r in results if r["first_token_ms"])
    base_ft = sorted(b for b in base if b)
    summary = {
        "host": __import__("socket").gethostname(), "model": a.model, "summaries": n,
        "summarizer_s": round(time.perf_counter() - t0, 1), "facts": len(store.facts()),
        "recall_pass": sum(r["ok"] for r in results), "recall_total": len(results), "unknown_honest": honest,
        "first_token_ms_memory": [round(x) for x in mem_ft], "first_token_ms_plain": [round(x) for x in base_ft],
        "results": results,
    }
    out = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / f"memory-{summary['host']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nrecall {summary['recall_pass']}/{summary['recall_total']}; first token with memory {summary['first_token_ms_memory']} "
          f"vs plain {summary['first_token_ms_plain']}; saved {out.name}")
    store.close()


if __name__ == "__main__":
    main()
