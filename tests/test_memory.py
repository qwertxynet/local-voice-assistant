"""Phase 4: SQLite memory, summaries, retrieval, recovery, and a simulated 8-hour session."""
import json
import random
import re
import time

import pytest

from fake_ollama import FakeOllama
from voice_assistant.config import AssistantSettings, MemorySettings
from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent
from voice_assistant.memory.context import build
from voice_assistant.memory.store import MemoryStore, fts_query
from voice_assistant.memory.summarizer import Summarizer, format_chunk


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "memory.db")
    s.start_session()
    yield s
    s.close()


def test_turns_search_and_heard(store):
    a = store.add_turn("user", "My sister Layla has her birthday on March 3rd.")
    b = store.add_turn("assistant", "Nice, March 3rd it is. Want a reminder a week before?")
    store.add_turn("user", "What should I cook tonight?")
    hits = store.search("when is Layla's birthday")
    assert hits and hits[0].id == a
    store.set_heard(b, "Nice, March 3rd")
    assert store.get_turn(b).effective == "Nice, March 3rd [cut off]"
    assert store.get_turn(b).content.startswith("Nice, March 3rd it is.")   # original kept
    assert [t.id for t in store.recent_turns(10_000)] == [a, b, a + 2]
    assert len(store.recent_turns(60)) == 1                                 # budget respected
    assert fts_query("did we talk about the") is None                       # only filler words


def test_unheard_reply_kept_in_transcript_but_not_context(store):
    store.add_turn("user", "hi")
    r = store.add_turn("assistant", "Hello there, long greeting...")
    store.set_heard(r, "")
    assert store.get_turn(r).content == "Hello there, long greeting..."
    assert [t.role for t in store.recent_turns(10_000)] == ["user"]


def test_summary_chunking_and_topics(store):
    for i in range(30):
        store.add_turn("user" if i % 2 == 0 else "assistant", f"turn {i} " + "words " * 30)
    chunk = store.unsummarized_chunk(keep_recent_chars=1500, chunk_chars=1200)
    assert chunk and sum(len(t.effective) for t in chunk) >= 1200
    recent_ids = {t.id for t in store.recent_turns(1500)}
    assert not recent_ids & {t.id for t in chunk}             # never summarize the verbatim window
    store.add_summary(chunk, "The user listed turns.", "Counting turns")
    nxt = store.unsummarized_chunk(1500, 1200)
    assert nxt and nxt[0].id > chunk[-1].id
    store.add_summary(nxt, "More turns.", "counting turns")   # same topic, other case: extends it
    assert len(store.topics()) == 1


def test_facts_dedupe_edit_delete(store):
    t = store.add_turn("user", "I prefer tea over coffee.")
    fid = store.add_fact("preference", "The user prefers tea over coffee", t)
    assert store.add_fact("preference", "The user prefers tea over coffee.", t) is None   # duplicate
    store.update_fact(fid, "The user prefers green tea.")
    assert store.facts()[0]["text"] == "The user prefers green tea." and store.facts()[0]["origin"] == "user"
    store.delete_turn(t)                                       # forgetting a turn removes facts from it
    assert store.facts() == [] and store.get_turn(t) is None


def test_delete_turn_invalidates_its_summary(store):
    ids = [store.add_turn("user", f"line {i} " + "x " * 50) for i in range(10)]
    turns = [store.get_turn(i) for i in ids[:5]]
    store.add_summary(turns, "Summary of lines.", "Lines")
    store.delete_turn(ids[2])
    assert store.summaries() == []
    assert ids[0] in {t.id for t in store.unsummarized_chunk(0, 100)}   # re-summarized later


def test_forget_all_and_export(store, tmp_path):
    a = store.add_turn("user", "Remember the dentist on Friday.")
    r = store.add_turn("assistant", "Got it, dentist on Friday at ten.")
    store.set_heard(r, "Got it, dentist")
    out = tmp_path / "t.md"
    assert store.export_markdown(out) == 2
    md = out.read_text(encoding="utf-8")
    assert "Remember the dentist on Friday." in md and "~~on Friday at ten.~~ *(cut off)*" in md and f'id="t{a}"' in md
    store.forget_all()
    assert store.stats()["turns"] == 0 and store.search("dentist") == []


def test_task_memory_is_separate(store):
    store.upsert_task("t1", "Build the client homepage", "running")
    store.add_task_event("t1", "milestone", "Tests 3/5 passing")
    store.upsert_task("t2", "Old task", "done")
    assert [t["id"] for t in store.active_tasks()] == ["t1"]
    assert store.turn_count() == 0                              # not mixed into the transcript
    ctx = build(store, "persona", [{"role": "user", "content": "how's the site going?"}],
                "how's the site going?", MemorySettings(), None)
    assert "Build the client homepage [running]. Latest: Tests 3/5 passing" in ctx.messages[0]["content"]


def test_context_layout_and_recall(store):
    early = store.add_turn("user", "The client is called Brightline and the deadline is Friday the 19th.")
    store.add_turn("assistant", "Brightline, Friday the 19th. Noted.")
    store.add_fact("fact", "The user's client is Brightline; deadline Friday the 19th.", early)
    for i in range(20):
        store.add_turn("user", f"unrelated chatter number {i} about lunch and weather")
    recent = [{"role": "user", "content": "When is the Brightline deadline again?"}]
    cur = store.add_turn("user", recent[0]["content"])
    ctx = build(store, "PERSONA", recent, recent[0]["content"], MemorySettings(), oldest_recent_id=cur)
    sysmsg, last = ctx.messages[0]["content"], ctx.messages[-1]["content"]
    assert sysmsg.startswith("PERSONA") and "Brightline" in sysmsg              # stable facts
    assert ctx.recalled and ctx.recalled[0].turn_id == early                    # evidence for the UI
    assert "Friday the 19th" in last and last.startswith("When is the Brightline deadline again?")
    assert re.search(r"\[\w{3} \d\d \w{3} \d{4}, \d\d:\d\d\] The user said", last)   # dated citation
    # the volatile part (time, recall) is only in the last message, so the prefix stays cacheable
    assert "Current time" not in sysmsg


def test_no_match_memory_question_gets_explicit_dont_invent_note(store):
    store.add_turn("user", "I like hiking on weekends.")
    msg = "Did we ever talk about my dentist appointment?"
    ctx = build(store, "P", [{"role": "user", "content": msg}], msg, MemorySettings(), None)
    assert "no record of this" in ctx.messages[-1]["content"] and "Do not make anything up" in ctx.messages[-1]["content"]
    plain = "What's a good pasta recipe?"
    ctx = build(store, "P", [{"role": "user", "content": plain}], plain, MemorySettings(), None)
    assert "no record" not in ctx.messages[-1]["content"]               # not for ordinary messages


def test_verbatim_window_moves_in_jumps_so_prompt_prefix_is_cacheable(tmp_path):
    store = MemoryStore(tmp_path / "m.db"); store.start_session()
    ms = MemorySettings(verbatim_chars=2000)
    agent = ConversationAgent(AssistantSettings(ollama_url="http://127.0.0.1:9"), AgentCallbacks(),
                              memory=store, memory_settings=ms, metrics_path=tmp_path / "m.jsonl")
    from voice_assistant.llm.conversation import Turn
    prev, jumps, stable = None, 0, 0
    try:
        for i in range(60):
            agent._add_user(f"message number {i} " + "blah " * 15)
            msgs = agent.build_messages()
            assert sum(len(m["content"]) for m in msgs[1:-1]) <= ms.verbatim_chars
            if prev is not None:
                if msgs[1]["content"] == prev[1]["content"]:
                    stable += 1
                else:
                    jumps += 1
            prev = msgs
            agent.history.append(Turn("assistant", f"reply {i} " + "yada " * 15))
        assert stable >= 2 * jumps         # the window start only moves every few messages
    finally:
        agent.close(); store.close()


# -- summarizer -----------------------------------------------------------------------
def test_summarizer_writes_summary_facts_topic_via_ollama(store):
    for i in range(6):
        store.add_turn("user", "My dog is called Biscuit and he is three. " * 3)
        store.add_turn("assistant", "Biscuit sounds great. " * 5)
    for i in range(4):
        store.add_turn("user", "recent stuff " * 10)

    def reply(body):
        assert body.get("format", {}).get("required") == ["summary", "topic", "facts"]
        first = int(re.search(r"\[(\d+)\]", body["messages"][1]["content"]).group(1))
        return json.dumps({"summary": "The user talked about their dog Biscuit, who is three.",
                           "topic": "Dog Biscuit",
                           "facts": [{"kind": "fact", "text": "The user's dog is Biscuit, aged three.", "turn": first},
                                     {"kind": "fact", "text": "Invented", "turn": 99999}]})

    with FakeOllama(reply, token_delay=0.0, models=("m:4b",)) as fake:
        ms = MemorySettings(verbatim_chars=400, summarize_chunk_chars=600)
        summ = Summarizer(store, AssistantSettings(ollama_url=fake.url, model="m:4b"), ms)
        assert summ.run_once()
    assert store.summaries()[0]["topic"] == "Dog Biscuit"
    facts = store.facts()
    assert facts[0]["text"] == "The user's dog is Biscuit, aged three." and facts[0]["source_turn"] is not None
    assert facts[1]["source_turn"] is None                     # bad turn reference not trusted


def test_summarizer_cancelled_when_user_becomes_busy(store):
    for i in range(20):
        store.add_turn("user", "talk " * 40)
    busy = {"v": False}
    with FakeOllama(json.dumps({"summary": "s", "topic": "t", "facts": []}), token_delay=0.05,
                    models=("m:4b",)) as fake:
        summ = Summarizer(store, AssistantSettings(ollama_url=fake.url, model="m:4b"),
                          MemorySettings(verbatim_chars=200, summarize_chunk_chars=300), is_busy=lambda: busy["v"])
        import threading
        threading.Timer(0.08, lambda: busy.update(v=True)).start()
        t0 = time.perf_counter()
        assert not summ.run_once()
        assert time.perf_counter() - t0 < 1.0 and store.summaries() == []


# -- agent integration -------------------------------------------------------------------
def test_agent_persists_and_recovers_after_restart(tmp_path):
    db = tmp_path / "memory.db"
    recalls = []
    with FakeOllama(lambda b: "Okay.", token_delay=0.0, models=("m:4b",)) as fake:
        a = AssistantSettings(ollama_url=fake.url, model="m:4b")
        store = MemoryStore(db); store.start_session()
        agent = ConversationAgent(a, AgentCallbacks(), memory=store, memory_settings=MemorySettings(),
                                  metrics_path=tmp_path / "m.jsonl")
        done = []
        agent.cb = AgentCallbacks(on_reply_done=lambda rid, t, m: done.append(rid))
        agent.submit("My locker code is 4417.", speech_end=time.perf_counter())
        assert _wait(lambda: done)
        agent.close(); store.close()

        store2 = MemoryStore(db); store2.start_session()
        agent2 = ConversationAgent(a, AgentCallbacks(on_recall=lambda rid, r: recalls.append(r)),
                                   memory=store2, memory_settings=MemorySettings(verbatim_chars=40),
                                   metrics_path=tmp_path / "m.jsonl")
        assert [t.content for t in agent2.history][-1] == "Okay."         # restored after restart
        assert store2.get_turn(1).source == "voice"
        agent2.history.clear()                                           # force retrieval path
        msgs = None
        agent2._add_user("what's my locker code?")
        msgs = agent2.build_messages()
        assert "4417" in msgs[-1]["content"] and agent2._last_recall[0].turn_id == 1
        agent2.close(); store2.close()


def _wait(cond, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


# -- 8-hour simulation ----------------------------------------------------------------------
TOPICS = ["client homepage", "weekend plans", "car repair", "cooking dinner", "ADHD routines", "gym schedule",
          "budget review", "family birthday", "laptop setup", "music practice", "job search", "garden"]
PLANTED = [  # (hour, user line, question asked at the end, expected answer words)
    (0.4, "Remember this: my sister Layla's birthday is March 3rd.", "When is Layla's birthday?", "march 3rd"),
    (1.7, "The mechanic quoted 640 dollars for the brakes at Pep Boys.", "How much was the brake quote?", "640"),
    (3.2, "I decided to use Next.js for the Brightline site, not Hugo.", "Which framework did I pick for Brightline?", "next.js"),
    (6.9, "My gym buddy is Omar and we train Tuesdays at 7.", "Who is my gym buddy?", "omar"),
]


class FakeSummaryClient:
    """Deterministic stand-in for the LLM: summary = gist of user lines, facts = planted lines."""

    def chat_json(self, model, messages, schema, **kw):
        lines = messages[1]["content"].splitlines()
        user = [l for l in lines if " User: " in l]
        facts = []
        for l in user:
            if any(p[1] in l for p in PLANTED):
                turn = int(l[1:l.index("]")])
                facts.append({"kind": "fact", "text": l.split(" User: ", 1)[1], "turn": turn})
        topic = re.search(r"about (.+?)\.", user[0]).group(1) if user and "about" in user[0] else "misc"
        return {"summary": f"The user talked about {topic}. " + " ".join(f["text"] for f in facts),
                "topic": topic, "facts": facts}


def test_eight_hour_session_stays_bounded_and_recalls(tmp_path):
    rnd = random.Random(7)
    db = tmp_path / "memory.db"
    store = MemoryStore(db); store.start_session()
    ms = MemorySettings()
    summ = Summarizer(store, AssistantSettings(), ms, client=FakeSummaryClient())
    t0 = time.time() - 8 * 3600
    planted = {round(h * 180): line for h, line, _, _ in PLANTED}   # 180 exchanges/hour (one per 20 s)
    n_ex = 8 * 180
    t_insert = 0.0
    for i in range(n_ex):
        ts = t0 + i * 20
        topic = TOPICS[(i // 120) % len(TOPICS)]          # topic change every 40 minutes
        user = planted.get(i) or f"Let's keep going about {topic}. " + " ".join(
            rnd.choice(["so", "then", "maybe", "next", "the", "plan", "step", "idea"]) for _ in range(rnd.randint(4, 14)))
        a = time.perf_counter()
        store.add_turn("user", user, ts=ts)
        rid = store.add_turn("assistant", f"Sure, on {topic}: " + "word " * rnd.randint(8, 40), ts=ts + 3)
        if i % 37 == 0:
            store.set_heard(rid, f"Sure, on {topic}:")      # interruptions
        t_insert += time.perf_counter() - a
        if i % 150 == 0:
            store.upsert_task("hermes-1", "Build Brightline homepage", "running")
            store.add_task_event("hermes-1", "milestone", f"step {i // 150} done")
        if i % 20 == 0:
            while summ.run_once():
                pass
        if i == n_ex // 2:                                  # restart in the middle
            store.close()
            store = MemoryStore(db); store.start_session()
            summ.store = store
    while summ.run_once():
        pass

    st = store.stats()
    assert st["turns"] == 2 * n_ex
    assert st["summaries"] > 50 and st["facts"] >= len(PLANTED) and st["topics"] >= len(TOPICS)
    assert t_insert / (2 * n_ex) < 0.01                     # appending stays cheap

    agent = ConversationAgent(AssistantSettings(ollama_url="http://127.0.0.1:9"), AgentCallbacks(),
                              memory=store, memory_settings=ms, metrics_path=tmp_path / "m.jsonl")
    try:
        sizes, times = [], []
        for _, line, question, answer in PLANTED:
            agent._add_user(question)
            a = time.perf_counter()
            msgs = agent.build_messages()
            times.append(time.perf_counter() - a)
            prompt = "\n".join(m["content"] for m in msgs)
            sizes.append(len(prompt))
            assert answer in prompt.lower(), f"{question!r} not answerable from the prompt"
            agent.history.append(type(agent.history[0])("assistant", "Here you go."))
        # the prompt never grows with the session: bounded by the memory + verbatim budgets
        assert max(sizes) < len(AssistantSettings().persona) + ms.verbatim_chars + ms.memory_chars + 2500
        assert max(times) < 0.25
        assert "Build Brightline homepage [running]" in msgs[0]["content"]
        print(f"\n8h sim: {st}, insert {t_insert / (2 * n_ex) * 1000:.2f} ms/turn, "
              f"prompt chars {min(sizes)}-{max(sizes)}, build {max(times) * 1000:.1f} ms max")
    finally:
        agent.close(); store.close()
