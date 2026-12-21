"""Phase 5: Hermes worker client, task coordinator, tool desk, conversation tool loop."""
import time

import pytest

from fake_hermes import FakeHermes
from fake_ollama import FakeOllama
from voice_assistant.config import AssistantSettings
from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent
from voice_assistant.memory.store import MemoryStore
from voice_assistant.tasks.coordinator import Brief, TaskCoordinator
from voice_assistant.tasks.desk import ToolDesk, live_status, says_yes
from voice_assistant.tasks.tools import TOOL_RULES, TOOLS
from voice_assistant.tasks.worker import HermesWorker, parse_sse

KEY = "test-key-" + "x" * 24


def wait(cond, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def brief(request, context=""):
    return Brief(title=request[:30], objective=request, acceptance_tests=["it works"], plan_summary="Build it, test it.")


def homepage_script(run):
    """A realistic run: tools, an interim note, an approval, then completion."""
    yield {"event": "message.delta", "delta": "Let me write the homepage first."}
    yield {"event": "tool.started", "tool": "write_file", "preview": "site/index.html"}
    yield {"event": "tool.completed", "tool": "write_file", "duration": 0.4, "error": False, "preview": "bytes_written 812"}
    yield {"event": "message.interim", "text": "Homepage done; starting the contact form."}
    yield {"event": "tool.started", "tool": "terminal", "preview": "npm test"}
    yield {"event": "tool.completed", "tool": "terminal", "duration": 3.2, "error": True, "preview": "1 failing"}
    yield {"event": "approval.request", "command": "rm -rf build", "description": "delete the build folder",
           "choices": ["once", "session", "deny"], "request_id": "req1"}
    while not run.approvals and not run.stop_requested:
        time.sleep(0.02)
    if run.stop_requested:
        yield {"event": "run.cancelled", "interrupted": True}
        return
    yield {"event": "approval.responded", "choice": run.approvals[0]["choice"]}
    yield {"event": "message.delta", "delta": "Built the homepage and contact form. "}
    yield {"event": "message.delta", "delta": "All 4 tests pass."}
    yield {"event": "run.completed", "completed": True}


def test_parse_sse_matches_hermes_wire_format():
    frames = [b": open\n", b"\n", b"id: 0\n", b'data: {"event": "run.queued", "seq": 0}\n', b"\n",
              b": keepalive\n", b"\n", b"id: 1\n", b'data: {"event": "run.completed", "seq": 1}\n', b"\n"]
    assert [e["event"] for e in parse_sse(frames)] == ["run.queued", "run.completed"]


def test_worker_auth_and_health():
    with FakeHermes(key=KEY) as fh:
        assert HermesWorker(fh.url, KEY).health()[0]
        from voice_assistant.tasks.worker import WorkerError
        with pytest.raises(WorkerError, match="401"):
            HermesWorker(fh.url, "wrong-key-xxxxxxxxxxxxxxxx").start("x", "y", lambda e: None)


def test_full_task_lifecycle_with_real_events_and_approval(tmp_path):
    store = MemoryStore(tmp_path / "m.db"); store.start_session()
    announced = []
    with FakeHermes(key=KEY, script=homepage_script) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief, store=store,
                            announce=lambda t, text, imp: announced.append((imp, text)))
        t = c.delegate("Build my bakery homepage with a contact form", major=False)
        assert wait(lambda: t.state == "waiting_approval")
        assert t.tool_calls == 2 and t.tool_errors == 1
        assert any("Homepage done" in e.text for e in t.events)
        status = c.status_text()
        assert "waiting for the user's permission" in status and "delete the build folder" in status
        assert "%" not in status.split("(")[0]                       # no invented percentages
        run = fh.runs[t.run_id]
        assert run.instructions and "Never claim something works" in run.instructions
        assert "Acceptance tests" in run.input
        task, msg = c.answer_approval(None, True)
        assert run.approvals == [{"request_id": "prompt_1", "execution_generation": 1, "choice": "once"}]
        assert wait(lambda: t.state == "completed"), f"state={t.state}, events={[e.text for e in t.events]}"
        assert t.final_text == "Built the homepage and contact form. All 4 tests pass."
        assert any(e.kind == "narration" and "homepage first" in e.text for e in t.events)
    imps = [i for i, _ in announced]
    assert imps.count("high") == 2                                   # approval request + completion
    assert any("Homepage done" in text for imp, text in announced if imp == "normal")
    assert store.tasks()[0]["state"] == "completed"
    assert any("Asks permission" in e["text"] for e in store.task_events(t.id, 20))
    store.close()


def test_stop_is_honest_about_running_step():
    with FakeHermes(key=KEY, script=homepage_script, step_delay=0.05) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("homepage", major=False)
        assert wait(lambda: t.current.startswith("terminal"))
        task, msg = c.stop("homepage")
        assert "finishes first" in msg and t.state == "stopping"
        assert wait(lambda: t.state == "cancelled")


def test_major_task_waits_for_plan_approval_and_desk_requires_a_real_yes():
    with FakeHermes(key=KEY) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        desk = ToolDesk(c)
        out = desk("delegate_task", {"request": "a website for my band", "major": True}, "make me a band website")
        assert "Should Hermes go ahead?" in out and "plan for the big Hermes on the 3520" in out and not fh.runs
        out = desk("approve_plan", {"task": "band"}, "hmm what would it cost")    # the model jumped the gun
        assert "weren't a clear yes" in out and not fh.runs
        out = desk("approve_plan", {"task": "band"}, "yeah go ahead")
        assert "Approved by the user" in out
        assert wait(lambda: len(fh.runs) == 1)


def test_change_and_proposed_cancel():
    gate = {"go": False}

    def slow(run):
        yield {"event": "tool.started", "tool": "terminal", "preview": "build"}
        while not gate["go"]:
            time.sleep(0.02)
        yield {"event": "run.completed", "completed": True}

    with FakeHermes(key=KEY, script=slow) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("bakery site in green", major=False)
        assert wait(lambda: t.state == "running")
        _, msg = c.change("bakery", "make it blue")
        assert len(fh.runs[t.run_id].steers) == 1
        assert fh.runs[t.run_id].steers[0].startswith("INSTRUCTION i1: make it blue\n(Before anything else, reply with one line: ACK i1:")
        p = c.delegate("research mics", major=True)
        _, msg = c.stop("mics")
        assert p.state == "cancelled" and "had not started" in msg
        gate["go"] = True
        assert wait(lambda: t.state == "completed"), f"state={t.state}, events={[e.text for e in t.events]}"


def test_dropped_event_stream_reconnects_without_losing_events():
    with FakeHermes(key=KEY, script=homepage_script) as fh:
        fh.drop_stream_after = 2
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("homepage", major=False)
        assert wait(lambda: t.state == "waiting_approval", 8)
        assert t.tool_calls == 2                                     # nothing lost or doubled
        c.answer_approval(None, False)
        assert fh.runs[t.run_id].approvals[0]["choice"] == "deny"


def test_no_worker_fails_clearly():
    c = TaskCoordinator(None, brief)
    t = c.delegate("anything", major=False)
    assert t.state == "failed" and "No Hermes is connected on the 3520" in t.events[-1].text


def test_says_yes():
    assert says_yes("Yeah, go ahead") and says_yes("ok do it")
    assert not says_yes("no, don't") and not says_yes("what would it do?") and not says_yes("yes but wait")


# -- conversation tool loop -----------------------------------------------------------------
def test_agent_calls_tool_then_speaks_result(tmp_path):
    seen = []

    def reply(body):
        if body["messages"][-1]["role"] == "tool":
            seen.append(body["messages"][-1]["content"])
            return "Hermes is on it; this'll take a bit."
        assert body.get("tools") and body["messages"][0]["content"].endswith(TOOL_RULES.split("\n")[-1])
        return {"tool_calls": [{"function": {"name": "delegate_task",
                                             "arguments": {"request": "a script that renames photos", "major": False}}}]}

    with FakeHermes(key=KEY) as fh, FakeOllama(reply, token_delay=0.0, models=("m:4b",)) as fo:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        done, tools = [], []
        agent = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"),
                                  AgentCallbacks(on_reply_done=lambda rid, t, m: done.append(t),
                                                 on_tool=lambda rid, n, a, r: tools.append(n)),
                                  metrics_path=tmp_path / "m.jsonl", tools=TOOLS, tool_handler=ToolDesk(c),
                                  tool_rules=TOOL_RULES)
        agent.submit("write me a script that renames my photos by date", speech_end=time.perf_counter())
        assert wait(lambda: done)
        agent.close()
    # the start confirmation is said word for word (no second model call that could garble it)
    assert tools == ["delegate_task"] and seen == []
    assert done[0].startswith("Started ") and done[0].endswith("on the 3520 with the big Hermes. You can follow it in Tasks.")
    roles = [t.role for t in agent.history]
    assert roles == ["user", "assistant", "tool", "assistant"] and agent.history[1].tool_calls


def test_promise_without_tool_call_gets_one_silent_nudge(tmp_path):
    calls = {"n": 0}

    def reply(body):
        calls["n"] += 1
        last = body["messages"][-1]
        if last["role"] == "tool":
            return "Done, it's started."
        if last["content"].startswith("[Note, not said by the user: you said you would act"):
            return {"tool_calls": [{"function": {"name": "approve_plan", "arguments": {"task": "band"}}}]}
        return "Got it, I'll get Hermes started on that."

    with FakeHermes(key=KEY) as fh, FakeOllama(reply, token_delay=0.0, models=("m:4b",)) as fo:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        c.delegate("a band website", major=True)
        done = []
        agent = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"),
                                  AgentCallbacks(on_reply_done=lambda rid, t, m: done.append(t)),
                                  metrics_path=tmp_path / "m.jsonl", tools=TOOLS, tool_handler=ToolDesk(c),
                                  tool_rules=TOOL_RULES)
        agent.submit("yes go ahead with that plan", speech_end=time.perf_counter())
        assert wait(lambda: done)
        assert wait(lambda: len(fh.runs) == 1)
        agent.close()
    assert done[0] == "Got it, I'll get Hermes started on that. Done, it's started."


def test_announcement_is_spoken_when_idle_and_user_message_wins(tmp_path):
    with FakeOllama(lambda b: "Heads up: Hermes finished.", token_delay=0.0, models=("m:4b",)) as fo:
        done = []
        agent = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"),
                                  AgentCallbacks(on_reply_done=lambda rid, t, m: done.append(t)),
                                  metrics_path=tmp_path / "m.jsonl")
        assert agent.announce("Hermes finished 'homepage'.")
        assert wait(lambda: done)
        assert agent.history[0].content.startswith("[Background update")
        agent.close()


def test_status_question_gets_real_status_attached(tmp_path):
    from voice_assistant.tasks.desk import live_status
    gate = {"go": False}

    def slow(run):
        yield {"event": "tool.started", "tool": "terminal", "preview": "npm test"}
        while not gate["go"]:
            time.sleep(0.02)
        yield {"event": "run.completed", "completed": True}

    prompts = []

    def reply(body):
        prompts.append(body["messages"][-1]["content"])
        return "It's running the tests right now."

    with FakeHermes(key=KEY, script=slow) as fh, FakeOllama(reply, token_delay=0.0, models=("m:4b",)) as fo:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("bakery site", major=False)
        assert wait(lambda: t.current.startswith("terminal"))
        assert live_status(TaskCoordinator(None, brief), "how's it going?") .startswith("Hermes status (real): Hermes is NOT working")   # no task: says so
        done = []
        agent = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"),
                                  AgentCallbacks(on_reply_done=lambda rid, t, m: done.append(t)),
                                  metrics_path=tmp_path / "m.jsonl", live_note=lambda x: live_status(c, x))
        agent.submit("how's the bakery site coming along?", speech_end=time.perf_counter())
        assert wait(lambda: done)
        agent.close()
        gate["go"] = True
    assert "Live from Hermes" in prompts[0] and "npm test" in prompts[0]


# -- Phase 6: two laptops ------------------------------------------------------------------------
def test_health_checks_the_key_not_just_reachability():
    with FakeHermes(key=KEY) as fh:
        ok, msg = HermesWorker(fh.url, "wrong-key-xxxxxxxxxxxxxxxxxxxxx").health()
        assert not ok and "refused" in msg
        assert HermesWorker(fh.url, KEY).health()[0]
    ok, msg = HermesWorker("http://127.0.0.1:9", KEY).health()
    assert not ok and "Can't reach" in msg


def test_app_restart_reattaches_to_running_task(tmp_path):
    gate = {"go": False}

    def slow(run):
        yield {"event": "tool.started", "tool": "terminal", "preview": "npm test"}
        while not gate["go"]:
            time.sleep(0.02)
        yield {"event": "tool.completed", "tool": "terminal", "duration": 1.0, "error": False}
        yield {"event": "run.completed", "completed": True, "output": "All tests pass."}

    db = tmp_path / "m.db"
    with FakeHermes(key=KEY, script=slow) as fh:
        store = MemoryStore(db); store.start_session()
        c1 = TaskCoordinator(HermesWorker(fh.url, KEY), brief, store=store)
        t = c1.delegate("bakery site", major=False)
        assert wait(lambda: t.current.startswith("terminal"))
        c1.worker.close(); store.close()                     # the app quits mid-task

        store2 = MemoryStore(db); store2.start_session()     # ...and starts again
        rows = store2.resumable_tasks()
        assert [r["run_id"] for r in rows] == [t.run_id]
        c2 = TaskCoordinator(HermesWorker(fh.url, KEY), brief, store=store2)
        kept = c2.reattach(rows)
        assert kept == [t.id]
        assert store2.mark_stale_tasks(keep=tuple(kept)) == 0
        gate["go"] = True
        t2 = c2.tasks[t.id]
        assert wait(lambda: t2.state == "completed")
        assert t2.final_text == "All tests pass."
        assert store2.tasks()[0]["state"] == "completed"
        store2.close()


def test_restart_with_worker_offline_marks_task_unknown(tmp_path):
    store = MemoryStore(tmp_path / "m.db"); store.start_session()
    store.upsert_task("abc123", "bakery", "running", "bakery site", "run_gone")
    c = TaskCoordinator(HermesWorker("http://127.0.0.1:9", KEY), brief, store=store)
    kept = c.reattach(store.resumable_tasks())
    assert kept == [] and store.mark_stale_tasks(keep=()) == 1
    assert store.tasks()[0]["state"] == "unknown"
    store.close()


def test_old_database_gets_run_id_column(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE tasks(id TEXT PRIMARY KEY, title TEXT NOT NULL, state TEXT NOT NULL, "
                "created_at REAL NOT NULL, updated_at REAL NOT NULL, detail TEXT)")
    con.execute("INSERT INTO tasks VALUES ('t1','old','completed',1,1,NULL)")
    con.commit(); con.close()
    store = MemoryStore(db)
    store.upsert_task("t2", "new", "running", None, "run_1")
    assert {r["id"] for r in store.tasks()} == {"t1", "t2"}
    store.close()


def test_approval_in_legacy_gateway_mode():
    with FakeHermes(key=KEY, script=homepage_script, authority=False) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("homepage", major=False)
        assert wait(lambda: t.state == "waiting_approval")
        c.answer_approval(None, False)
        assert fh.runs[t.run_id].approvals == [{"choice": "deny", "request_id": "req1"}]


def test_task_leaves_waiting_state_when_hermes_moves_on():
    def timed_out(run):
        yield {"event": "approval.request", "description": "recursive delete", "choices": ["once", "deny"]}
        yield {"event": "tool.completed", "tool": "terminal", "duration": 300, "error": True, "preview": "approval timed out"}
        yield {"event": "tool.started", "tool": "terminal", "preview": "ls"}
        yield {"event": "run.completed", "completed": True, "output": "Couldn't delete: permission not given."}

    with FakeHermes(key=KEY, script=timed_out) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("cleanup", major=False)
        assert wait(lambda: t.state == "completed"), f"state={t.state}, events={[e.text for e in t.events]}"
        assert t.pending_approval is None
        assert any(e.text.startswith("terminal: ls") and e.kind == "operation" for e in t.events)


def test_deny_steers_hermes_and_flags_a_second_attempt():
    def sneaky(run):
        yield {"event": "approval.request", "description": "recursive delete", "choices": ["once", "deny"]}
        while not run.approvals:
            time.sleep(0.02)
        yield {"event": "tool.started", "tool": "terminal", "preview": "Remove-Item -Recurse delete-me"}
        yield {"event": "approval.request", "description": "PowerShell destructive delete (Remove-Item)",
               "choices": ["once", "deny"], "prompt_id": "prompt_2"}
        while len(run.approvals) < 2:
            time.sleep(0.02)
        yield {"event": "run.completed", "completed": True, "output": "Could not delete: refused."}

    with FakeHermes(key=KEY, script=sneaky) as fh:
        said = []
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief, announce=lambda t, text, imp: said.append(text))
        t = c.delegate("cleanup", major=False)
        assert wait(lambda: t.state == "waiting_approval")
        c.answer_approval(None, False)
        run = fh.runs[t.run_id]
        assert wait(lambda: run.steers) and "do not reach the same result another way" in run.steers[0]
        assert wait(lambda: t.pending_approval is not None and "Remove-Item" in t.pending_approval["summary"])
        assert "asking again after you refused: recursive delete" in t.pending_approval["summary"]
        assert any("asking again" in x for x in said)
        c.answer_approval(None, False)
        assert wait(lambda: t.state == "completed"), f"state={t.state}, events={[e.text for e in t.events]}"


# -- Phase 7: step notes and mailbox -------------------------------------------------------------
def stepping_script(gate):
    """Hermes-like run: a note before each step; mailbox questions (steer) are only read between
    steps, exactly as Hermes v1.0.5 delivers steer input after a tool batch."""
    def script(run):
        answered = set()

        def between_steps():
            for text in list(run.steers):
                if text.startswith("MAILBOX q") and text not in answered:
                    answered.add(text)
                    qid = text.split(":")[0].split("q")[1]
                    yield {"event": "message.delta", "delta": f"ANSWER q{qid}: The tests live in tests/test_site.py.\n"}

        yield {"event": "message.delta", "delta": "NOTE: Writing the homepage - because "}
        yield {"event": "message.delta", "delta": "nothing exists yet.\n"}
        yield {"event": "tool.started", "tool": "write_file", "preview": "site/index.html"}
        yield {"event": "tool.completed", "tool": "write_file", "duration": 0.1, "error": False}
        yield from between_steps()
        yield {"event": "message.delta", "delta": "NOTE: Running the tests - because the homepage is written.\n"}
        yield {"event": "tool.started", "tool": "terminal", "preview": "pytest"}
        while not gate["go"]:              # a long step: questions asked now must wait
            time.sleep(0.02)
        yield {"event": "tool.completed", "tool": "terminal", "duration": 9.0, "error": False}
        yield from between_steps()
        yield {"event": "message.delta", "delta": "NOTE: Writing the report - because all tests pass.\n"}
        yield {"event": "run.completed", "completed": True, "output": "Done. 3 tests pass."}
    return script


def test_step_notes_arrive_in_order_and_reach_the_chat_context(tmp_path):
    gate = {"go": False}
    with FakeHermes(key=KEY, script=stepping_script(gate)) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("bakery site", major=False)
        assert wait(lambda: len(t.notes) == 2 and t.current.startswith("terminal"))
        assert [n for _, n in t.notes] == ["Writing the homepage - because nothing exists yet.",
                                           "Running the tests - because the homepage is written."]
        assert t.notes[0][0] <= t.notes[1][0]                  # timestamped, in order
        b = c.briefing()
        assert "Writing the homepage" in b and "Running the tests" in b and "Doing right now: terminal: pytest" in b
        assert b.index("Writing the homepage") < b.index("Running the tests")
        assert "NOTE" not in "".join(t._text)                  # notes don't leak into the final report
        gate["go"] = True
        assert wait(lambda: t.state == "completed"), f"state={t.state}, events={[e.text for e in t.events]}"
        assert len(t.notes) == 3 and t.final_text == "Done. 3 tests pass."


def test_question_asked_mid_step_waits_for_the_step_then_is_answered(tmp_path):
    gate = {"go": False}
    said = []
    with FakeHermes(key=KEY, script=stepping_script(gate)) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief, announce=lambda t, text, imp: said.append((imp, text)))
        t = c.delegate("bakery site", major=False)
        assert wait(lambda: t.current.startswith("terminal"))      # mid-step
        _, msg = c.ask(None, "Where are the tests?")
        assert "mailbox" in msg and "current step ends" in msg
        _, msg2 = c.ask(None, "Which framework?")
        assert "behind 1 other" in msg2
        run = fh.runs[t.run_id]
        assert [x.split("\n")[0] for x in run.steers] == ["MAILBOX q1: Where are the tests?", "MAILBOX q2: Which framework?"]
        time.sleep(0.3)
        assert t.mailbox[0].answer is None                         # nothing interrupts the step
        assert "not answered yet" in c.briefing()
        gate["go"] = True
        assert wait(lambda: t.mailbox[0].answer is not None and t.mailbox[1].answer is not None)
        done_at = next(e.ts for e in t.events if e.text.startswith("terminal done"))
        assert t.mailbox[0].answered >= done_at                    # answered after the step ended
        assert t.mailbox[0].answer == "The tests live in tests/test_site.py."
        assert any(imp == "high" and "Where are the tests?" in text and "tests/test_site.py" in text
                   for imp, text in said)                          # read to the user


def test_no_notes_yet_means_warming_up():
    def slow_start(run):
        while not run.stop_requested:
            time.sleep(0.02)
        yield {"event": "run.cancelled"}

    with FakeHermes(key=KEY, script=slow_start) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("bakery site", major=False)
        assert wait(lambda: t.run_id)
        b = c.briefing()
        assert "No step notes yet" in b and "warming up" in b and "nothing to report yet" in b
        c.stop(None)
        assert wait(lambda: t.state == "cancelled")


def test_ask_with_no_task_running():
    c = TaskCoordinator(None, brief)
    task, msg = c.ask(None, "what file did it make?")
    assert task is None and "nobody to ask" in msg


def test_ask_hermes_tool_end_to_end_through_the_chat_model(tmp_path):
    gate = {"go": False}
    seen = []

    def reply(body):
        last = body["messages"][-1]
        if last["role"] == "tool":
            seen.append(last["content"])
            return "Good question, I'm asking the big model."
        if last["content"].startswith("[Background update"):
            return "The big model says the tests live in tests/test_site.py."
        seen.append(last["content"])
        return {"tool_calls": [{"function": {"name": "ask_hermes", "arguments": {"question": "where are the tests?"}}}]}

    with FakeHermes(key=KEY, script=stepping_script(gate)) as fh, FakeOllama(reply, token_delay=0.0, models=("m:4b",)) as fo:
        holder = {}
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief,
                            announce=lambda t, text, imp: holder["agent"].announce(text))
        done = []
        holder["agent"] = agent = ConversationAgent(
            AssistantSettings(ollama_url=fo.url, model="m:4b"),
            AgentCallbacks(on_reply_done=lambda rid, t, m: done.append(t)), metrics_path=tmp_path / "m.jsonl",
            tools=TOOLS, tool_handler=ToolDesk(c), tool_rules=TOOL_RULES, live_note=lambda x: live_status(c, x))
        t = c.delegate("bakery site", major=False)
        assert wait(lambda: t.current.startswith("terminal"))
        agent.submit("where are the tests?", speech_end=time.perf_counter())
        assert wait(lambda: done)
        assert "Live from Hermes" in seen[0] and "Running the tests" in seen[0]   # notes were in context
        assert "mailbox" in seen[1]
        assert done[0] == "Good question, I'm asking the big model."
        gate["go"] = True
        assert wait(lambda: len(done) == 2, 8)
        assert "tests/test_site.py" in done[1]
        agent.close()


def test_unbacked_ask_promise_is_kept_by_the_app(tmp_path):
    def reply(body):
        return "Good question, I'm asking the big model."     # never calls ask_hermes, even after the nudge

    def running(run):
        while not run.stop_requested:
            time.sleep(0.02)
        yield {"event": "run.cancelled"}

    with FakeHermes(key=KEY, script=running) as fh, FakeOllama(reply, token_delay=0.0, models=("m:4b",)) as fo:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        t = c.delegate("bakery site", major=False)
        assert wait(lambda: t.state == "running" or t.run_id)
        desk = ToolDesk(c)
        done = []
        agent = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"),
                                  AgentCallbacks(on_reply_done=lambda rid, x, m: done.append(x)),
                                  metrics_path=tmp_path / "m.jsonl", tools=TOOLS, tool_handler=desk,
                                  tool_rules=TOOL_RULES, promise_hook=desk.kept_promise)
        agent.submit("what's the file called?", speech_end=time.perf_counter())
        assert wait(lambda: done)
        assert [q.text for q in t.mailbox] == ["what's the file called?"]
        assert wait(lambda: any(x.startswith("MAILBOX q1: what's the file called?") for x in fh.runs[t.run_id].steers))
        agent.close()
        c.stop(None)


def test_model_connection_failure_says_what_to_check():
    def no_model(run):
        yield {"event": "run.failed", "error": "Connection error."}

    with FakeHermes(key=KEY, script=no_model) as fh:
        said = []
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief, announce=lambda t, text, imp: said.append(text))
        t = c.delegate("anything", major=False)
        assert wait(lambda: t.state == "failed")
        assert "check that Ollama is running" in t.events[-1].text and "Ollama" in said[-1]


def test_unstarted_plan_is_not_called_warming_up_and_cant_be_asked():
    """Seen live on the phone: a drafted plan was described as 'Hermes is still warming up', and the
    chat model said it was asking Hermes when nothing was sent."""
    said = []
    c = TaskCoordinator(None, brief, announce=lambda t, text, imp: said.append((text, imp)))
    t = c.delegate("remote desktop test", major=True)
    assert t.state == "proposed"
    b = c.briefing()
    assert "NOT started" in b and "waiting for the user to say yes" in b and "warming up" not in b
    task, msg = c.ask(None, "how long will it take?")
    assert task is t and "hasn't started" in msg and not t.mailbox
    desk = ToolDesk(c)
    assert "Good question" not in desk("ask_hermes", {"question": "how long?"}, "how long?")
    # the reply promised to ask anyway: the app doesn't pretend, it corrects out loud
    assert desk.kept_promise("Good question, I'm asking the big model.", "how long will it take?") is None
    assert said and said[-1][1] == "high" and said[-1][0].startswith("Correction: I didn't actually ask Hermes.")
    assert "your go-ahead" in said[-1][0]


def test_idle_hermes_is_stated_and_false_busy_claims_are_corrected():
    """Seen live on the phone: with nothing running, the 4B said "Hermes is now running that test"."""
    said = []
    c = TaskCoordinator(None, brief, announce=lambda t, text, imp: said.append((text, imp)))
    note = live_status(c, "did it work?")
    assert "NOT working on anything" in note and "delegate_task" in note
    t = c.delegate("open an app", major=False)        # no worker: fails to start
    assert t.state == "failed"
    assert "failed" in live_status(c, "did it work?")
    desk = ToolDesk(c)
    assert desk.kept_promise("Got it, Hermes is now running that test on your desktop.", "running it now") is None
    assert said[-1][1] == "high" and "isn't working on anything" in said[-1][0]
    n = len(said)
    desk.kept_promise("Good question, I'm asking the big model.", "did it work?")
    assert len(said) == n + 1 and "didn't actually ask" in said[-1][0]
    desk.kept_promise("Sure, here's a joke about cats.", "tell me a joke")
    assert len(said) == n + 1                        # ordinary replies aren't touched


def test_desk_never_stops_a_task_unless_the_user_asks():
    with FakeHermes(key=KEY) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), brief)
        desk = ToolDesk(c)
        desk("delegate_task", {"request": "write hello.py"}, "have hermes write hello.py")
        assert wait(lambda: len(fh.runs) == 1)
        for words in ("Are you able to take back those asks?", "is he working on it?", "okay, run the test"):
            out = desk("stop_task", {"task": "hello"}, words)
            assert "Not stopped" in out
        assert not any(t.state in ("stopping", "cancelled") for t in c.tasks.values())
        out = desk("stop_task", {"task": "hello"}, "cancel that task")
        assert "Not stopped" not in out


def test_a_retry_brief_carries_the_earlier_task_and_only_the_users_words():
    seen = []

    def writer(request, context=""):
        seen.append(context)
        return brief(request, context)

    with FakeHermes(key=KEY) as fh:
        c = TaskCoordinator(HermesWorker(fh.url, KEY), writer)
        c.delegate("open the calculator on my desktop", False, "User: show me you can use my desktop")
        assert wait(lambda: len(fh.runs) == 1)
        task = c.delegate("run the test again", False,
                          "Assistant: He wasn't able to launch the app.\nUser: Okay, run the test.")
        assert "open the calculator" in seen[-1]            # the brief writer sees what the test was
        assert "open the calculator" in task.brief.context   # and so does Hermes
        assert "Okay, run the test." in task.brief.context
        assert "wasn't able" not in task.brief.context       # the assistant's chatter isn't passed on


def test_every_task_tells_hermes_to_search_instead_of_guessing():
    from voice_assistant.tasks import coordinator as co
    text = " ".join(v for v in vars(co).values() if isinstance(v, str))
    assert "web_search" in text and "instead of guessing" in text



class FakeWorker:
    """Records what the coordinator asks of one laptop's Hermes."""
    def __init__(self):
        self.started, self.stopped = [], []

    def start(self, prompt, instructions, on_event, model="", effort=""):
        self.started.append(prompt)
        return f"run_{len(self.started)}"

    def stop(self, run_id):
        self.stopped.append(run_id)

    def steer(self, run_id, text):
        pass

    def approve(self, run_id, choice, request_id=None):
        pass

    def status(self, run_id):
        return {"status": "running"}

    def follow(self, run_id, on_event):
        pass


def test_laptop_from_words():
    from voice_assistant.tasks.desk import laptop_from_words
    assert laptop_from_words("run it on the 3591") == "3591"
    assert laptop_from_words("use the other laptop") == "3520"
    assert laptop_from_words("big Hermes please", short_answer=True) == "3520"
    assert laptop_from_words("this laptop", short_answer=True) == "3591"
    assert laptop_from_words("have the big Hermes research solar panels") == "3520"
    assert laptop_from_words("write a note saying hello from the 3591") is None
    assert laptop_from_words("the 3591", short_answer=True) == "3591"
    assert laptop_from_words("write me a script") is None
    assert laptop_from_words("the first one", short_answer=True) == "3520"
    assert laptop_from_words("second", short_answer=True) == "3591"
    assert laptop_from_words("the first thing is a script") is None
    assert laptop_from_words("3520 or 3591?") is None


def test_asks_which_laptop_then_starts_on_the_answer():
    from voice_assistant.tasks.desk import ToolDesk, ASK_LAPTOP
    big, small = FakeWorker(), FakeWorker()
    c = TaskCoordinator(big, brief, workers={"3591": small})
    d = ToolDesk(c, context_fn=lambda: "")
    r = d._delegate_task({"request": "write a backup script for my notes", "major": False},
                         "Have Hermes write a backup script for my notes")
    assert r == ASK_LAPTOP and not c.tasks and d.pending_hand is not None
    # the model forgot to call the tool again: the app starts it from the answer
    r2 = d.kept_promise("Okay, starting it on the 3591.", "the 3591")
    assert "Started" in r2 and "3591" in r2 and d.pending_hand is None
    (t,) = c.tasks.values()
    assert t.computer == "3591" and small.started and not big.started
    assert "backup script" in t.request


def test_named_laptop_starts_without_asking_and_one_worker_never_asks():
    from voice_assistant.tasks.desk import ToolDesk
    big, small = FakeWorker(), FakeWorker()
    c = TaskCoordinator(big, brief, workers={"3591": small})
    d = ToolDesk(c, context_fn=lambda: "")
    d._delegate_task({"request": "research solar panels", "major": False}, "Have the big Hermes research solar panels")
    (t,) = c.tasks.values()
    assert t.computer == "3520" and big.started and not small.started
    only = TaskCoordinator(FakeWorker(), brief)
    d2 = ToolDesk(only, context_fn=lambda: "")
    assert "Started" in d2._delegate_task({"request": "research solar panels", "major": False}, "research solar panels")


def test_each_task_talks_to_its_own_laptop():
    big, small = FakeWorker(), FakeWorker()
    c = TaskCoordinator(big, brief, workers={"3591": small})
    t = c.delegate("make a file", major=False, computer="3591")
    c.stop(t.id)
    assert small.stopped and not big.stopped
    big_task = c.delegate("research x", major=True, computer="3520")
    assert big_task.state == "proposed" and big_task.computer == "3520"


def test_say_exactly_ends_the_reply_with_those_words():
    from voice_assistant.tasks.desk import ToolDesk, ASK_LAPTOP

    def replies(body):
        if body["messages"][-1]["role"] == "tool":
            return "THIS SHOULD NEVER BE SAID"
        return {"tool_calls": [{"function": {"name": "delegate_task",
                                             "arguments": {"request": "write a backup script", "major": False}}}]}
    c = TaskCoordinator(FakeWorker(), brief, workers={"3591": FakeWorker()})
    d = ToolDesk(c, context_fn=lambda: "")
    with FakeOllama(replies, token_delay=0.0, models=("m:4b",)) as fo:
        done = {}
        cb = AgentCallbacks(on_reply_done=lambda rid, text, m: done.setdefault("text", text))
        a = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"), cb, tools=TOOLS,
                              tool_handler=d, tool_rules=TOOL_RULES)
        a.submit("Have Hermes write a backup script")
        assert wait(lambda: "text" in done, 10)
    assert done["text"].endswith(ASK_LAPTOP[len("SAY EXACTLY: "):])
    assert "NEVER" not in done["text"] and not c.tasks


def test_safety_net_speaks_the_laptop_question_when_the_model_never_calls_the_tool():
    from voice_assistant.tasks.desk import ToolDesk, ASK_LAPTOP
    c = TaskCoordinator(FakeWorker(), brief, workers={"3591": FakeWorker()})
    d = ToolDesk(c, context_fn=lambda: "")
    with FakeOllama(lambda body: "Sure, I'll get on that script.", token_delay=0.0, models=("m:4b",)) as fo:
        done = []
        a = ConversationAgent(AssistantSettings(ollama_url=fo.url, model="m:4b"),
                              AgentCallbacks(on_reply_done=lambda rid, text, m: done.append(text)),
                              tools=TOOLS, tool_handler=d, tool_rules=TOOL_RULES, promise_hook=d.kept_promise)
        a.submit("Have Hermes write a backup script for my notes")
        assert wait(lambda: done, 10)
        a.close()
    assert done[0].endswith(ASK_LAPTOP[len("SAY EXACTLY: "):]) and d.pending_hand is not None and not c.tasks


def test_plans_use_plain_quotes():
    from voice_assistant.tasks.coordinator import scrub_brief
    b = scrub_brief(Brief(title="Say \u2018hi\u2019", objective="Write the text \u2019hello from the small worker\u2019 to a file",
                          acceptance_tests=["contains \u201chello\u201d"]))
    assert b.objective == "Write the text 'hello from the small worker' to a file"
    assert b.acceptance_tests == ['contains "hello"'] and b.title == "Say 'hi'"


def test_users_real_wording_from_the_mute_chat():
    """2026-12-18 05:47: five tries, nothing started. These must all count as asking for Hermes work."""
    from voice_assistant.tasks.desk import wants_hermes_work, laptop_from_words
    from voice_assistant.llm.conversation import _PROMISE
    for said in ("Start a task to mute the volume.", "Hey, start the test now.",
                 "Start a test using the small Hermes to mute the volume on the 3591 laptop."):
        assert wants_hermes_work(said), said
    assert laptop_from_words("Start a test using the small Hermes to mute the volume on the 3591 laptop.") == "3591"
    assert _PROMISE.search("Let me know if you want any tweaks, and I'll get the task going now.")
    assert not wants_hermes_work("what can Hermes do?")


def test_short_yes_after_a_promise_starts_the_job():
    from voice_assistant.tasks.desk import ToolDesk, ASK_LAPTOP
    history = ["User: Start a task to mute the volume.",
               "Assistant: Hey, I'll start a task to mute the volume on the 3591 laptop. Let me know if you want any "
               "tweaks, and I'll get the task going now.",
               "User: the task now, yes."]
    c = TaskCoordinator(FakeWorker(), brief, workers={"3591": FakeWorker()})
    d = ToolDesk(c, context_fn=lambda: "\n".join(history))
    r = d.kept_promise("Hey, I'll start the task now.", "the task now, yes.")
    assert r == ASK_LAPTOP and d.pending_hand is not None and "mute the volume" in d.pending_hand["args"]["request"]


def test_plain_start_beats_a_question_back_and_a_bare_laptop_answer_starts_the_job():
    from voice_assistant.tasks.desk import ToolDesk, ASK_LAPTOP
    history = []
    c = TaskCoordinator(FakeWorker(), brief, workers={"3591": FakeWorker()})
    d = ToolDesk(c, context_fn=lambda: "\n".join(history))
    history.append("User: Start a task to mute the volume.")
    r = d.kept_promise("I'll create a script to mute it. Does that sound good to you?", "Start a task to mute the volume.")
    assert r == ASK_LAPTOP
    # the laptop question never reached the user (say the app restarted): "The 3591." still starts it
    d.pending_hand = None
    history += ["Assistant: I'll start a task to mute the volume.", "User: The 3591."]
    r2 = d.kept_promise("I'll start a task to mute the volume on the 3591.", "The 3591.")
    assert r2 and "Started" in r2 and "3591" in r2
    (t,) = c.tasks.values()
    assert t.computer == "3591" and "mute the volume" in t.request


def test_worker_choosing_words_never_reach_hermes():
    from voice_assistant.tasks.coordinator import strip_routing, WORKER_RULES
    assert strip_routing("Start a test using the small Hermes to mute the volume on the 3591 laptop.") == \
        "mute the volume on the 3591 laptop"
    assert strip_routing("Okay start the task to mute the volume.") == "mute the volume"
    assert strip_routing("Tell Hermes to run a web search on Baghdad.") == "run a web search on Baghdad"
    # text meant for a file keeps its words
    assert "says yes please now" in strip_routing("Create a file that says yes please now.")
    assert strip_routing("Write a test suite for the parser.") == "Write a test suite for the parser"
    assert "never run hermes commands" in WORKER_RULES
    c = TaskCoordinator(FakeWorker(), brief, workers={"3591": FakeWorker()})
    t = c.delegate("Start a test using the small Hermes to mute the volume.", major=False,
                   context="User: Start a test using the small Hermes to mute the volume.", computer="3591")
    assert "hermes" not in t.request.lower() and "test" not in t.request.lower()
    assert "small hermes" not in t.brief.context.lower()


def test_restore_completed_history_identifies_both_workers(tmp_path):
    store = MemoryStore(tmp_path / 'tasks.db')
    store.start_session()
    for task_id, computer in [('small', '3591'), ('big', '3520')]:
        store.upsert_task(task_id, 'Test ' + task_id, 'completed', detail='verified', computer=computer)
        store.add_task_event(task_id, 'completed', 'Finished on ' + computer)
    c = TaskCoordinator(None, brief, store=store)
    c.restore_history()
    assert c.tasks['small'].computer == '3591'
    assert c.tasks['big'].computer == '3520'
    assert c.tasks['small'].events[-1].text == 'Finished on 3591'
    store.close()


def test_big_worker_receives_shell_safe_path_guidance():
    class InspectWorker(FakeWorker):
        def start(self, prompt, instructions, on_event, model='', effort=''):
            self.instructions = instructions
            return super().start(prompt, instructions, on_event, model, effort)
    big, small = InspectWorker(), InspectWorker()
    c = TaskCoordinator(big, brief, workers={'3591': small})
    c.delegate('make a note', False, computer='3520')
    c.delegate('make another note', False, computer='3591')
    assert 'unquoted Windows backslashes' in big.instructions
    assert 'Never delete' in big.instructions
    assert 'unquoted Windows backslashes' not in small.instructions


def test_auto_approve_skips_waiting_and_approves_automatically():
    announced = []
    approvals = []

    class ApprovingWorker(FakeWorker):
        def start(self, prompt, instructions, on_event, model="", effort=""):
            self.on_event = on_event
            return super().start(prompt, instructions, on_event, model, effort)

        def approve(self, run_id, choice="once", request_id=None):
            approvals.append((run_id, choice, request_id))

    w = ApprovingWorker()
    c = TaskCoordinator(
        w, brief,
        announce=lambda t, text, imp: announced.append((imp, text)),
        defaults=lambda comp="3520": {"auto_approve": True},
    )
    t = c.delegate("Build my bakery homepage with a contact form", major=False)
    assert wait(lambda: t.run_id)
    w.on_event({"event": "approval.request", "command": "rm -rf build",
                "description": "delete the build folder", "request_id": "prompt_1"})
    assert wait(lambda: len(approvals) == 1)
    assert approvals == [(t.run_id, "once", "prompt_1")]
    assert t.state != "waiting_approval"
    assert t.pending_approval is None
    assert any(e.kind == "approval" and "Auto-approved:" in e.text for e in t.events)
    assert not any("wants permission" in text for _, text in announced)
