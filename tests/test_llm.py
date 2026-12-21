import threading
import time

import pytest

from fake_ollama import FakeOllama
from voice_assistant.config import AssistantSettings
from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent, Turn
from voice_assistant.llm.ollama_client import CancelToken, OllamaClient, OllamaError

MODEL = "qwen-test:2b"


# ---- client -------------------------------------------------------------------
def test_client_streams_tokens_and_stats():
    with FakeOllama("one two three four") as fake:
        stats = []
        chunks = list(OllamaClient(fake.url).chat_stream(MODEL, [{"role": "user", "content": "hi"}],
                                                         on_stats=stats.append))
        assert "".join(chunks) == "one two three four"
        s = stats[0]
        assert s.output_tokens == 4 and s.prompt_tokens == 42
        assert s.first_token_s is not None and s.tokens_per_s > 0 and not s.cancelled
        assert fake.requests[0]["think"] is False and fake.requests[0]["stream"] is True


def test_client_cancel_stops_stream():
    with FakeOllama(" ".join(["word"] * 200), token_delay=0.02) as fake:
        cancel = CancelToken()
        stats, got = [], []
        for chunk in OllamaClient(fake.url).chat_stream(MODEL, [{"role": "user", "content": "x"}],
                                                        cancel=cancel, on_stats=stats.append):
            got.append(chunk)
            if len(got) == 5:
                cancel.cancel()
        assert len(got) < 20
        assert stats[0].cancelled


def test_client_unreachable():
    with pytest.raises(OllamaError, match="not reachable"):
        list(OllamaClient("http://127.0.0.1:9", timeout=2).chat_stream(MODEL, [{"role": "user", "content": "x"}]))


def test_client_missing_model_error():
    with FakeOllama() as fake:
        with pytest.raises(OllamaError, match="not found"):
            list(OllamaClient(fake.url).chat_stream("nope:1b", [{"role": "user", "content": "x"}]))
        assert OllamaClient(fake.url).list_models() == [MODEL]


# ---- agent --------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.done = []
        self.tokens = []
        self.states = []
        self.errors = []
        self.event = threading.Event()

    def callbacks(self):
        return AgentCallbacks(
            on_state=self.states.append,
            on_token=lambda rid, c: self.tokens.append((rid, c)),
            on_reply_done=lambda rid, text, m: (self.done.append((rid, text, m)), self.event.set()),
            on_error=self.errors.append,
        )

    def wait_done(self, n, timeout=10):
        end = time.time() + timeout
        while len(self.done) < n and time.time() < end:
            time.sleep(0.01)
        assert len(self.done) >= n, f"only {len(self.done)} replies"


def _agent(fake, **kw):
    rec = Recorder()
    s = AssistantSettings(ollama_url=fake.url, model=MODEL, **kw)
    return ConversationAgent(s, rec.callbacks()), rec


def test_agent_reply_and_history():
    with FakeOllama(lambda body: f"reply to {body['messages'][-1]['content']}") as fake:
        agent, rec = _agent(fake)
        agent.submit("first question")
        rec.wait_done(1)
        agent.submit("second question")
        rec.wait_done(2)
        agent.close()
        assert rec.done[0][1] == "reply to first question"
        msgs = fake.requests[-1]["messages"]
        assert msgs[0]["role"] == "system"
        assert [m["content"] for m in msgs[1:]] == [
            "first question", "reply to first question", "second question"]
        assert rec.states[-1] == "idle" and "thinking" in rec.states and "replying" in rec.states
        m = rec.done[1][2]
        assert m.first_token_ms is not None and m.output_tokens > 0 and not m.interrupted


def test_agent_new_message_interrupts_reply():
    long = " ".join(["blah"] * 300)
    with FakeOllama(lambda body: long if "long" in body["messages"][-1]["content"] else "short answer",
                    token_delay=0.01) as fake:
        agent, rec = _agent(fake)
        agent.submit("tell me something long")
        while len(rec.tokens) < 5:
            time.sleep(0.01)
        agent.submit("actually, never mind")
        rec.wait_done(2)
        agent.close()
        (r1, t1, m1), (r2, t2, m2) = rec.done
        assert m1.interrupted and 0 < len(t1.split()) < 300
        assert t2 == "short answer" and not m2.interrupted
        roles = [m["role"] for m in fake.requests[-1]["messages"]]
        assert roles == ["system", "user", "assistant", "user"]  # partial reply kept in context
        assert list(agent.history)[1].interrupted


def test_agent_cancel_reply_button():
    with FakeOllama(" ".join(["la"] * 300), token_delay=0.01) as fake:
        agent, rec = _agent(fake)
        agent.submit("sing")
        while len(rec.tokens) < 3:
            time.sleep(0.01)
        agent.cancel_reply()
        rec.wait_done(1)
        agent.close()
        assert rec.done[0][2].interrupted
        assert rec.states[-1] == "idle"


def test_agent_ollama_down_reports_error():
    rec = Recorder()
    agent = ConversationAgent(AssistantSettings(ollama_url="http://127.0.0.1:9", model=MODEL), rec.callbacks())
    agent.submit("hello?")
    rec.wait_done(1)
    agent.close()
    assert rec.errors and "not reachable" in rec.errors[0]
    assert rec.done[0][1] == ""
    # the user's message is still in history so nothing is lost
    assert list(agent.history)[0].content == "hello?"


def test_history_budget_and_no_leading_assistant():
    with FakeOllama() as fake:
        agent, _ = _agent(fake, history_chars=200)
        for i in range(20):
            agent.history.append(Turn("user", f"user message number {i:02d} " + "x" * 30))
            agent.history.append(Turn("assistant", f"assistant reply {i:02d} " + "y" * 30))
        msgs = agent.build_messages()
        agent.close()
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert "19" in msgs[-1]["content"]          # most recent kept
        assert sum(len(m["content"]) for m in msgs[1:]) <= 200
        assert len(msgs) < 10


def test_messages_before_start_are_merged():
    with FakeOllama("ok", token_delay=0.05) as fake:
        agent, rec = _agent(fake)
        # hold the worker lock so both submits land before generation starts
        with agent._lock:
            pass
        agent.submit("part one")
        agent.submit("part two")
        rec.wait_done(1)
        time.sleep(0.3)
        agent.close()
        user_msgs = [m["content"] for m in fake.requests[-1]["messages"] if m["role"] == "user"]
        assert user_msgs[-1].endswith("part two")
        assert any("part one" in u for u in user_msgs)


def test_stream_closed_mid_read_by_an_interrupt_is_a_clean_cancel(monkeypatch):
    """Seen live: barge-in closed the response while the reply thread read it; http.client raised
    AttributeError and the conversation thread died for good."""
    import urllib.request
    from voice_assistant.llm.ollama_client import CancelToken, OllamaClient

    cancel = CancelToken()

    class Resp:
        def __iter__(self):
            yield b'{"message": {"content": "Hello "}}\n'
            cancel._event.set()
            raise AttributeError("'NoneType' object has no attribute 'peek'")

        def close(self):
            pass
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: Resp())
    out = list(OllamaClient("http://x").chat_stream("m", [], cancel=cancel))
    assert out == ["Hello "]


def test_one_failing_reply_does_not_end_the_conversation():
    import time
    from voice_assistant.config import AssistantSettings
    from voice_assistant.llm.conversation import AgentCallbacks, ConversationAgent

    class Client:
        calls = 0

        def chat_stream(self, *a, **kw):
            Client.calls += 1
            if Client.calls == 1:
                raise RuntimeError("boom")
            yield "fine now"

    errors, done = [], []
    agent = ConversationAgent(AssistantSettings(), AgentCallbacks(on_error=errors.append,
                              on_reply_done=lambda rid, text, m: done.append(text)), client=Client())
    agent.submit("first")
    end = time.time() + 5
    while not errors and time.time() < end:
        time.sleep(0.02)
    agent.submit("second")
    while not done and time.time() < end:
        time.sleep(0.02)
    agent.close()
    assert errors and "still listening" in errors[0]
    assert done and "fine now" in done[-1]
