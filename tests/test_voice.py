"""Phase 3: chunking, speaking, interruptions, stop, echo, spoken-text history."""
import threading
import time

import numpy as np
import pytest

from voice_assistant.audio.output import VirtualSink
from voice_assistant.config import AssistantSettings, VoiceSettings
from voice_assistant.llm.conversation import CUT_OFF, AgentCallbacks, ConversationAgent, Turn
from voice_assistant.speech.chunker import SentenceChunker
from voice_assistant.speech.speaker import Speaker, SpeakerCallbacks
from voice_assistant.tts.engine import speakable
from voice_assistant.turns import TurnCallbacks, TurnManager, echo_score, is_stop_command

SR = 24000
WORD_S = 0.25  # fake TTS: a quarter second of audio per word


class FakeTts:
    name = "fake"
    sample_rate = SR

    def __init__(self, *_a, delay=0.0):
        self.delay = delay
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        time.sleep(self.delay)
        return np.full(int(len(text.split()) * WORD_S * SR), 0.1, dtype=np.float32)


def wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


# -- chunker ---------------------------------------------------------------------
def feed_tokens(ch, text):
    out = []
    for tok in text.replace(" ", " \x00").split("\x00"):  # word-ish tokens, like an LLM stream
        out += ch.push(tok)
    return out + ch.flush()


def test_chunker_cuts_first_phrase_early_then_sentences():
    ch = SentenceChunker()
    out = feed_tokens(ch, "Honestly, that plan is fine, just slow. Start with the desk. Then the floor.")
    assert out == ["Honestly, that plan is fine,", "just slow.", "Start with the desk.", "Then the floor."]


def test_chunker_short_opener_waits_for_more_words():
    ch = SentenceChunker()
    assert ch.push("Yeah, ") == []          # 1 word: too short to speak alone
    assert ch.push("fair point. ") == ["Yeah, fair point."]


def test_chunker_keeps_abbreviations_and_numbers():
    ch = SentenceChunker()
    out = feed_tokens(ch, "Ask Dr. Smith about it. Version 3.5 is out.")
    assert out == ["Ask Dr. Smith about it.", "Version 3.5 is out."]


def test_chunker_splits_runaway_sentences():
    ch = SentenceChunker(max_words=10)
    out = feed_tokens(ch, " ".join(["word"] * 25))
    assert all(len(p.split()) <= 11 for p in out) and sum(len(p.split()) for p in out) == 25


def test_speakable_strips_markup():
    assert speakable("**Bold** move — see https://x.com 😀") == "Bold move , see the link"


def test_stop_and_echo_helpers():
    assert is_stop_command("Stop.") and is_stop_command("Okay, stop!") and is_stop_command("shut up")
    assert not is_stop_command("stop the timer at five") and not is_stop_command("")
    assert echo_score("clear just the left side", "Start with one tiny thing: clear just the left side.") == 1.0
    assert echo_score("what's the weather", "Start with the desk.") == 0.0


# -- speaker -------------------------------------------------------------------------
@pytest.fixture
def speaker():
    events = {"first": [], "spoken": [], "speaking": []}
    cb = SpeakerCallbacks(on_first_audio=lambda rid, t: events["first"].append(rid),
                          on_reply_spoken=lambda rid: events["spoken"].append(rid),
                          on_speaking=lambda on: events["speaking"].append(on))
    tts = FakeTts()
    sink = VirtualSink(SR, speed=10.0)
    sp = Speaker(VoiceSettings(), sink, lambda s, p: tts, cb)
    sp.start()
    assert wait(lambda: sp.ready)
    sp.events, sp.tts = events, tts
    yield sp
    sp.close()


def test_speaker_plays_reply_in_order(speaker):
    speaker.begin(1)
    for tok in ["Sure, ", "that ", "works ", "fine. ", "Go ", "for ", "it."]:
        speaker.feed(1, tok)
    speaker.end(1)
    assert wait(lambda: speaker.events["spoken"] == [1])
    assert speaker.tts.calls == ["Sure, that works fine.", "Go for it."]
    assert speaker.events["first"] == [1]
    assert speaker.events["speaking"] == [True, False]
    assert not speaker.speaking


def test_speaker_stop_reports_what_was_heard(speaker):
    speaker.sink.speed = 1.0  # real time, so we can stop mid-phrase
    speaker.begin(2)
    speaker.feed(2, "One two three four five six seven eight. Nine ten eleven twelve. ")
    speaker.end(2)
    assert wait(lambda: speaker.events["first"] == [2])
    time.sleep(0.9)  # ~3.5 of the first 8 words (0.25 s each)
    rep = speaker.stop()
    assert rep.reply_id == 2 and not rep.complete
    heard = rep.spoken.split()
    assert 2 <= len(heard) <= 5 and heard[0] == "One"
    assert not speaker.speaking
    n = len(speaker.sink.played)
    time.sleep(0.2)
    assert len(speaker.sink.played) <= n + 2   # silent right away (only the short fade)
    assert speaker.events["spoken"] == []


# -- agent history ---------------------------------------------------------------------
def test_set_spoken_rewrites_history(tmp_path):
    # no request is made, so no server is needed
    agent = ConversationAgent(AssistantSettings(ollama_url="http://127.0.0.1:9", model="m:4b"),
                              AgentCallbacks(), metrics_path=tmp_path / "m.jsonl")
    try:
        agent.history.extend([Turn("user", "hi"), Turn("assistant", "Hello there my friend.", reply_id=1)])
        agent.set_spoken(1, "Hello there")
        assert agent.history[-1].content == "Hello there" + CUT_OFF and agent.history[-1].interrupted
        agent.history.extend([Turn("user", "and?"), Turn("assistant", "Well.", reply_id=2)])
        agent.set_spoken(2, "")
        assert [t.content for t in agent.history][-1] == "and?"
        agent.set_spoken(3, "Partial")          # reply 3 still generating
        assert agent._spoken_override[3] == "Partial"
    finally:
        agent.close()


# -- turn manager ---------------------------------------------------------------------
class FakeAgent:
    def __init__(self):
        self.submitted, self.cancels, self.spoken = [], 0, []

    def submit(self, text, speech_end=None):
        self.submitted.append(text)

    def cancel_reply(self):
        self.cancels += 1

    def set_spoken(self, rid, text):
        self.spoken.append((rid, text))


@pytest.fixture
def turns(speaker):
    events = {"barge": [], "stopped": [], "echo": []}
    tm = TurnManager(VoiceSettings(barge_in="careful"), TurnCallbacks(
        on_barge_in=lambda rid, s: events["barge"].append((rid, s)),
        on_stopped=events["stopped"].append, on_echo_ignored=events["echo"].append))
    tm.agent, tm.speaker = FakeAgent(), speaker
    speaker.sink.speed = 1.0
    tm.events = events
    return tm


def start_talking(tm, rid=5, text="Start with one tiny thing, clear just the left side of the desk. "
                                   "Then put the cables in the drawer and you are done."):
    tm.speaker.begin(rid)
    tm.speaker.feed(rid, text)
    tm.speaker.end(rid)
    assert wait(lambda: tm.speaker.events["first"][-1:] == [rid])


def test_barge_in_careful_ignores_echo_then_stops_on_real_words(turns):
    start_talking(turns)
    turns.speech_started(10)
    assert turns.speaker.sink._target_gain == pytest.approx(0.3)     # ducked at once
    turns.partial(10, "clear just the left")                          # its own voice
    assert turns.speaker.speaking
    turns.partial(10, "wait what about")                              # the user
    assert not turns.speaker.speaking
    assert turns.agent.cancels == 1 and turns.agent.spoken and turns.agent.spoken[0][0] == 5
    assert turns.events["barge"][0][0] == 5
    assert turns.final(10, "wait what about the chair") == "sent"
    assert turns.agent.submitted == ["wait what about the chair"]


def test_echo_final_is_ignored_and_volume_restored(turns):
    start_talking(turns)
    turns.speech_started(11)
    assert turns.final(11, "clear just the left side") == "echo"
    assert turns.speaker.speaking and turns.agent.submitted == []
    assert turns.speaker.sink._target_gain == 1.0
    assert turns.events["echo"] == ["clear just the left side"]


def test_stop_command_silences_without_asking_the_model(turns):
    start_talking(turns)
    turns.speech_started(12)
    assert turns.final(12, "Stop.") == "stop"
    assert not turns.speaker.speaking
    assert turns.agent.submitted == [] and turns.events["stopped"] == ["stop"]


def test_noise_blip_does_not_interrupt(turns):
    start_talking(turns)
    turns.speech_started(13)
    turns.speech_ended(13)
    assert turns.final(13, "") == "empty"
    assert turns.speaker.speaking and turns.speaker.sink._target_gain == 1.0


def test_fast_mode_interrupts_after_confirm_time(turns):
    turns.s.barge_in, turns.s.barge_confirm_ms = "fast", 150
    start_talking(turns)
    turns.speech_started(14)
    assert turns.speaker.speaking
    assert wait(lambda: not turns.speaker.speaking, 1.0)
    assert turns.agent.cancels == 1


def test_fast_mode_short_blip_survives(turns):
    turns.s.barge_in, turns.s.barge_confirm_ms = "fast", 300
    start_talking(turns)
    turns.speech_started(15)
    turns.speech_ended(15)
    time.sleep(0.45)
    assert turns.speaker.speaking


def test_typed_message_interrupts_speech(turns):
    start_talking(turns)
    turns.typed("actually never mind the desk")
    assert not turns.speaker.speaking
    assert turns.agent.submitted == ["actually never mind the desk"]


def test_voice_off_just_sends(turns):
    turns.s.enabled = False
    assert turns.final(16, "hello there") == "sent"
    assert turns.agent.submitted == ["hello there"]


def test_chunker_streams_a_long_opening_before_sentence_ends():
    chunker = SentenceChunker()
    assert chunker.push("Here is a useful explanation with several words ") == []
    first = chunker.push("and another ")
    assert first == ["Here is a useful explanation with several words"]
    rest = chunker.push("more details.") + chunker.flush()
    assert " ".join(first + rest) == "Here is a useful explanation with several words and another more details."
