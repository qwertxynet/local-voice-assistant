"""A small chat model on the Intel NPU (OpenVINO GenAI) for background jobs.

Drop-in for ``OllamaClient.chat_json`` so the summarizer can run on the NPU instead of sharing the
chat model's GPU. Model: Intel's NPU-ready OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov (MIT licence).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path

from ..llm.ollama_client import CancelToken, OllamaError

log = logging.getLogger(__name__)


class NpuChatClient:
    def __init__(self, model_dir: Path, device: str = "NPU", max_prompt: int = 2048, max_reply: int = 700):
        import openvino_genai as og
        self._og = og
        cache = Path(model_dir).parent / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        kw = {"CACHE_DIR": str(cache)}
        if device == "NPU":
            kw.update(MAX_PROMPT_LEN=max_prompt, MIN_RESPONSE_LEN=max_reply)
        self._pipe = og.LLMPipeline(str(model_dir), device, **kw)
        self._lock = threading.Lock()
        self.max_prompt = max_prompt
        self.name = f"{Path(model_dir).name} ({device})"
        log.info("Loaded %s in %.1fs", self.name, time.perf_counter() - t)

    def chat_json(self, model: str, messages: list[dict], schema: dict, *, options: dict | None = None,
                  keep_alive: str = "", cancel: CancelToken | None = None) -> dict:
        og = self._og
        msgs = [dict(m) for m in messages]
        msgs[0]["content"] += ("\n\nReply with one JSON object only, no other text, following this JSON schema:\n"
                               + json.dumps(schema))
        prompt = self._pipe.get_tokenizer().apply_chat_template(msgs, add_generation_prompt=True)
        cfg = og.GenerationConfig()
        cfg.max_new_tokens = int((options or {}).get("num_predict", 600))
        cfg.do_sample = False

        def streamer(_subword: str):
            return og.StreamingStatus.CANCEL if cancel is not None and cancel.cancelled else og.StreamingStatus.RUNNING
        with self._lock:
            try:
                text = str(self._pipe.generate(prompt, cfg, streamer))
            except RuntimeError as e:
                raise OllamaError(f"NPU model failed: {e}") from e
        if cancel is not None and cancel.cancelled:
            raise OllamaError("cancelled")
        return parse_json_reply(text)


def parse_json_reply(text: str) -> dict:
    """The first JSON object in a model's reply (tolerates ```json fences and chatter around it)."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = t.find("{")
    if start < 0:
        raise OllamaError(f"Model returned no JSON: {text[:200]!r}")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(t[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except json.JSONDecodeError as e:
                    raise OllamaError(f"Model returned invalid JSON: {text[:200]!r}") from e
    raise OllamaError(f"Model returned unfinished JSON: {text[:200]!r}")


class BackgroundModel:
    """Summaries on the NPU when asked for and available; otherwise (or after a failure) the usual Ollama client.

    Loads lazily, in the caller's (summarizer's) thread, so app start-up isn't slowed by the NPU compile.
    """

    def __init__(self, model_dir: Path, fallback):
        self.model_dir = Path(model_dir)
        self.fallback = fallback
        self._npu: NpuChatClient | None = None
        self._failed = False
        self.last_engine = ""

    def chat_json(self, model: str, messages: list[dict], schema: dict, **kw) -> dict:
        if not self._failed and self._npu is None:
            try:
                self._npu = NpuChatClient(self.model_dir)
            except Exception as e:  # noqa: BLE001 - no NPU/driver/model: use the chat model as before
                self._failed = True
                log.warning("Background jobs can't use the NPU (%s); using %s through Ollama", e, model)
        if self._npu is not None:
            try:
                out = self._npu.chat_json(model, messages, schema, **kw)
                self.last_engine = self._npu.name
                return out
            except OllamaError as e:
                if "cancelled" in str(e):
                    raise
                log.warning("NPU summary failed (%s); trying %s through Ollama", e, model)
        self.last_engine = model
        return self.fallback.chat_json(model, messages, schema, **kw)
