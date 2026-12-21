"""The small model as project manager: turn a request into a structured brief for the 35B."""
from __future__ import annotations

import logging

from ..config import AssistantSettings
from ..llm.ollama_client import OllamaClient, OllamaError
from .coordinator import Brief

log = logging.getLogger(__name__)

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "objective": {"type": "string"},
        "constraints": {"type": "array", "items": {"type": "string"}},
        "deliverables": {"type": "array", "items": {"type": "string"}},
        "acceptance_tests": {"type": "array", "items": {"type": "string"}},
        "plan_summary": {"type": "string"},
    },
    "required": ["title", "objective", "constraints", "deliverables", "acceptance_tests", "plan_summary"],
}

SYSTEM = """You turn a user's request into a precise brief for a capable coding and research agent.
Return JSON:
- title: 2 to 6 words.
- objective: what to achieve and why, in full, keeping every detail the user gave.
- constraints: requirements and limits the user stated or clearly implied (technology, style, scope). Don't invent preferences.
- deliverables: concrete things to hand back (files, a report, a working script...).
- acceptance_tests: checks that prove it's done right, runnable where possible (e.g. "running X prints Y", "page loads with no console errors").
- plan_summary: 1 to 3 plain spoken sentences describing how the agent will approach it, for the user to approve.
If the request refers to an earlier task ("run the test again", "try that again", "do it"), copy that task's
objective and every concrete detail (which app, file, page, wording) into this brief: the agent can't see
earlier tasks. Never write "the same procedure as before". Ignore lines that only describe status."""


class BriefWriter:
    def __init__(self, settings: AssistantSettings, client: OllamaClient | None = None):
        self.s = settings
        self.client = client or OllamaClient(settings.ollama_url, timeout=120)

    def __call__(self, request: str, context: str = "") -> Brief:
        user = f"Request: {request}" + (f"\n\nRecent conversation for context:\n{context}" if context else "")
        try:
            out = self.client.chat_json(self.s.model, [{"role": "system", "content": SYSTEM},
                                                       {"role": "user", "content": user}], SCHEMA,
                                        options={"temperature": 0.2, "num_ctx": self.s.num_ctx, "num_predict": 700,
                                                 **({"num_gpu": self.s.num_gpu} if self.s.num_gpu >= 0 else {})},
                                        keep_alive=self.s.keep_alive)
        except OllamaError as e:
            log.warning("Brief writing failed, using the plain request: %s", e)
            out = {}
        return Brief(title=(out.get("title") or request[:40]).strip(), objective=out.get("objective") or request,
                     constraints=list(out.get("constraints") or []), deliverables=list(out.get("deliverables") or []),
                     context=context[-1500:], acceptance_tests=list(out.get("acceptance_tests") or []),
                     plan_summary=out.get("plan_summary") or "")
