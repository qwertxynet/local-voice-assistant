"""Split a streaming reply into speakable phrases.

The first phrase is cut early (at a comma once it has a few words) so speech can
start before the model finishes its first sentence; after that we cut at
sentence ends, which sounds more natural. Very long runs are cut at a clause or,
failing that, at a word boundary.
"""
from __future__ import annotations

import re

_ABBREV = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "etc.", "approx.", "no."}
_SENT_END = re.compile(r"[.!?…]+[\"')\]]*(?=\s)|\n+")
_CLAUSE = re.compile(r"[,;:](?=\s)")


def _words(s: str) -> int:
    return len(s.split())


class SentenceChunker:
    def __init__(self, first_min_words: int = 4, clause_min_words: int = 14, max_words: int = 28,
                 first_max_words: int = 8):
        self.first_min_words = first_min_words
        self.clause_min_words = clause_min_words
        self.max_words = max_words
        self.first_max_words = first_max_words
        self.buf = ""
        self.emitted = 0

    def push(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while (cut := self._find_cut()) is not None:
            piece, self.buf = self.buf[:cut].strip(), self.buf[cut:]
            if piece:
                out.append(piece)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        if piece:
            self.emitted += 1
            return [piece]
        return []

    def _find_cut(self) -> int | None:
        b = self.buf
        for m in _SENT_END.finditer(b):
            end = m.end()
            last = b[:end].split()[-1].lower() if b[:end].split() else ""
            if last in _ABBREV or re.fullmatch(r"\d+\.", last):
                continue  # "Dr." / "3." are not sentence ends
            return end
        min_clause = self.first_min_words if self.emitted == 0 else self.clause_min_words
        for m in _CLAUSE.finditer(b):
            if _words(b[:m.end()]) >= min_clause:
                return m.end()
        limit = min(self.first_max_words, self.max_words) if self.emitted == 0 else self.max_words
        if _words(b) > limit:
            if self.emitted == 0:
                # A following word confirms that this boundary is complete.
                return list(re.finditer(r"\S+", b))[limit - 1].end()
            # cut before the last (possibly incomplete) word
            return b.rstrip().rfind(" ")
        return None
