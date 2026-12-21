"""Custom widgets: status pill, voice-activity meter, transcript bubbles."""
from __future__ import annotations

from collections import deque
from datetime import datetime

from PySide6.QtCore import Qt, QTimer, QRectF, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from . import theme


class StatusPill(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.set_state("idle")

    def set_state(self, state: str) -> None:
        color = theme.STATE_COLORS.get(state, theme.TEXT_DIM)
        self.setText(f"●  {theme.STATE_LABELS.get(state, state)}")
        self.setStyleSheet(
            f"QLabel {{ color: {color}; background: {theme.SURFACE_2}; border: 1px solid {theme.BORDER};"
            f" border-radius: 12px; padding: 4px 12px; font-weight: 600; }}"
        )
        self.state = state


class VoiceActivityMeter(QWidget):
    """Scrolling bar history of mic level; bars turn green while speech is detected."""

    HISTORY = 120

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(44)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._bars: deque[tuple[float, bool]] = deque([(0.0, False)] * self.HISTORY, maxlen=self.HISTORY)
        self._prob = 0.0
        self._dirty = False
        t = QTimer(self)
        t.timeout.connect(self._tick)
        t.start(33)

    def push(self, rms: float, prob: float, speech: bool) -> None:
        # perceptual scaling: ~-60 dBFS..0 dBFS -> 0..1
        import math

        db = 20 * math.log10(max(rms, 1e-6))
        level = min(1.0, max(0.0, (db + 60) / 50))
        self._bars.append((level, speech))
        self._prob = prob
        self._dirty = True

    def clear(self) -> None:
        self._bars.extend([(0.0, False)] * self.HISTORY)
        self._prob = 0.0
        self.update()

    def _tick(self) -> None:
        if self._dirty:
            self._dirty = False
            self.update()

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bw = w / self.HISTORY
        mid = h / 2
        quiet = QColor(theme.ACCENT)
        quiet.setAlpha(140)
        speech = QColor(theme.ACCENT_2)
        for i, (lvl, sp) in enumerate(self._bars):
            bh = max(2.0, lvl * (h - 6))
            p.setPen(Qt.NoPen)
            p.setBrush(speech if sp else quiet)
            p.drawRoundedRect(QRectF(i * bw + 1, mid - bh / 2, max(1.5, bw - 2), bh), 1.5, 1.5)
        p.end()


class Bubble(QFrame):
    def __init__(self, text: str, who: str, partial: bool = False, parent=None):
        super().__init__(parent)
        self.who = who
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 9, 14, 9)
        lay.setSpacing(3)
        self.meta = QLabel()
        self.meta.setObjectName("Dim")
        self.meta.setStyleSheet(f"color: {theme.TEXT_DIM}; font-size: 8.5pt; background: transparent;")
        self.body = QLabel(text)
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.body.setStyleSheet("background: transparent;")
        lay.addWidget(self.meta)
        lay.addWidget(self.body)
        self.foot = QLabel()               # "Recalled: …" evidence links (memory)
        self.foot.setWordWrap(True)
        self.foot.setTextFormat(Qt.RichText)
        self.foot.setStyleSheet(f"color: {theme.TEXT_DIM}; font-size: 8.5pt; background: transparent;")
        self.foot.hide()
        lay.addWidget(self.foot)
        self.set_partial(partial)
        self.setMaximumWidth(720)

    def set_partial(self, partial: bool) -> None:
        self.partial = partial
        bg = theme.SURFACE_2 if self.who == "user" else theme.SURFACE
        border = {"user": theme.ACCENT, "assistant": theme.ASSIST}.get(self.who, theme.BORDER)
        style = "dashed" if partial else "solid"
        self.setStyleSheet(
            f"Bubble {{ background: {bg}; border: 1px {style} {border}; border-radius: 12px; }}"
        )
        # user partials are uncertain transcripts (dim italic); a streaming
        # assistant reply is real text, just not finished, so keep it readable
        dim = partial and self.who == "user"
        f = self.body.font()
        f.setItalic(dim)
        self.body.setFont(f)
        self.body.setStyleSheet(
            f"background: transparent; color: {theme.TEXT_DIM if dim else theme.TEXT};"
        )

    def set_text(self, text: str) -> None:
        self.body.setText(text)
        self._fit_width()

    def _fit_width(self) -> None:
        # Word-wrapped QLabels collapse to a narrow width inside layouts; give the
        # bubble its natural single-line width, capped so long text wraps nicely.
        fm = self.body.fontMetrics()
        natural = max(fm.horizontalAdvance(self.body.text()), fm.horizontalAdvance(self.meta.text()))
        self.body.setMinimumWidth(min(natural + 8, 560))

    def set_meta(self, text: str) -> None:
        self.meta.setText(text)
        self._fit_width()


class TranscriptView(QScrollArea):
    """Conversation history with a live, updating bubble for the current utterance."""

    recall_clicked = Signal(int)   # a memory turn id, from a "Recalled" link

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        self._lay = QVBoxLayout(inner)
        self._lay.setContentsMargins(24, 18, 24, 18)
        self._lay.setSpacing(10)
        self._lay.addStretch(1)
        self.setWidget(inner)
        self._live: dict[int, Bubble] = {}
        self._replies: dict[int, Bubble] = {}
        self._done_replies: dict[int, Bubble] = {}   # finished, kept for "cut off" marking
        self._empty = QLabel("Press the mic button and start talking, or type below.\n"
                             "Your words appear here as you speak.")
        self._empty.setAlignment(Qt.AlignCenter)
        self._empty.setObjectName("Dim")
        self._lay.insertWidget(0, self._empty)
        self.verticalScrollBar().rangeChanged.connect(self._autoscroll)
        self._stick = True
        self.verticalScrollBar().valueChanged.connect(self._track_stick)

    def _track_stick(self, v: int) -> None:
        sb = self.verticalScrollBar()
        self._stick = v >= sb.maximum() - 30

    def _autoscroll(self, _lo: int, hi: int) -> None:
        if self._stick:
            self.verticalScrollBar().setValue(hi)

    def _add(self, bubble: Bubble) -> None:
        if self._empty is not None:
            self._empty.deleteLater()
            self._empty = None
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        if bubble.who == "user":
            row.addStretch(1)
            row.addWidget(bubble)
        else:
            row.addWidget(bubble)
            row.addStretch(1)
        holder = QWidget()
        holder.setLayout(row)
        self._lay.insertWidget(self._lay.count() - 1, holder)
        self._stick = True

    def begin_utterance(self, utt_id: int) -> None:
        if utt_id in self._live:
            return
        b = Bubble("…", "user", partial=True)
        b.set_meta(f"You · {datetime.now():%H:%M:%S} · speaking")
        self._live[utt_id] = b
        self._add(b)

    def update_partial(self, utt_id: int, text: str) -> None:
        b = self._live.get(utt_id)
        if b is None:
            self.begin_utterance(utt_id)
            b = self._live[utt_id]
        if text:
            b.set_text(text)

    def finalize(self, utt_id: int, text: str, meta_extra: str = "") -> None:
        b = self._live.pop(utt_id, None)
        if not text:
            # nothing intelligible: remove the placeholder bubble
            if b is not None:
                b.parentWidget().deleteLater()
            return
        if b is None:
            b = Bubble(text, "user")
            self._add(b)
        b.set_text(text)
        b.set_partial(False)
        stamp = b.meta.text().split(" · speaking")[0] if b.meta.text() else f"You · {datetime.now():%H:%M:%S}"
        b.set_meta(stamp + (f" · {meta_extra}" if meta_extra else ""))

    def add_user_text(self, text: str) -> None:
        b = Bubble(text, "user")
        b.set_meta(f"You · {datetime.now():%H:%M:%S} · typed")
        self._add(b)

    # -- assistant replies ---------------------------------------------------
    def begin_reply(self, reply_id: int, model: str = "") -> None:
        b = Bubble("…", "assistant", partial=True)
        b.set_meta(f"Assistant · {datetime.now():%H:%M:%S}")
        b._text = ""
        self._replies[reply_id] = b
        self._add(b)

    def append_reply(self, reply_id: int, chunk: str) -> None:
        b = self._replies.get(reply_id)
        if b is None:
            return
        b._text += chunk
        if getattr(b, "_cut", None) is not None:   # interrupted while still generating
            b._plain = b._text.strip()
            self._show_cut(b, b._cut)
            return
        b.set_text(b._text.lstrip())

    def finish_reply(self, reply_id: int, text: str, meta_extra: str = "") -> None:
        b = self._replies.pop(reply_id, None)
        if b is None:
            return
        if not text:
            b.parentWidget().deleteLater()
            return
        b.set_text(text)
        b.set_partial(False)
        if meta_extra:
            b.set_meta(f"{b.meta.text()} · {meta_extra}")
        self._done_replies[reply_id] = b
        if len(self._done_replies) > 20:
            self._done_replies.pop(next(iter(self._done_replies)))
        if getattr(b, "_cut", None) is not None:
            b._plain = text
            self._show_cut(b, b._cut)

    def mark_cut_off(self, reply_id: int, spoken: str) -> None:
        """The user interrupted this reply: show what they heard, strike the rest."""
        b = self._replies.get(reply_id) or self._done_replies.get(reply_id)
        if b is None:
            return
        b._cut = spoken
        self._show_cut(b, spoken)
        if "cut off" not in b.meta.text():
            b.set_meta(f"{b.meta.text()} · cut off")

    def _show_cut(self, b: "Bubble", spoken: str) -> None:
        from html import escape

        full = getattr(b, "_plain", None) or getattr(b, "_text", "").strip() or b.body.text()
        b._plain = full
        words = full.split()
        n = len(spoken.split())
        heard, rest = " ".join(words[:n]), " ".join(words[n:])
        b.body.setTextFormat(Qt.RichText)
        b.body.setText(f"{escape(heard)} <span style='color:{theme.TEXT_DIM}; text-decoration: line-through;'>"
                       f"{escape(rest)}</span>")

    def add_recall(self, reply_id: int, recalled: list) -> None:
        """Show which earlier passages the reply was given, with links to them."""
        from html import escape

        b = self._replies.get(reply_id) or self._done_replies.get(reply_id)
        if b is None or not recalled:
            return
        links = []
        for r in recalled:
            when = datetime.fromtimestamp(r.ts).strftime("%a %d %b, %H:%M")
            text = " ".join(r.text.split())
            text = text if len(text) <= 70 else text[:69] + "…"
            links.append(f"<a href='turn:{r.turn_id}' style='color:{theme.ACCENT}'>{when}</a> “{escape(text)}”")
        b.foot.setText("Recalled: " + " · ".join(links))
        b.foot.show()
        if not getattr(b, "_recall_wired", False):
            b._recall_wired = True
            b.foot.linkActivated.connect(lambda href: self.recall_clicked.emit(int(href.split(":")[1])))

    def add_restored(self, role: str, text: str, ts: float, cut_off: bool = False) -> None:
        """A turn reloaded from memory after a restart."""
        b = Bubble(text, "user" if role == "user" else "assistant")
        who = "You" if role == "user" else "Assistant"
        b.set_meta(f"{who} · {datetime.fromtimestamp(ts):%a %d %b, %H:%M}" + (" · cut off" if cut_off else ""))
        b.set_text(text)
        self._add(b)

    def assistant_texts(self) -> list[str]:
        out = []
        for i in range(self._lay.count()):
            w = self._lay.itemAt(i).widget()
            if w is None:
                continue
            for b in w.findChildren(Bubble):
                if b.who == "assistant" and not b.partial:
                    out.append(getattr(b, "_plain", None) or b.body.text())
        return out

    def add_system(self, text: str) -> None:
        b = Bubble(text, "system")
        b.set_meta(f"System · {datetime.now():%H:%M:%S}")
        self._add(b)

    def user_texts(self) -> list[str]:
        """Final user transcript texts, in order (used by tests)."""
        out = []
        for i in range(self._lay.count()):
            w = self._lay.itemAt(i).widget()
            if w is None:
                continue
            for b in w.findChildren(Bubble):
                if b.who == "user" and not b.partial:
                    out.append(b.body.text())
        return out
