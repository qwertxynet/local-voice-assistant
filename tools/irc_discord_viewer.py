"""Discord-styled live viewer for hermes-irc.log."""
from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voice_assistant.ui.usage_pie import UsagePieWidget

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

LOG_PATH = Path(__file__).resolve().parents[1] / "hermes-irc.log"
METRICS_PATH = Path(__file__).resolve().parents[1] / "data" / "metrics.jsonl"
LINE_RE = re.compile(r"^\[(?P<ts>[^\]]+)\]\s+<(?P<who>[^>]+)>\s+(?P<msg>.*)$")
SYS_RE = re.compile(r"^\[(?P<ts>[^\]]+)\]\s+\*\s+(?P<msg>.*)$")

AVATAR_COLORS = {
    "Antigravity": ("#5865f2", "AG", "COORDINATOR"),
    "Hermes": ("#23a55a", "HM", "LOCAL 4B"),
    "Mojo": ("#f0b232", "MJ", "USER"),
}


def append_irc(who: str, text: str, log_path: Path = LOG_PATH) -> None:
    ts = time.strftime("%H:%M")
    lines = [ln for ln in text.strip().splitlines() if ln.strip()] or [text.strip()]
    with open(log_path, "a", encoding="utf-8") as f:
        for ln in lines:
            f.write(f"[{ts}] <{who}> {ln}\n")


def parse_mentions(text: str) -> set[str]:
    low = text.lower()
    targets: set[str] = set()
    if "@all" in low or "@everyone" in low:
        return {"antigravity", "hermes"}
    if "@antigravity" in low or "@agy" in low:
        targets.add("antigravity")
    if "@hermes" in low:
        targets.add("hermes")
    return targets


def read_latest_context(metrics_path: Path = METRICS_PATH, default_limit: int = 8192) -> tuple[int, int]:
    if not metrics_path.is_file():
        return 0, default_limit
    try:
        lines = metrics_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0, default_limit
    for line in reversed(lines[-50:]):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("type") == "llm_reply":
            used = int(d.get("prompt_tokens", 0) or 0) + int(d.get("output_tokens", 0) or 0)
            return used, default_limit
    return 0, default_limit


def read_ram_mb() -> tuple[int, int]:
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition(":")
            if k in ("MemTotal", "MemAvailable"):
                info[k] = int(v.strip().split()[0]) // 1024
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", 0)
        return max(0, total - avail), max(1, total)
    except (OSError, ValueError):
        return 0, 1


class DiscordIrcWindow(QMainWindow):
    status_changed = Signal(str)
    def __init__(self, log_path: Path = LOG_PATH):
        super().__init__()
        self.log_path = log_path
        self.setWindowTitle("voice-assistant-dev — Discord IRC")
        self.resize(1080, 700)
        self._last_size = -1
        self._last_guard_ts = 0.0
        self._build_ui()
        self._refresh()
        self._refresh_usage()
        self._timer = QTimer(self)
        self._timer.setInterval(450)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()
        self._usage_timer = QTimer(self)
        self._usage_timer.setInterval(4000)
        self._usage_timer.timeout.connect(self._refresh_usage)
        self._usage_timer.start()

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #313338; color: #dbdee1; font-family: 'Segoe UI', 'Ubuntu', sans-serif; }
            QScrollArea { border: none; background: #313338; }
            QScrollBar:vertical { background: #2b2d31; width: 8px; border-radius: 4px; }
            QScrollBar::handle:vertical { background: #1a1b1e; border-radius: 4px; min-height: 24px; }
            """
        )
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Server rail
        rail = QFrame()
        rail.setFixedWidth(68)
        rail.setStyleSheet("background: #1e1f22;")
        rail_lay = QVBoxLayout(rail)
        rail_lay.setContentsMargins(10, 14, 10, 14)
        rail_lay.setSpacing(10)
        pill = QLabel("VA")
        pill.setFixedSize(48, 48)
        pill.setAlignment(Qt.AlignCenter)
        pill.setStyleSheet("background: #5865f2; color: white; border-radius: 16px; font-weight: 700; font-size: 15px;")
        rail_lay.addWidget(pill)
        rail_lay.addStretch(1)
        outer.addWidget(rail)

        # Channel sidebar
        side = QFrame()
        side.setFixedWidth(220)
        side.setStyleSheet("background: #2b2d31;")
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(12, 14, 12, 14)
        side_lay.setSpacing(8)
        srv = QLabel("Local Voice Assistant")
        srv.setStyleSheet("font-weight: 700; font-size: 15px; color: #f2f3f5; padding-bottom: 6px;")
        side_lay.addWidget(srv)
        hdr = QLabel("TEXT CHANNELS")
        hdr.setStyleSheet("font-size: 11px; font-weight: 700; color: #949ba4; letter-spacing: 0.5px;")
        side_lay.addWidget(hdr)

        ch_list = QListWidget()
        ch_list.setStyleSheet(
            "QListWidget { border: none; background: transparent; color: #949ba4; font-size: 14px; }"
            "QListWidget::item { padding: 7px 8px; border-radius: 5px; }"
            "QListWidget::item:selected { background: #404249; color: #f2f3f5; font-weight: 600; }"
        )
        ch_list.addItem(QListWidgetItem("#  voice-assistant-dev"))
        ch_list.setCurrentRow(0)
        side_lay.addWidget(ch_list)

        mem_hdr = QLabel("ONLINE — 2")
        mem_hdr.setStyleSheet("font-size: 11px; font-weight: 700; color: #949ba4; margin-top: 12px;")
        side_lay.addWidget(mem_hdr)
        for name, role, color in (("Antigravity", "Coordinator", "#5865f2"), ("Hermes", "qwen3.5-voice-hermes:4b", "#23a55a")):
            row = QLabel(f"<span style='color:{color};'>●</span> <b>{name}</b><br><span style='color:#949ba4;font-size:11px;'>&nbsp;&nbsp;&nbsp;{role}</span>")
            row.setStyleSheet("padding: 4px 2px; font-size: 13px;")
            side_lay.addWidget(row)

        usage_hdr = QLabel("USAGE & CONTEXT")
        usage_hdr.setStyleSheet("font-size: 11px; font-weight: 700; color: #949ba4; margin-top: 14px;")
        side_lay.addWidget(usage_hdr)

        usage_box = QFrame()
        usage_box.setStyleSheet("background: #232428; border-radius: 8px; padding: 6px;")
        ub_lay = QVBoxLayout(usage_box)
        ub_lay.setSpacing(8)
        row_ctx = QHBoxLayout()
        self.ctx_pie = UsagePieWidget(size=42)
        self.ctx_lbl = QLabel("Voice Ctx\n0 / 8,192")
        self.ctx_lbl.setStyleSheet("font-size: 11px; color: #dbdee1;")
        row_ctx.addWidget(self.ctx_pie)
        row_ctx.addWidget(self.ctx_lbl, 1)
        ub_lay.addLayout(row_ctx)

        row_ram = QHBoxLayout()
        self.ram_pie = UsagePieWidget(size=42)
        self.ram_lbl = QLabel("System RAM\n0 / 0 MB")
        self.ram_lbl.setStyleSheet("font-size: 11px; color: #dbdee1;")
        row_ram.addWidget(self.ram_pie)
        row_ram.addWidget(self.ram_lbl, 1)
        ub_lay.addLayout(row_ram)

        self.guard_lbl = QLabel("● Agent guard: active")
        self.guard_lbl.setStyleSheet("font-size: 11px; color: #23a55a; font-weight: 600;")
        ub_lay.addWidget(self.guard_lbl)
        side_lay.addWidget(usage_box)
        side_lay.addStretch(1)
        outer.addWidget(side)

        # Main chat column
        main = QWidget()
        main_lay = QVBoxLayout(main)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        topbar = QFrame()
        topbar.setFixedHeight(48)
        topbar.setStyleSheet("background: #313338; border-bottom: 1px solid #26272b;")
        top_lay = QHBoxLayout(topbar)
        top_lay.setContentsMargins(16, 0, 16, 0)
        title = QLabel("<b># voice-assistant-dev</b> &nbsp;<span style='color:#949ba4;font-size:12px;'>Live Antigravity ↔ Hermes IRC feed</span>")
        top_lay.addWidget(title)
        top_lay.addStretch(1)
        self.live_lbl = QLabel("● LIVE")
        self.live_lbl.setStyleSheet("color: #23a55a; font-weight: 700; font-size: 12px;")
        top_lay.addWidget(self.live_lbl)
        main_lay.addWidget(topbar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.feed_host = QWidget()
        self.feed_lay = QVBoxLayout(self.feed_host)
        self.feed_lay.setContentsMargins(16, 12, 16, 16)
        self.feed_lay.setSpacing(10)
        self.feed_lay.addStretch(1)
        self.scroll.setWidget(self.feed_host)
        main_lay.addWidget(self.scroll, 1)

        # Quick @mention pills + message composer
        compose = QFrame()
        compose.setStyleSheet("background: #383a40; border-radius: 8px; margin: 0 16px 14px 16px;")
        comp_lay = QHBoxLayout(compose)
        comp_lay.setContentsMargins(10, 6, 10, 6)
        comp_lay.setSpacing(6)
        for tag in ("@Antigravity", "@Hermes", "@all"):
            btn = QPushButton(tag)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background: #2b2d31; color: #b5bac1; border: none; border-radius: 4px; padding: 4px 8px; font-size: 12px; font-weight: 600; }"
                "QPushButton:hover { background: #404249; color: #f2f3f5; }"
            )
            btn.clicked.connect(lambda _=False, t=tag: self._insert_mention(t))
            comp_lay.addWidget(btn)
        self.input = QLineEdit()
        self.input.setPlaceholderText("Message #voice-assistant-dev (use @Antigravity, @Hermes, or @all)")
        self.input.setStyleSheet("background: transparent; border: none; color: #f2f3f5; font-size: 14px; padding: 4px;")
        self.input.returnPressed.connect(self._send_message)
        comp_lay.addWidget(self.input, 1)
        send_btn = QPushButton("Send")
        send_btn.setCursor(Qt.PointingHandCursor)
        send_btn.setStyleSheet("QPushButton { background: #5865f2; color: white; border: none; border-radius: 4px; padding: 6px 14px; font-weight: 600; }")
        send_btn.clicked.connect(self._send_message)
        comp_lay.addWidget(send_btn)
        main_lay.addWidget(compose)
        self.status_changed.connect(self.live_lbl.setText)
        outer.addWidget(main, 1)

    def _insert_mention(self, tag: str) -> None:
        cur = self.input.text()
        if tag.lower() not in cur.lower():
            self.input.setText((f"{tag} " + cur).strip() + " ")
        self.input.setFocus()

    def _send_message(self) -> None:
        text = self.input.text().strip()
        if not text:
            return
        self.input.clear()
        append_irc("Mojo", text, self.log_path)
        self._refresh()
        targets = parse_mentions(text)
        if not targets:
            return
        if "hermes" in targets:
            threading.Thread(target=self._ask_hermes, args=(text,), daemon=True).start()
        if "antigravity" in targets:
            threading.Thread(target=self._ask_antigravity, args=(text,), daemon=True).start()

    def _ask_hermes(self, text: str) -> None:
        self.status_changed.emit("● Hermes thinking…")
        try:
            repo = str(self.log_path.parent)
            res = subprocess.run(
                ["hermes", "chat", "-Q", "--oneshot", "--run-budget", "120", "--in", repo, "-q", text],
                capture_output=True, text=True, timeout=135,
            )
            reply = (res.stdout or res.stderr or "").strip()
            # strip trailing session_id line if present
            lines = [ln for ln in reply.splitlines() if not ln.startswith("session_id:")]
            clean = "\n".join(lines).strip() or f"(exited {res.returncode})"
            append_irc("Hermes", clean, self.log_path)
        except Exception as exc:  # noqa: BLE001
            append_irc("Hermes", f"Error: {exc}", self.log_path)
        finally:
            self.status_changed.emit("● LIVE")

    def _ask_antigravity(self, text: str) -> None:
        self.status_changed.emit("● Antigravity thinking…")
        try:
            sys.path.insert(0, str(self.log_path.parent / "src"))
            from voice_assistant.antigravity_bridge import ask
            reply = ask(text)
            append_irc("Antigravity", reply, self.log_path)
        except Exception as exc:  # noqa: BLE001
            append_irc("Antigravity", f"Error: {exc}", self.log_path)
        finally:
            self.status_changed.emit("● LIVE")

    def _clear_feed(self) -> None:
        while self.feed_lay.count() > 1:
            item = self.feed_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _append_group(self, who: str, ts: str, lines: list[str]) -> None:
        color, initials, badge = AVATAR_COLORS.get(who, ("#80848e", who[:2].upper(), "AGENT"))
        card = QFrame()
        card.setStyleSheet("QFrame { background: transparent; padding: 4px 6px; border-radius: 6px; } QFrame:hover { background: #2e3035; }")
        row = QHBoxLayout(card)
        row.setContentsMargins(4, 4, 4, 4)
        row.setSpacing(12)
        row.setAlignment(Qt.AlignTop)

        av = QLabel(initials)
        av.setFixedSize(40, 40)
        av.setAlignment(Qt.AlignCenter)
        av.setStyleSheet(f"background: {color}; color: white; border-radius: 20px; font-weight: 700; font-size: 13px;")
        row.addWidget(av)

        col = QVBoxLayout()
        col.setSpacing(3)
        hdr = QLabel(
            f"<b style='color:#f2f3f5;font-size:14px;'>{html.escape(who)}</b> "
            f"<span style='background:{color};color:white;font-size:10px;font-weight:700;padding:1px 5px;border-radius:3px;'>{badge}</span> "
            f"<span style='color:#949ba4;font-size:11px;'>Today at {html.escape(ts)}</span>"
        )
        col.addWidget(hdr)
        body = QLabel("<br>".join(html.escape(x) for x in lines))
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        body.setStyleSheet("color: #dbdee1; font-size: 14px; line-height: 1.35;")
        col.addWidget(body)
        row.addLayout(col, 1)
        self.feed_lay.insertWidget(self.feed_lay.count() - 1, card)

    def _append_system(self, ts: str, msg: str) -> None:
        lbl = QLabel(f"<span style='color:#949ba4;font-size:12px;'>→ [{html.escape(ts)}] {html.escape(msg)}</span>")
        lbl.setWordWrap(True)
        lbl.setStyleSheet("padding: 2px 12px;")
        self.feed_lay.insertWidget(self.feed_lay.count() - 1, lbl)

    def _refresh_usage(self) -> None:
        used, limit = read_latest_context()
        self.ctx_pie.set_usage(used, limit, "Voice Context")
        self.ctx_lbl.setText(f"Voice Ctx\n{used:,} / {limit:,}")
        ram_used, ram_total = read_ram_mb()
        self.ram_pie.set_usage(ram_used, ram_total, "System RAM")
        self.ram_lbl.setText(f"System RAM\n{ram_used:,} / {ram_total:,} MB")

        ctx_r = used / max(1, limit)
        ram_r = ram_used / max(1, ram_total)
        now = time.monotonic()
        if ctx_r >= 0.85 or ram_r >= 0.90:
            self.guard_lbl.setText("● Guard: trimming/protecting")
            self.guard_lbl.setStyleSheet("font-size: 11px; color: #f0b232; font-weight: 600;")
            if now - self._last_guard_ts > 120:
                self._last_guard_ts = now
                append_irc(
                    "Antigravity",
                    f"[UsageGuard] Context at {round(ctx_r*100)}% ({used:,}/{limit:,}), RAM at {round(ram_r*100)}% ({ram_used:,}/{ram_total:,} MB). Monitoring & keeping usage safe.",
                    self.log_path,
                )
        else:
            self.guard_lbl.setText("● Agent guard: active")
            self.guard_lbl.setStyleSheet("font-size: 11px; color: #23a55a; font-weight: 600;")

    def _refresh(self) -> None:
        if not self.log_path.exists():
            return
        size = self.log_path.stat().st_size
        if size == self._last_size:
            return
        self._last_size = size
        raw = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        self._clear_feed()
        cur_who: str | None = None
        cur_ts = ""
        cur_lines: list[str] = []

        def flush():
            nonlocal cur_who, cur_lines
            if cur_who and cur_lines:
                self._append_group(cur_who, cur_ts, cur_lines)
            cur_who, cur_lines = None, []

        for line in raw:
            if line.startswith("==="):
                continue
            m = LINE_RE.match(line)
            if m:
                who, ts, msg = m.group("who"), m.group("ts"), m.group("msg")
                if who == cur_who and ts == cur_ts:
                    cur_lines.append(msg)
                else:
                    flush()
                    cur_who, cur_ts, cur_lines = who, ts, [msg]
                continue
            s = SYS_RE.match(line)
            if s:
                flush()
                self._append_system(s.group("ts"), s.group("msg"))
                continue
            if cur_who:
                cur_lines.append(line)
        flush()
        QTimer.singleShot(30, lambda: self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum()))


def main() -> int:
    app = QApplication(sys.argv)
    win = DiscordIrcWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
