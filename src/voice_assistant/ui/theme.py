"""Dark theme colours and the application stylesheet."""

BG = "#111316"
SURFACE = "#181b20"
SURFACE_2 = "#20242b"
BORDER = "#2a2f38"
TEXT = "#e7e9ee"
TEXT_DIM = "#8b93a1"
ACCENT = "#5b8cff"       # user / listening
ACCENT_2 = "#35c58a"     # speech detected
WARN = "#f0b44c"
DANGER = "#ef5a5a"

ASSIST = "#c08cff"       # assistant thinking/replying

STATE_COLORS = {
    "idle": TEXT_DIM,
    "loading": WARN,
    "listening": ACCENT,
    "hearing": ACCENT_2,
    "error": DANGER,
    "thinking": WARN,
    "replying": ASSIST,
    "speaking": ASSIST,
    "ready": TEXT_DIM,
    "offline": DANGER,
}

STATE_LABELS = {
    "idle": "Mic off",
    "loading": "Loading model",
    "listening": "Listening",
    "hearing": "Hearing you",
    "error": "Error",
    "thinking": "Thinking",
    "replying": "Replying",
    "speaking": "Speaking",
    "ready": "Assistant ready",
    "offline": "Ollama offline",
}

STYLESHEET = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-family: "Segoe UI"; font-size: 10.5pt; }}
QFrame#Header, QFrame#Footer {{ background: {SURFACE}; border: none; }}
QFrame#Header {{ border-bottom: 1px solid {BORDER}; }}
QFrame#Footer {{ border-top: 1px solid {BORDER}; }}
QLabel#Title {{ font-size: 13pt; font-weight: 600; background: transparent; }}
QLabel#Dim, QLabel#Metric {{ color: {TEXT_DIM}; background: transparent; }}
QLabel#Metric {{ font-family: "Cascadia Mono", "Consolas"; font-size: 9pt; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QPushButton {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 8px;
    padding: 7px 14px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {TEXT_DIM}; }}
QPushButton#MicButton {{
    border-radius: 26px; min-width: 52px; max-width: 52px; min-height: 52px; max-height: 52px;
    font-size: 16pt; padding: 0; background: {ACCENT}; color: white; border: none;
}}
QPushButton#MicButton[active="true"] {{ background: {DANGER}; }}
QPushButton#MicButton:disabled {{ background: {SURFACE_2}; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 8px;
}}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; selection-background-color: {ACCENT}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 8px; margin-top: 14px; padding-top: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {TEXT_DIM}; }}
QToolTip {{ background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 6px; top: -1px; background: {BG}; }}
QTabBar::tab {{ background: {SURFACE}; color: {TEXT_DIM}; border: 1px solid {BORDER}; padding: 6px 14px;
    border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: {SURFACE_2}; color: {TEXT}; }}
QListWidget, QTextBrowser {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 6px; }}
QListWidget::item {{ padding: 6px; border-bottom: 1px solid {BORDER}; }}
QListWidget::item:selected {{ background: {SURFACE_2}; color: {TEXT}; border-left: 3px solid {ACCENT}; }}
QSplitter::handle {{ background: {BG}; }}
"""
