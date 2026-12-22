"""The chat window, the status pill at the top of the screen, settings and the tray icon.

Two looks: "modern" (dark, rounded) and "retro" (Windows 95/98 style).
"""
from __future__ import annotations

import html
import math
import time

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (QAction, QColor, QFont, QFontMetrics, QIcon, QPainter, QPen,
                         QPixmap, QPolygonF)
from PyQt6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QDialog,
                             QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
                             QMenu, QPushButton, QScrollArea, QSizeGrip, QSizePolicy,
                             QSystemTrayIcon, QVBoxLayout, QWidget)

from .overlay import BUDDY_SHAPE
from .theme import ARROW, retro_stylesheet, draw_bitmap

STYLE = """
QWidget { background: #0b1220; color: #e2e8f0; font-family: 'Segoe UI'; font-size: 13px; }
QLabel { background: transparent; }
QLabel#title { font-size: 17px; font-weight: 700; color: #f8fafc; }
QLabel#status { color: #94a3b8; font-size: 12px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #334155; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QLineEdit, QComboBox {
    background: #111c33; border: 1px solid #334155; border-radius: 10px; padding: 8px 10px; }
QLineEdit:focus, QComboBox:focus,  { border-color: #3b82f6; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background: #111c33; selection-background-color: #2563eb;
    border: 1px solid #334155; }
QPushButton { background: #1e293b; border: none; border-radius: 10px; padding: 7px 13px; }
QPushButton:hover { background: #334155; }
QPushButton#send { background: #3b82f6; color: white; font-weight: 600; padding: 8px 16px; }
QPushButton#send:hover { background: #2563eb; }
QPushButton#ghost { background: transparent; color: #94a3b8; font-size: 16px; padding: 4px 8px; }
QPushButton#ghost:hover { color: white; background: #1e293b; }
QCheckBox { spacing: 8px; color: #cbd5e1; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #64748b;
    border-radius: 5px; background: #111c33; }
QCheckBox::indicator:hover { border-color: #93c5fd; }
QCheckBox::indicator:checked { background: #3b82f6; border-color: #3b82f6; }
QDialog { background: #0b1220; }
"""

BUBBLE_STYLES = {
    "user": "background:#2563eb;color:white;border-radius:14px;padding:9px 13px;",
    "assistant": "background:#1e293b;color:#e2e8f0;border-radius:14px;padding:9px 13px;",
    "note": "background:transparent;color:#94a3b8;font-size:12px;padding:2px 6px;",
}

RETRO_NAMES = {"user": ("You:", "#000080"), "assistant": ("Days:", "#800000")}


def style_for(theme: str) -> str:
    return retro_stylesheet() if theme == "retro" else STYLE


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def make_icon(color: str = "#3B82F6", size: int = 64, theme: str = "modern") -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    if theme == "retro":
        scale = max(1, size // 24)
        draw_bitmap(p, ARROW, size * 0.2, size * 0.1, scale * 1.6,
                    {"X": QColor("black"), "o": QColor("white")})
    else:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = size / 28.0
        poly = QPolygonF([QPointF(4 + x * scale * 0.9, 2 + y * scale * 0.9) for x, y in BUDDY_SHAPE])
        p.setBrush(QColor(color))
        p.setPen(QColor("white"))
        p.drawPolygon(poly)
    p.end()
    return QIcon(pix)


def retro_font(size: int = 9, bold: bool = False) -> QFont:
    font = QFont("MS Sans Serif", size)
    font.setBold(bold)
    font.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
    return font


# --------------------------------------------------------------------------
# chat window
# --------------------------------------------------------------------------

class Bubble(QLabel):
    def __init__(self, text: str, kind: str):
        super().__init__(text)
        self.kind = kind
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setStyleSheet(BUBBLE_STYLES[kind])
        if kind == "note":
            font = QFont("Segoe UI", 9)
            self.setFont(font)
            limit, pad = 340, 18
        else:
            font = QFont("Segoe UI", 10)
            self.setFont(font)
            limit, pad = 330, 34
        # Size to the text (up to a limit) so short messages don't wrap into narrow columns.
        rect = QFontMetrics(font).boundingRect(QRect(0, 0, limit - pad, 10000),
                                               Qt.TextFlag.TextWordWrap, text)
        self.setFixedWidth(min(limit, rect.width() + pad))
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)


def retro_line(text: str, kind: str) -> QLabel:
    """A plain chat-log line, like an old IRC / MSN window."""
    safe = html.escape(text).replace("\n", "<br>")
    if kind == "note":
        body = f"<i><font color='#808080'>* {safe}</font></i>"
    else:
        name, colour = RETRO_NAMES[kind]
        body = f"<b><font color='{colour}'>{name}</font></b> {safe}"
    label = QLabel(body)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setStyleSheet("background: transparent; color: #000000; padding: 1px 2px;")
    label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
    return label


class TitleBar(QWidget):
    """A draggable Windows-95 style title bar."""

    def __init__(self, window: QWidget, title: str, icon: QIcon):
        super().__init__()
        self.setObjectName("titlebar")
        self.setFixedHeight(22)
        self._win = window
        self._offset = None
        icon_label = QLabel()
        icon_label.setObjectName("wicon")
        icon_label.setPixmap(icon.pixmap(16, 16))
        text = QLabel(title)
        text.setObjectName("wtitle")
        text.setFont(retro_font(9, True))
        self.min_btn = QPushButton("_")
        self.max_btn = QPushButton("□")
        self.close_btn = QPushButton("X")
        for button in (self.min_btn, self.max_btn, self.close_btn):
            button.setObjectName("capbtn")
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.max_btn.setEnabled(False)
        self.min_btn.clicked.connect(window.hide)
        self.close_btn.clicked.connect(window.hide)
        row = QHBoxLayout(self)
        row.setContentsMargins(3, 2, 3, 2)
        row.setSpacing(2)
        row.addWidget(icon_label)
        row.addWidget(text, 1)
        row.addWidget(self.min_btn)
        row.addWidget(self.max_btn)
        row.addWidget(self.close_btn)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._offset = event.globalPosition().toPoint() - self._win.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self._win.move(event.globalPosition().toPoint() - self._offset)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._offset = None


class ChatPanel(QWidget):
    submitted = pyqtSignal(str, bool)     # text, include screen
    stop_requested = pyqtSignal()
    new_chat_requested = pyqtSignal()
    settings_requested = pyqtSignal()

    def __init__(self, color: str = "#3B82F6", theme: str = "modern"):
        super().__init__()
        self.theme = theme
        self.retro = theme == "retro"
        self.setWindowTitle("Days")
        self.setWindowIcon(make_icon(color, theme=theme))
        self.setStyleSheet(style_for(theme))
        self._plain: list[str] = []

        self.status = QLabel("starting up…")
        self.msgs = QVBoxLayout()
        self.msgs.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.screen_box = QCheckBox("Include my screen")
        self.screen_box.setToolTip("Typed messages skip the screen unless this is ticked.\n"
                                   "Voice questions always look at your screen.")
        self.new_btn = QPushButton("New chat")
        self.stop_btn = QPushButton("Stop")
        self.input = QLineEdit()
        self.input.setPlaceholderText("Ask anything, or hold the hotkey and talk")
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("send")

        if self.retro:
            self._build_retro(color)
        else:
            self._build_modern()

        self.send_btn.clicked.connect(self._send)
        self.input.returnPressed.connect(self._send)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        self.new_btn.clicked.connect(self._new_chat)
        self.settings_btn.clicked.connect(self.settings_requested.emit)

    # -- layouts -----------------------------------------------------------
    def _build_modern(self) -> None:
        self.resize(400, 600)
        self.msgs.setSpacing(8)
        inner = QWidget()
        inner.setLayout(self.msgs)
        self.scroll.setWidget(inner)
        title = QLabel("Days")
        title.setObjectName("title")
        self.status.setObjectName("status")
        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setObjectName("ghost")
        self.settings_btn.setToolTip("Settings")
        header = QHBoxLayout()
        header.addWidget(title)
        header.addWidget(self.status, 1, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.settings_btn)
        options = QHBoxLayout()
        options.addWidget(self.screen_box)
        options.addStretch(1)
        options.addWidget(self.new_btn)
        options.addWidget(self.stop_btn)
        row = QHBoxLayout()
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)
        layout.addLayout(header)
        layout.addWidget(self.scroll, 1)
        layout.addLayout(options)
        layout.addLayout(row)

    def _build_retro(self, color: str) -> None:
        self.resize(430, 580)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.msgs.setSpacing(3)
        inner = QWidget()
        inner.setObjectName("logbody")
        inner.setLayout(self.msgs)
        self.scroll.setObjectName("log")
        self.scroll.setWidget(inner)
        self.status.setObjectName("statusbar")
        self.settings_btn = QPushButton("Settings…")

        window = QFrame()
        window.setObjectName("win")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(window)
        frame = QVBoxLayout(window)
        frame.setContentsMargins(3, 3, 3, 3)
        frame.setSpacing(0)
        self.titlebar = TitleBar(self, "Days", make_icon(color, theme="retro"))
        frame.addWidget(self.titlebar)

        body = QVBoxLayout()
        body.setContentsMargins(6, 6, 6, 3)
        body.setSpacing(6)
        options = QHBoxLayout()
        options.addWidget(self.screen_box)
        options.addStretch(1)
        options.addWidget(self.settings_btn)
        options.addWidget(self.new_btn)
        options.addWidget(self.stop_btn)
        row = QHBoxLayout()
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn)
        bar = QHBoxLayout()
        bar.setSpacing(2)
        bar.addWidget(self.status, 1)
        bar.addWidget(QSizeGrip(self), 0, Qt.AlignmentFlag.AlignBottom)
        body.addWidget(self.scroll, 1)
        body.addLayout(options)
        body.addLayout(row)
        body.addLayout(bar)
        frame.addLayout(body, 1)

    # -- input -------------------------------------------------------------
    def _send(self) -> None:
        text = self.input.text().strip()
        if text:
            self.input.clear()
            self.submitted.emit(text, self.screen_box.isChecked())

    def _new_chat(self) -> None:
        self.clear_messages()
        self.new_chat_requested.emit()

    # -- messages ----------------------------------------------------------
    def _add(self, kind: str, text: str) -> None:
        self._plain.append(text)
        if self.retro:
            self.msgs.insertWidget(self.msgs.count() - 1, retro_line(text, kind))
        else:
            bubble = Bubble(text, kind)
            row = QHBoxLayout()
            if kind == "user":
                row.addStretch(1)
                row.addWidget(bubble)
            elif kind == "assistant":
                row.addWidget(bubble)
                row.addStretch(1)
            else:
                row.addStretch(1)
                row.addWidget(bubble)
                row.addStretch(1)
            self.msgs.insertLayout(self.msgs.count() - 1, row)
        QTimer.singleShot(30, self._scroll_down)

    def _scroll_down(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def add_user(self, text: str) -> None:
        self._add("user", text)

    def add_assistant(self, text: str) -> None:
        self._add("assistant", text)

    def add_note(self, text: str) -> None:
        self._add("note", text)

    def _dispose(self, item) -> None:
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()
        layout = item.layout()
        if layout is not None:
            while layout.count():
                self._dispose(layout.takeAt(0))

    def clear_messages(self) -> None:
        while self.msgs.count() > 1:
            self._dispose(self.msgs.takeAt(0))
        self._plain.clear()

    def plain_text(self) -> str:
        return "\n".join(self._plain)

    def set_status(self, text: str) -> None:
        self.status.setText(text)


# --------------------------------------------------------------------------
# status pill
# --------------------------------------------------------------------------

STATE_COLORS = {"listening": "#ef4444", "thinking": "#f59e0b", "speaking": "#22c55e"}
RETRO_LEDS = {"idle": "#008000", "listening": "#ff2020", "thinking": "#e0a800", "speaking": "#00c000"}


class NotchPill(QWidget):
    """A small status pill at the top-centre of the screen. Click it to open the chat."""

    clicked = pyqtSignal()

    def __init__(self, color: str = "#3B82F6", theme: str = "modern"):
        super().__init__()
        self.accent = QColor(color)
        self.retro = theme == "retro"
        self._text = "Days"
        self._state = "idle"
        self._hover = False
        self._font = retro_font(9, True) if self.retro else QFont("Segoe UI", 10)
        if not self.retro:
            self._font.setBold(True)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus)
        if not self.retro:
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self.update)
        self._relayout()

    def set_text(self, text: str) -> None:
        text = (text or "").strip()
        self._text = "Days" if text in ("", "ready") else text
        self._relayout()

    def set_state(self, state: str) -> None:
        self._state = state
        if state == "idle":
            self._timer.stop()
        else:
            self._timer.start()
        self.update()

    def _relayout(self) -> None:
        metrics = QFontMetrics(self._font)
        text = metrics.elidedText(self._text, Qt.TextElideMode.ElideRight, 320)
        width = int(clamp(metrics.horizontalAdvance(text) + 52, 92, 380))
        self.resize(width, 26 if self.retro else 32)
        self.reposition()
        self.update()

    def reposition(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.geometry()
        self.move(int(geo.x() + (geo.width() - self.width()) / 2), geo.y() + (4 if self.retro else 6))

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hover = True
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        if self.retro:
            self._paint_retro(p)
        else:
            self._paint_modern(p)
        p.end()

    def _paint_retro(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#c0c0c0"))
        edge = (("#ffffff", (0, 0, w - 1, 1), (0, 0, 1, h - 1)),
                ("#404040", (0, h - 1, w, 1), (w - 1, 0, 1, h)))
        for colour, a, b in edge:
            p.fillRect(*a, QColor(colour))
            p.fillRect(*b, QColor(colour))
        p.fillRect(1, h - 2, w - 2, 1, QColor("#808080"))
        p.fillRect(w - 2, 1, 1, h - 2, QColor("#808080"))
        led = QColor(RETRO_LEDS.get(self._state, "#008000"))
        blink_off = self._state == "listening" and int(time.monotonic() * 2) % 2 == 1
        box = QRect(9, h // 2 - 5, 10, 10)
        p.fillRect(box, QColor("#000000"))
        p.fillRect(box.adjusted(1, 1, -1, -1), QColor("#300000") if blink_off else led)
        p.setFont(self._font)
        p.setPen(QColor("#000000"))
        text = QFontMetrics(self._font).elidedText(self._text, Qt.TextElideMode.ElideRight, 320)
        p.drawText(QRect(26, 0, w - 32, h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    def _paint_modern(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor(255, 255, 255, 80 if self._hover else 38), 1))
        p.setBrush(QColor(11, 18, 32, 245 if self._hover else 232))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)

        dot = QColor(STATE_COLORS.get(self._state, self.accent.name()))
        cx, cy = r.left() + 17, r.center().y()
        if self._state != "idle":
            pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 6)
            glow = QColor(dot)
            glow.setAlphaF(0.20 + 0.25 * pulse)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(QPointF(cx, cy), 8 + 3 * pulse, 8 + 3 * pulse)
        else:
            dot.setAlphaF(0.85)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        p.drawEllipse(QPointF(cx, cy), 4.5, 4.5)

        p.setFont(self._font)
        p.setPen(QColor("#f1f5f9"))
        text = QFontMetrics(self._font).elidedText(self._text, Qt.TextElideMode.ElideRight, 320)
        p.drawText(QRectF(r.left() + 32, r.top(), r.width() - 40, r.height()),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------

class HoldBox(QComboBox):
    """Pick how long pointing stays on screen (seconds)."""
    CHOICES = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]

    def __init__(self, value: float = 3.5):
        super().__init__()
        choices = sorted(set(self.CHOICES) | {round(float(value), 1)})
        for c in choices:
            self.addItem(f"{c:g} s", c)
        self.setCurrentIndex(choices.index(round(float(value), 1)))

    def value(self) -> float:
        return float(self.currentData())

    def setValue(self, value: float) -> None:  # noqa: N802
        value = round(float(value), 1)
        index = self.findData(value)
        if index < 0:
            index = 0
            while index < self.count() and self.itemData(index) < value:
                index += 1
            self.insertItem(index, f"{value:g} s", value)
        self.setCurrentIndex(index)


class SettingsDialog(QDialog):
    def __init__(self, cfg, installed: list[str], on_open_file=None, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.setWindowTitle("Days settings")
        self.setStyleSheet(style_for(cfg.theme))
        self.setMinimumWidth(440)

        def combo(value: str, items: list[str]) -> QComboBox:
            box = QComboBox()
            box.setEditable(True)
            box.addItems(sorted(set(items) | ({value} if value else set())))
            box.setCurrentText(value)
            return box

        def choice(value: str, options: list[tuple[str, str]]) -> QComboBox:
            box = QComboBox()
            for label, data in options:
                box.addItem(label, data)
            index = box.findData(value)
            box.setCurrentIndex(index if index >= 0 else 0)
            return box

        self.provider = choice(cfg.brain_provider, [
            ("Claude, through your Claude plan", "claude"), ("Local only (free, offline)", "local")])
        self.claude_model = choice(cfg.claude_model, [
            ("Sonnet (smarter explanations)", "sonnet"), ("Haiku (fastest, uses less)", "haiku"),
            ("Opus (smartest, uses the most)", "opus")])
        self.image_sharing = choice(cfg.image_sharing, [
            ("Ask me first", "ask"), ("Always send it", "always"), ("Never send images", "never")])
        self.private = QCheckBox("Private mode: nothing leaves this PC (same as saying “private mode on”)")
        self.private.setChecked(cfg.private_mode)
        self.clicks = QCheckBox("Let Days click and type for me when I ask it to")
        self.clicks.setChecked(cfg.allow_clicks)
        self.redact = QCheckBox("Remove personal details from what's sent about my screen")
        self.redact.setChecked(cfg.redact_private)
        self.voice = choice(cfg.kokoro_voice, [
            ("Michael (male, US)", "am_michael"), ("Fenrir (male, US)", "am_fenrir"),
            ("Puck (male, US)", "am_puck"), ("George (male, UK)", "bm_george"),
            ("Heart (female, US)", "af_heart"), ("Bella (female, US)", "af_bella"),
            ("Emma (female, UK)", "bf_emma")])

        self.brain = combo(cfg.brain_model, installed)
        self.vision = combo(cfg.vision_model, installed)
        self.grounding = combo(cfg.grounding_model, installed)
        self.whisper = combo(cfg.whisper_model, ["base.en", "small.en", "medium.en", "large-v3-turbo"])
        self.theme = QComboBox()
        self.theme.addItems(["retro", "modern"])
        self.theme.setCurrentText(cfg.theme if cfg.theme in ("retro", "modern") else "retro")
        self.hotkey = QLineEdit(cfg.hotkey)
        self.color = QLineEdit(cfg.buddy_color)
        pick = QPushButton("Pick…")
        pick.clicked.connect(self._pick_color)
        color_row = QHBoxLayout()
        color_row.addWidget(self.color, 1)
        color_row.addWidget(pick)
        self.hold = HoldBox(cfg.point_hold_seconds)
        self.fast = QCheckBox("Fast mode (one model does everything: quicker, less smart)")
        self.fast.setChecked(cfg.fast_mode)
        self.think = QCheckBox("Let the brain think longer (smarter, slower)")
        self.think.setChecked(cfg.brain_think)
        self.speak = QCheckBox("Speak answers out loud")
        self.speak.setChecked(cfg.speak_answers)
        self.show_buddy = QCheckBox("Show the buddy next to my cursor all the time")
        self.show_buddy.setChecked(cfg.show_buddy)
        self.show_notch = QCheckBox("Show the status pill at the top of the screen")
        self.show_notch.setChecked(cfg.show_notch)

        form = QFormLayout()
        form.addRow("Look", self.theme)
        form.addRow("Brain", self.provider)
        form.addRow("Claude model", self.claude_model)
        form.addRow("Send pictures", self.image_sharing)
        form.addRow("Voice", self.voice)
        form.addRow("Local brain", self.brain)
        form.addRow("Screen reader", self.vision)
        form.addRow("Pointing model", self.grounding)
        form.addRow("Speech model", self.whisper)
        form.addRow("Hold to talk", self.hotkey)
        form.addRow("Buddy color", color_row)
        form.addRow("Point for", self.hold)

        note = QLabel("Brain, voice, models, colors, pointing time and the checkboxes apply right away.\n"
                      "Look, hotkey, speech model and the status pill need a restart.")
        note.setObjectName("status")
        note.setWordWrap(True)
        save = QPushButton("Save")
        save.setObjectName("send")
        save.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        if on_open_file:
            file_btn = QPushButton("Open config file")
            file_btn.clicked.connect(on_open_file)
            buttons.addWidget(file_btn)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(save)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        layout.addLayout(form)
        for box in (self.private, self.clicks, self.redact, self.fast, self.think, self.speak,
                    self.show_buddy, self.show_notch):
            layout.addWidget(box)
        layout.addWidget(note)
        layout.addLayout(buttons)

    def _pick_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self.color.text() or "#3B82F6"), self, "Buddy color")
        if chosen.isValid():
            self.color.setText(chosen.name())

    def apply(self):
        """Write the dialog's values into the config object and return it."""
        cfg = self.cfg
        cfg.theme = self.theme.currentText()
        cfg.brain_provider = self.provider.currentData()
        cfg.claude_model = self.claude_model.currentData()
        cfg.image_sharing = self.image_sharing.currentData()
        cfg.kokoro_voice = self.voice.currentData()
        cfg.private_mode = self.private.isChecked()
        cfg.allow_clicks = self.clicks.isChecked()
        cfg.redact_private = self.redact.isChecked()
        cfg.brain_model = self.brain.currentText().strip() or cfg.brain_model
        cfg.vision_model = self.vision.currentText().strip() or cfg.vision_model
        cfg.grounding_model = self.grounding.currentText().strip() or cfg.grounding_model
        cfg.whisper_model = self.whisper.currentText().strip() or cfg.whisper_model
        cfg.hotkey = self.hotkey.text().strip() or cfg.hotkey
        colour = QColor(self.color.text().strip())
        if colour.isValid():
            cfg.buddy_color = colour.name()
        cfg.point_hold_seconds = float(self.hold.value())
        cfg.fast_mode = self.fast.isChecked()
        cfg.brain_think = self.think.isChecked()
        cfg.speak_answers = self.speak.isChecked()
        cfg.show_buddy = self.show_buddy.isChecked()
        cfg.show_notch = self.show_notch.isChecked()
        return cfg


# --------------------------------------------------------------------------
# tray
# --------------------------------------------------------------------------

class Tray(QSystemTrayIcon):
    def __init__(self, on_toggle, on_settings, on_stop, on_quit, color: str = "#3B82F6",
                 theme: str = "modern"):
        super().__init__(make_icon(color, theme=theme))
        self.setToolTip("Days")
        menu = QMenu()
        self._actions = []
        for label, fn in (("Open chat", on_toggle), ("Settings…", on_settings),
                          ("Stop talking / cancel", on_stop), ("Quit", on_quit)):
            act = QAction(label, menu)
            act.triggered.connect(lambda _=False, f=fn: f())
            menu.addAction(act)
            self._actions.append(act)
        self.setContextMenu(menu)
        self.activated.connect(
            lambda reason: on_toggle() if reason == QSystemTrayIcon.ActivationReason.Trigger else None)
        self._menu = menu
        self.show()
