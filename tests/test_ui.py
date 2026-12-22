import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from days.config import Config  # noqa: E402
from days.panel import STYLE, ChatPanel, NotchPill, SettingsDialog  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_checkbox_indicator_is_styled():
    assert "QCheckBox::indicator" in STYLE and "checked" in STYLE


def test_panel_messages_and_clear(qapp):
    panel = ChatPanel()
    panel.add_user("hello")
    panel.add_assistant("hi there")
    panel.add_note("a note")
    assert panel.plain_text() == "hello\nhi there\na note"
    panel.clear_messages()
    assert panel.plain_text() == ""
    panel.add_user("again")
    assert panel.plain_text() == "again"


def test_panel_send_emits_text_and_screen_flag(qapp):
    panel = ChatPanel()
    got = []
    panel.submitted.connect(lambda t, s: got.append((t, s)))
    panel.input.setText("  question  ")
    panel.send_btn.click()
    panel.screen_box.setChecked(True)
    panel.input.setText("again")
    panel.send_btn.click()
    panel.input.setText("   ")
    panel.send_btn.click()
    assert got == [("question", False), ("again", True)]


def test_notch_text_state_and_position(qapp):
    pill = NotchPill()
    idle_width = pill.width()
    pill.set_text("looking at your screen")
    assert pill.width() > idle_width and pill.width() <= 380
    pill.set_text("ready")
    assert pill.width() == idle_width
    pill.set_state("thinking")
    assert pill._timer.isActive()
    pill.set_state("idle")
    assert not pill._timer.isActive()
    geo = QApplication.primaryScreen().geometry()
    assert abs(pill.geometry().center().x() - geo.center().x()) <= 2
    assert pill.y() == geo.y() + 6


def test_notch_click_emits(qapp):
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtTest import QTest

    pill = NotchPill()
    hits = []
    pill.clicked.connect(lambda: hits.append(1))
    QTest.mouseClick(pill, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    assert hits == [1]


def test_settings_dialog_applies_values(qapp):
    cfg = Config()
    dialog = SettingsDialog(cfg, ["qwen3:8b", "llama3.2:3b"])
    dialog.brain.setCurrentText("qwen3:8b")
    dialog.fast.setChecked(True)
    dialog.speak.setChecked(False)
    dialog.hold.setValue(5.5)
    dialog.color.setText("#22c55e")
    dialog.hotkey.setText("ctrl+shift")
    dialog.apply()
    assert cfg.brain_model == "qwen3:8b" and cfg.fast_mode and not cfg.speak_answers
    assert cfg.point_hold_seconds == 5.5 and cfg.buddy_color == "#22c55e"
    assert cfg.hotkey == "ctrl+shift"


def test_settings_dialog_ignores_bad_color_and_blank_models(qapp):
    cfg = Config()
    dialog = SettingsDialog(cfg, [])
    dialog.color.setText("not a colour")
    dialog.brain.setCurrentText("   ")
    dialog.apply()
    assert cfg.buddy_color == "#3B82F6" and cfg.brain_model == "qwen3:30b-a3b"
