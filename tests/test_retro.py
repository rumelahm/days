"""Retro theme: windows, pill, settings and the pixel overlay all build and draw."""
import pytest
from PyQt6.QtGui import QImage, QPainter, QColor

from days.config import Config
from days.panel import ChatPanel, NotchPill, SettingsDialog, make_icon
from days.overlay import Scene
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication([])


def test_default_theme_is_retro():
    assert Config().theme == "retro"


def test_retro_panel_messages(qapp):
    p = ChatPanel(theme="retro")
    p.add_note("hello")
    p.add_user("hi there")
    p.add_assistant("hey")
    assert p.plain_text().splitlines() == ["hello", "hi there", "hey"]
    p.clear_messages()
    assert p.plain_text() == ""
    got = []
    p.submitted.connect(lambda t, s: got.append((t, s)))
    p.input.setText("question")
    p.send_btn.click()
    assert got == [("question", False)]


@pytest.mark.parametrize("theme", ["retro", "modern"])
def test_pill_paints(qapp, theme):
    n = NotchPill(theme=theme)
    for state in ("idle", "listening", "thinking", "speaking"):
        n.set_state(state)
        n.set_text(state)
        assert not n.grab().isNull()


def test_icons(qapp):
    for theme in ("retro", "modern"):
        assert not make_icon("#3B82F6", 32, theme).isNull()


def test_settings_theme_and_hold(qapp):
    cfg = Config()
    d = SettingsDialog(cfg, [])
    d.theme.setCurrentText("modern")
    d.hold.setValue(4.0)
    d.apply()
    assert cfg.theme == "modern" and cfg.point_hold_seconds == 4.0


@pytest.mark.parametrize("state", ["idle", "listening", "thinking", "speaking"])
def test_retro_scene_draws_pixels(qapp, state):
    scene = Scene("#3B82F6", 3.5, True, "retro")
    scene.set_state(state)
    scene.tick(QPointF(100, 60), 0.0)
    scene.tick(QPointF(100, 60), 1.0)
    img = QImage(300, 200, QImage.Format.Format_ARGB32)
    img.fill(QColor(0, 0, 0, 0))
    p = QPainter(img)
    scene.paint(p, QPointF(0, 0))
    p.end()
    drawn = sum(1 for x in range(0, 300, 2) for y in range(0, 200, 2) if img.pixelColor(x, y).alpha() > 0)
    assert drawn > 10
