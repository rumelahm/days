import json
import math
import os
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from PyQt6.QtCore import QPointF, QRectF  # noqa: E402
from PyQt6.QtGui import QImage, QPainter  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from days.companion import Resolved  # noqa: E402
from days.config import Config  # noqa: E402
from days.overlay import (ArrowAnim, OverlayManager, PointAnim, Scene,  # noqa: E402
                                 label_rect, match_screen_index)
from days.screen import Capture, ImageFileGrabber  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def pump(app, condition, timeout=8.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def run(scene, cursor, start, end, step=1 / 60):
    t = start
    while t < end:
        scene.tick(cursor, t)
        t += step
    scene.tick(cursor, end)
    return end


def dist(a, b):
    return math.hypot(a.x() - b.x(), a.y() - b.y())


SCREEN = QRectF(0, 0, 1000, 800)


# ------------------------------ screen matching ---------------------------

def test_match_single_and_dpi_scaled():
    assert match_screen_index([(0, 0, 1536, 864, 1.25)], {"left": 0, "top": 0, "width": 1920, "height": 1080}) == 0


def test_match_two_identical_monitors_by_order():
    screens = [(1920, 0, 1920, 1080, 1.0), (0, 0, 1920, 1080, 1.0)]
    mons = [{"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 1920, "top": 0, "width": 1920, "height": 1080}]
    assert match_screen_index(screens, mons[0], mons) == 1     # leftmost -> screen at x=0
    assert match_screen_index(screens, mons[1], mons) == 0


def test_match_mixed_sizes_and_fallback():
    screens = [(0, 0, 1920, 1080, 1.0), (1920, 0, 1280, 1024, 1.0)]
    assert match_screen_index(screens, {"left": 1920, "top": 0, "width": 1280, "height": 1024}) == 1
    assert match_screen_index(screens, {"left": 0, "top": 0, "width": 3000, "height": 1700}) == 0


# ------------------------------ scene logic -------------------------------

def test_buddy_follows_cursor_then_settles_without_repainting():
    scene = Scene()
    cursor = QPointF(300, 300)
    t = run(scene, cursor, 0, 1.0)
    assert dist(scene.buddy_pos, cursor + scene.offset) < 1.5
    assert scene.tick(cursor, t + 0.016) in (True, False)      # one trailing frame is allowed
    scene.tick(cursor, t + 0.05)
    assert scene.tick(cursor, t + 0.1) is False               # now fully idle: no repaint needed


def test_point_animation_flies_holds_and_returns():
    scene = Scene(hold=1.0)
    cursor = QPointF(100, 100)
    t = run(scene, cursor, 0, 0.3)
    target = QPointF(700, 500)
    scene.play([PointAnim(target, "Save", 1.0, SCREEN)])
    t = run(scene, cursor, t, t + PointAnim.FLY + 0.5)
    assert dist(scene.buddy_pos, target) < 5                   # sitting on the target
    assert scene.busy
    t = run(scene, cursor, t, t + 0.5 + PointAnim.BACK + 0.3)
    assert not scene.busy
    assert dist(scene.buddy_pos, cursor + scene.offset) < 4    # back beside the cursor


def test_animations_run_in_order_and_clear_stops_them():
    scene = Scene(hold=0.2)
    cursor = QPointF(50, 50)
    a = PointAnim(QPointF(300, 300), "a", 0.2, SCREEN)
    b = ArrowAnim(QPointF(600, 100), QPointF(800, 600), "b1", "b2", 0.2, SCREEN)
    scene.play([a, b])
    t = run(scene, cursor, 0, 0.1)
    assert scene.current is a
    t = run(scene, cursor, t, a.duration + 0.1)
    assert scene.current is b
    scene.clear()
    assert not scene.busy


def test_label_stays_on_screen():
    r = label_rect(QPointF(5, 5), (100, 30), SCREEN, 30)
    assert r.left() >= 8 and r.top() >= 8
    r = label_rect(QPointF(995, 795), (100, 30), SCREEN, 30)
    assert r.right() <= 992 and r.bottom() <= 792
    r = label_rect(QPointF(500, 400), (100, 30), SCREEN, 30, "above")
    assert r.bottom() <= 400 - 30 + 0.1                       # above the anchor


def test_render_draws_buddy_only_near_cursor(qapp):
    scene = Scene()
    run(scene, QPointF(200, 150), 0, 1.0)
    img = QImage(600, 400, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QPainter(img)
    scene.paint(p, QPointF(0, 0))
    p.end()
    alpha = np.frombuffer(img.constBits().asstring(600 * 400 * 4), dtype=np.uint8).reshape(400, 600, 4)[:, :, 3]
    ys, xs = np.nonzero(alpha)
    assert len(xs) > 200
    assert 150 < xs.mean() < 270 and 120 < ys.mean() < 230
    assert alpha[350:, 450:].max() == 0                      # far corner untouched


def test_render_pointing_draws_halo_at_target(qapp):
    scene = Scene(hold=2.0)
    cursor = QPointF(50, 50)
    t = run(scene, cursor, 0, 0.2)
    scene.play([PointAnim(QPointF(450, 300), "Save", 2.0, QRectF(0, 0, 600, 400))])
    run(scene, cursor, t, t + 1.5)
    img = QImage(600, 400, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QPainter(img)
    scene.paint(p, QPointF(0, 0))
    p.end()
    alpha = np.frombuffer(img.constBits().asstring(600 * 400 * 4), dtype=np.uint8).reshape(400, 600, 4)[:, :, 3]
    assert alpha[280:320, 430:470].max() > 150               # ring/buddy at the target
    assert alpha[0:40, 0:200].max() == 0                     # nothing drawn at the old cursor spot top-left


def test_preview_script_renders(qapp, tmp_path):
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "render_preview.py"
    spec = importlib.util.spec_from_file_location("render_preview", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "sheet.png"
    mod.build_sheet().save(str(out))
    assert out.stat().st_size > 10_000


# ------------------------------ manager -----------------------------------

def test_manager_maps_capture_to_screen_and_queues_animations(qapp):
    manager = OverlayManager()
    try:
        assert len(manager.windows) == len(QApplication.screens())
        geo = QApplication.primaryScreen().geometry()
        dpr = QApplication.primaryScreen().devicePixelRatio()
        cap = Capture("", 1288, 728,
                      {"left": 0, "top": 0, "width": round(geo.width() * dpr), "height": round(geo.height() * dpr)})
        pos, rect = manager.locate(cap, (644, 364))
        assert abs(pos.x() - (geo.x() + geo.width() / 2)) < 1.5
        assert abs(pos.y() - (geo.y() + geo.height() / 2)) < 1.5
        manager.play(cap, [Resolved("point", "x", xy=(100, 100), box=(80, 80, 120, 120)),
                           Resolved("arrow", "a", "b", xy=(10, 10), xy2=(900, 600))])
        assert len(manager.scene.queue) == 2
        manager.clear()
        assert not manager.scene.busy
    finally:
        manager.shutdown()


# ------------------------------ whole app ---------------------------------

def scripted(steps):
    it = iter(steps)
    return lambda p: next(it)


@pytest.fixture
def controller(qapp, ollama, tmp_path):
    from days.app import Controller

    shot = tmp_path / "shot.png"
    Image.new("RGB", (1920, 1080), "#222").save(shot)

    def vision(p):
        content = p["messages"][-1]["content"]
        if "Locate this UI element" in content:
            return json.dumps({"point_2d": [900, 500]})
        return "A window with a Save button in the middle."

    ollama.responders["vision"] = vision
    ollama.responders["brain"] = lambda p: "Press the Save button. [POINT:Save button]"
    cfg = Config(ollama_url=ollama.url, brain_model="brain", vision_model="vision",
                 grounding_model="vision", tts_engine="none", point_hold_seconds=0.5,
                 agent_workspace=str(tmp_path / "ws"))
    ctl = Controller(cfg, qapp)
    ctl.companion.grabber = ImageFileGrabber(str(shot))
    yield ctl
    ctl.stop_everything(quiet=True)
    ctl.overlay.shutdown()


def log_text(ctl):
    return ctl.panel.plain_text()


def test_typed_question_shows_reply_and_starts_pointing(controller, qapp):
    controller.on_typed("how do I save?", True)
    assert pump(qapp, lambda: "Press the Save button." in log_text(controller))
    assert "[POINT" not in log_text(controller)
    assert pump(qapp, lambda: controller.overlay.scene.busy)
    assert pump(qapp, lambda: controller.panel.status.text() == "ready")


def test_typed_question_without_screen_skips_vision(controller, qapp, ollama):
    ollama.responders["brain"] = lambda p: "Paris."
    controller.on_typed("capital of France?", False)
    assert pump(qapp, lambda: "Paris." in log_text(controller))
    assert not any(r["model"] == "vision" for r in ollama.requests)


def test_hotkey_voice_flow(controller, qapp):
    class FakeRecorder:
        def start(self):
            self.started = True

        def stop(self):
            return np.zeros(16000, dtype="float32")

    class FakeTranscriber:
        def transcribe(self, audio):
            return "how do I save this"

    controller.recorder, controller.transcriber = FakeRecorder(), FakeTranscriber()
    controller.on_down()
    assert controller.recording and controller.overlay.scene.state == "listening"
    controller.on_up()
    assert pump(qapp, lambda: "Press the Save button." in log_text(controller))
    assert "how do I save this" in log_text(controller)


def test_voice_agent_flow(controller, qapp, ollama, tmp_path):
    ws = controller.cfg.workspace_path()
    (ws / "todo.txt").write_text("a\nb\nc\n")
    ollama.responders["brain"] = scripted([
        json.dumps({"tool": "read_file", "args": {"path": "todo.txt"}}),
        json.dumps({"tool": "write_file", "args": {"path": "count.txt", "content": "3 items"}}),
        json.dumps({"final": "Counted 3 items and saved them to count.txt."}),
    ])

    class FakeTranscriber:
        def transcribe(self, audio):
            return "Agent, count the lines in todo.txt"

    class FakeRecorder:
        def start(self):
            pass

        def stop(self):
            return np.zeros(16000, dtype="float32")

    controller.recorder, controller.transcriber = FakeRecorder(), FakeTranscriber()
    controller.on_down()
    controller.on_up()
    assert pump(qapp, lambda: "Counted 3 items" in log_text(controller))
    assert (ws / "count.txt").read_text() == "3 items"


def test_ollama_down_shows_friendly_error(controller, qapp):
    controller.client.base_url = "http://127.0.0.1:9"
    controller.client.timeout = 2
    controller.on_typed("hello", False)
    assert pump(qapp, lambda: "Can't reach Ollama" in log_text(controller))
    assert pump(qapp, lambda: controller.panel.status.text() == "ready")


def test_stop_cancels_pending_work(controller, qapp, ollama):
    def slow(p):
        time.sleep(0.6)
        return "too late"

    ollama.responders["brain"] = slow
    controller.on_typed("hello", False)
    time.sleep(0.1)
    controller.stop_everything()
    pump(qapp, lambda: False, timeout=1.2)
    assert "too late" not in log_text(controller)
    assert controller.overlay.scene.state == "idle"
