"""Render a contact sheet of the buddy and pointing animations, no screen needed.

    python scripts/render_preview.py preview.png [retro|modern]

Works headless (it forces Qt's offscreen backend), so you can run it anywhere to
see what the overlay looks like before wiring it to real coordinates.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PyQt6.QtCore import QPointF, QRectF, QSizeF, Qt  # noqa: E402
from PyQt6.QtGui import QColor, QFont, QImage, QPainter  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from days.overlay import ArrowAnim, PointAnim, Scene  # noqa: E402

W, H = 640, 360


def background() -> QImage:
    img = QImage(W, H, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor("#1f2937"))
    p = QPainter(img)
    p.fillRect(0, 0, W, 28, QColor("#111827"))
    p.fillRect(470, 300, 130, 36, QColor("#2563eb"))
    p.setPen(QColor("white"))
    p.setFont(QFont("Sans", 11))
    p.drawText(QRectF(470, 300, 130, 36), Qt.AlignmentFlag.AlignCenter, "Save")
    p.fillRect(30, 60, 260, 150, QColor("#374151"))
    p.drawText(QRectF(40, 70, 240, 30), Qt.AlignmentFlag.AlignLeft, "Untitled document")
    p.end()
    return img


def run_to(scene: Scene, cursor: QPointF, start: float, end: float) -> float:
    t = start
    while t < end:
        scene.tick(cursor, t)
        t += 1 / 60
    scene.tick(cursor, end)
    return end


def frame(scene: Scene) -> QImage:
    img = background()
    p = QPainter(img)
    scene.paint(p, QPointF(0, 0))
    p.end()
    return img


def build_sheet(theme: str = "modern") -> QImage:
    cursor = QPointF(120, 150)
    screen = QRectF(0, 0, W, H)
    frames: list[QImage] = []

    scene = Scene(theme=theme)
    t = run_to(scene, cursor, 0.0, 0.5)
    frames.append(frame(scene))                       # idle

    for state in ("listening", "thinking", "speaking"):
        scene.set_state(state)
        t = run_to(scene, cursor, t, t + 0.45)
        frames.append(frame(scene))
    scene.set_state("idle")

    scene.play([PointAnim(QPointF(535, 318), "Save button", 3.0, screen)])
    t = run_to(scene, cursor, t, t + 1.7)
    frames.append(frame(scene))                       # pointing, halo

    scene.clear()
    t = run_to(scene, cursor, t, t + 1.0)
    scene.play([PointAnim(QPointF(160, 135), "Document area", 3.0, screen, QSizeF(260, 150))])
    t = run_to(scene, cursor, t, t + 1.7)
    frames.append(frame(scene))                       # pointing with a box

    scene.clear()
    t = run_to(scene, cursor, t, t + 1.0)
    scene.play([ArrowAnim(QPointF(160, 100), QPointF(535, 318), "Your file", "Save here", 3.0, screen)])
    t = run_to(scene, cursor, t, t + 0.85)
    frames.append(frame(scene))                       # arrow drawing
    t = run_to(scene, cursor, t, t + 1.0)
    frames.append(frame(scene))                       # arrow done

    cols = 3
    rows = (len(frames) + cols - 1) // cols
    sheet = QImage(cols * W, rows * H, QImage.Format.Format_ARGB32_Premultiplied)
    sheet.fill(QColor("black"))
    p = QPainter(sheet)
    for i, img in enumerate(frames):
        p.drawImage((i % cols) * W, (i // cols) * H, img)
    p.end()
    return sheet


def main() -> int:
    app = QApplication.instance() or QApplication([])  # noqa: F841
    out = sys.argv[1] if len(sys.argv) > 1 else "preview.png"
    theme = sys.argv[2] if len(sys.argv) > 2 else "modern"
    build_sheet(theme).save(out)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
