"""The retro look: palette, pixel bitmaps and a Win95/98-style stylesheet."""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QColor, QImage

from .config import data_dir

FACE = "#c0c0c0"
LIGHT = "#ffffff"
MID = "#808080"
DARK = "#404040"
NAVY = "#000080"
SKY = "#1084d0"
TIP = "#ffffe1"

# Classic arrow cursor. X = black outline, o = white fill.
ARROW = [
    "X",
    "XX",
    "XoX",
    "XooX",
    "XoooX",
    "XooooX",
    "XoooooX",
    "XooooooX",
    "XoooooooX",
    "XooooooooX",
    "XoooooooooX",
    "XoooooXXXXXX",
    "XooXooX",
    "XoX XooX",
    "XX  XooX",
    "X    XooX",
    "     XooX",
    "      XX",
]

CHECK = [
    "       X ",
    "      XX ",
    "X    XXX ",
    "XX  XXX  ",
    "XXXXXX   ",
    " XXXX    ",
    "  XX     ",
]

ARROW_DOWN = [
    "XXXXXXX",
    " XXXXX ",
    "  XXX  ",
    "   X   ",
]


def draw_bitmap(painter, rows: list[str], x: float, y: float, scale: float, palette: dict) -> None:
    """Paint a little ASCII bitmap, one square per character."""
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            colour = palette.get(ch)
            if colour is not None:
                painter.fillRect(QRectF(x + i * scale, y + j * scale, scale, scale), colour)


def _save_bitmap(rows: list[str], path: Path) -> None:
    img = QImage(len(rows[0]), len(rows), QImage.Format.Format_ARGB32)
    img.fill(QColor(0, 0, 0, 0))
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            if ch == "X":
                img.setPixelColor(i, j, QColor("black"))
    img.save(str(path))


def ensure_assets() -> Path:
    folder = data_dir() / "ui"
    folder.mkdir(parents=True, exist_ok=True)
    _save_bitmap(CHECK, folder / "check.png")
    _save_bitmap(ARROW_DOWN, folder / "arrow_down.png")
    return folder


def retro_stylesheet() -> str:
    assets = ensure_assets()
    check = (assets / "check.png").as_posix()
    down = (assets / "arrow_down.png").as_posix()
    raised = f"border-style: solid; border-width: 2px; border-color: {LIGHT} {DARK} {DARK} {LIGHT};"
    sunken = f"border-style: solid; border-width: 2px; border-color: {DARK} {LIGHT} {LIGHT} {DARK};"
    return f"""
QWidget {{ background: {FACE}; color: #000000; font-family: "MS Sans Serif", "Microsoft Sans Serif", Tahoma, "Segoe UI"; font-size: 12px; }}
QLabel {{ background: transparent; }}
QLabel#status {{ color: {DARK}; }}
QFrame#win {{ {raised} background: {FACE}; }}
QWidget#titlebar {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {NAVY}, stop:1 {SKY}); }}
QLabel#wtitle {{ color: white; font-weight: bold; background: transparent; }}
QLabel#wicon {{ background: transparent; }}
QPushButton {{ background: {FACE}; {raised} padding: 3px 12px; min-height: 16px; }}
QPushButton:pressed {{ border-color: {DARK} {LIGHT} {LIGHT} {DARK}; padding: 4px 11px 2px 13px; }}
QPushButton:disabled {{ color: {MID}; }}
QPushButton#send {{ font-weight: bold; }}
QPushButton#capbtn {{ padding: 0; min-width: 16px; max-width: 16px; min-height: 14px; max-height: 14px; font-weight: bold; font-size: 11px; }}
QLineEdit, QComboBox {{ background: #ffffff; {sunken} padding: 2px 3px; selection-background-color: {NAVY}; selection-color: white; }}
QScrollArea#log {{ background: #ffffff; {sunken} }}
QWidget#logbody {{ background: #ffffff; }}
QLabel#statusbar {{ border-style: solid; border-width: 1px; border-color: {MID} {LIGHT} {LIGHT} {MID}; padding: 1px 4px; color: #000000; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 13px; height: 13px; background: #ffffff; {sunken} }}
QCheckBox::indicator:checked {{ image: url({check}); }}
QComboBox::drop-down {{ width: 16px; {raised} background: {FACE}; }}
QComboBox::down-arrow {{ image: url({down}); width: 7px; height: 4px; }}
QComboBox QAbstractItemView {{ background: #ffffff; border: 1px solid #000000; selection-background-color: {NAVY}; selection-color: white; }}
QScrollBar:vertical {{ background: #dcdcdc; width: 16px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {FACE}; {raised} min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QDialog {{ background: {FACE}; }}
QToolTip {{ background: {TIP}; color: #000000; border: 1px solid #000000; }}
"""
