"""The cursor buddy and on-screen pointing, drawn with PyQt6.

One transparent, click-through window per monitor.  A single `Scene` holds the
buddy and the current animation; every window just paints the part of the scene
that falls on its monitor, so nothing special is needed for multi-monitor setups.
"""
from __future__ import annotations

import math
import time

from PyQt6.QtCore import QObject, QPointF, QRect, QRectF, QSizeF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (QBrush, QColor, QCursor, QFont, QFontMetrics, QPainter,
                         QPainterPath, QPen, QPolygonF, QRadialGradient)
from PyQt6.QtWidgets import QApplication, QWidget

from .theme import ARROW, draw_bitmap


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def ease(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2


def lerp(a: QPointF, b: QPointF, t: float) -> QPointF:
    return QPointF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t)


def match_screen_index(screens: list[tuple], monitor: dict, monitors: list[dict] | None = None,
                       tol: int = 2) -> int:
    """Find which Qt screen is the same display as a captured monitor.

    `screens` holds (x, y, width, height, dpr) in Qt's logical pixels;
    `monitor` is the captured monitor in physical pixels.
    """
    def physical(s):
        return s[2] * s[4], s[3] * s[4]

    candidates = [
        i for i, s in enumerate(screens)
        if abs(physical(s)[0] - monitor["width"]) <= tol * max(1.0, s[4])
        and abs(physical(s)[1] - monitor["height"]) <= tol * max(1.0, s[4])
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        same = sorted(
            (m for m in (monitors or [monitor])
             if m["width"] == monitor["width"] and m["height"] == monitor["height"]),
            key=lambda m: (m["left"], m["top"]),
        )
        rank = same.index(monitor) if monitor in same else 0
        ordered = sorted(candidates, key=lambda i: (screens[i][0], screens[i][1]))
        return ordered[min(rank, len(ordered) - 1)]
    aspect = monitor["width"] / monitor["height"]
    return min(range(len(screens)), key=lambda i: abs(screens[i][2] / screens[i][3] - aspect))


# --------------------------------------------------------------------------
# animations
# --------------------------------------------------------------------------

def _font(size: int = 11, bold: bool = True) -> QFont:
    font = QFont("Segoe UI", size)
    font.setBold(bold)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    return font


def label_rect(anchor: QPointF, size: tuple[float, float], bounds: QRectF, clearance: float,
               prefer: str = "above") -> QRectF:
    """Where a label goes: centred above (or below) the anchor, flipped if it would leave the screen."""
    w, h = size
    x = clamp(anchor.x() - w / 2, bounds.left() + 8, bounds.right() - w - 8)
    above = anchor.y() - clearance - h
    below = anchor.y() + clearance
    y = above if prefer == "above" else below
    if y < bounds.top() + 8:
        y = below
    elif y + h > bounds.bottom() - 8:
        y = above
    y = clamp(y, bounds.top() + 8, bounds.bottom() - h - 8)
    return QRectF(x, y, w, h)


def draw_label(p: QPainter, text: str, anchor: QPointF, bounds: QRectF, alpha: float,
               accent: QColor, clearance: float = 30.0, prefer: str = "above") -> None:
    if not text or alpha <= 0.01:
        return
    p.save()
    p.setFont(_font(11))
    metrics = QFontMetrics(p.font())
    text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, 320)
    w = metrics.horizontalAdvance(text) + 24
    h = metrics.height() + 14
    rect = label_rect(anchor, (w, h), bounds, clearance, prefer)
    p.setOpacity(alpha)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(15, 23, 42, 230))
    p.drawRoundedRect(rect, h / 2, h / 2)
    p.setPen(QPen(accent, 1.5))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(rect, h / 2, h / 2)
    p.setPen(QColor("white"))
    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    p.restore()


def draw_label_retro(p: QPainter, text: str, anchor: QPointF, bounds: QRectF, alpha: float,
                     clearance: float = 30.0, prefer: str = "above") -> None:
    """A classic yellow tooltip."""
    if not text or alpha <= 0.01:
        return
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    font = QFont("MS Sans Serif", 9)
    font.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
    p.setFont(font)
    metrics = QFontMetrics(font)
    text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, 300)
    w = metrics.horizontalAdvance(text) + 14
    h = metrics.height() + 8
    rect = label_rect(anchor, (w, h), bounds, clearance, prefer).toAlignedRect()
    p.setOpacity(alpha)
    p.fillRect(rect.translated(3, 3), QColor(0, 0, 0, 90))
    p.fillRect(rect, QColor("#ffffe1"))
    p.setPen(QPen(QColor("black"), 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(rect.adjusted(0, 0, -1, -1))
    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    p.restore()


def snap(pt: QPointF, grid: float = 4.0) -> QPointF:
    return QPointF(round(pt.x() / grid) * grid, round(pt.y() / grid) * grid)


class PointAnim:
    """Buddy flies to a spot, a halo pulses there, buddy flies home."""

    FLY = 0.65
    BACK = 0.55

    def __init__(self, target: QPointF, label: str, hold: float, screen_rect: QRectF,
                 box_size: QSizeF | None = None):
        self.target, self.label, self.hold = target, label, hold
        self.screen_rect, self.box_size = screen_rect, box_size
        self.duration = self.FLY + hold + self.BACK

    def buddy(self, t: float, start: QPointF, home: QPointF) -> QPointF:
        if t < self.FLY:
            return lerp(start, self.target, ease(t / self.FLY))
        if t < self.FLY + self.hold:
            bob = math.sin((t - self.FLY) * 5.0) * 2.0
            return QPointF(self.target.x() + bob, self.target.y() + bob)
        return lerp(self.target, home, ease((t - self.FLY - self.hold) / self.BACK))

    def bounds(self) -> QRectF:
        m = 200
        return QRectF(self.target.x() - m, self.target.y() - m, 2 * m + 340, 2 * m + 80)

    def paint(self, p: QPainter, t: float, accent: QColor, retro: bool = False) -> None:
        appear = clamp((t - self.FLY * 0.6) / 0.35, 0, 1)
        fade = 1 - clamp((t - self.FLY - self.hold) / 0.35, 0, 1)
        alpha = appear * fade
        if alpha <= 0.01:
            return
        if retro:
            self._paint_retro(p, t, alpha)
            return
        cx, cy = self.target.x(), self.target.y()
        p.save()
        pulse = ((t - self.FLY * 0.6) % 1.3) / 1.3
        if self.box_size and self.box_size.width() >= 8 and self.box_size.height() >= 8:
            w = clamp(self.box_size.width() + 16, 36, 460)
            h = clamp(self.box_size.height() + 16, 36, 300)
            grow = 6 * math.sin(pulse * math.pi)
            rect = QRectF(cx - w / 2 - grow, cy - h / 2 - grow, w + 2 * grow, h + 2 * grow)
            glow = QColor(accent)
            glow.setAlphaF(0.20 * alpha)
            p.setPen(QPen(glow, 9))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect, 10, 10)
            ring = QColor(accent)
            ring.setAlphaF(0.95 * alpha)
            p.setPen(QPen(ring, 3))
            p.drawRoundedRect(rect, 10, 10)
        else:
            for k in range(3):
                phase = (pulse + k / 3.0) % 1.0
                radius = 16 + 46 * phase
                color = QColor(accent)
                color.setAlphaF(0.65 * (1 - phase) * alpha)
                p.setPen(QPen(color, 3))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), radius, radius)
            core = QColor(accent)
            core.setAlphaF(0.95 * alpha)
            p.setPen(QPen(core, 3.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), 17, 17)
        p.restore()
        clearance = 66.0
        if self.box_size and self.box_size.height() >= 8:
            clearance = clamp(self.box_size.height() + 16, 36, 300) / 2 + 22
        draw_label(p, self.label, self.target, self.screen_rect, alpha, accent, clearance, "above")

    def _paint_retro(self, p: QPainter, t: float, alpha: float) -> None:
        """A marching-ants selection box with square handles, like an old paint program."""
        cx, cy = self.target.x(), self.target.y()
        w, h = 64.0, 64.0
        if self.box_size and self.box_size.width() >= 8 and self.box_size.height() >= 8:
            w = clamp(self.box_size.width() + 12, 40, 460)
            h = clamp(self.box_size.height() + 12, 40, 300)
        grow = 0.35 + 0.65 * ease((t - self.FLY * 0.5) / 0.25)
        w, h = w * grow, h * grow
        rect = QRectF(cx - w / 2, cy - h / 2, w, h).toAlignedRect()
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setOpacity(alpha)
        p.setBrush(Qt.BrushStyle.NoBrush)
        white = QPen(QColor("white"), 2)
        p.setPen(white)
        p.drawRect(rect)
        ants = QPen(QColor("black"), 2)
        ants.setStyle(Qt.PenStyle.CustomDashLine)
        ants.setDashPattern([3, 3])
        ants.setDashOffset(t * 14)
        p.setPen(ants)
        p.drawRect(rect)
        size = 7
        for x in (rect.left(), rect.center().x(), rect.right()):
            for y in (rect.top(), rect.center().y(), rect.bottom()):
                if x == rect.center().x() and y == rect.center().y():
                    continue
                handle = QRectF(x - size // 2, y - size // 2, size, size).toAlignedRect()
                p.fillRect(handle, QColor("white"))
                p.setPen(QPen(QColor("black"), 1))
                p.drawRect(handle.adjusted(0, 0, -1, -1))
        p.restore()
        draw_label_retro(p, self.label, self.target, self.screen_rect, alpha, h / 2 + 16, "above")


class ArrowAnim:
    """Buddy flies to the start, draws an arrow to the end, then goes home."""

    FLY = 0.5
    DRAW = 0.75
    BACK = 0.55

    def __init__(self, p1: QPointF, p2: QPointF, label1: str, label2: str, hold: float,
                 screen_rect: QRectF):
        self.p1, self.p2, self.label1, self.label2 = p1, p2, label1, label2
        self.hold, self.screen_rect = hold, screen_rect
        self.duration = self.FLY + self.DRAW + hold + self.BACK

    def _curve(self, s: float) -> QPointF:
        dx, dy = self.p2.x() - self.p1.x(), self.p2.y() - self.p1.y()
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        bend = min(60.0, length * 0.12)
        cx = (self.p1.x() + self.p2.x()) / 2 + nx * bend
        cy = (self.p1.y() + self.p2.y()) / 2 + ny * bend
        a = (1 - s) ** 2
        b = 2 * (1 - s) * s
        c = s ** 2
        return QPointF(a * self.p1.x() + b * cx + c * self.p2.x(),
                       a * self.p1.y() + b * cy + c * self.p2.y())

    def buddy(self, t: float, start: QPointF, home: QPointF) -> QPointF:
        if t < self.FLY:
            return lerp(start, self.p1, ease(t / self.FLY))
        if t < self.FLY + self.DRAW:
            return self._curve(ease((t - self.FLY) / self.DRAW))
        if t < self.FLY + self.DRAW + self.hold:
            return QPointF(self.p2)
        return lerp(self.p2, home, ease((t - self.FLY - self.DRAW - self.hold) / self.BACK))

    def bounds(self) -> QRectF:
        left, right = min(self.p1.x(), self.p2.x()), max(self.p1.x(), self.p2.x())
        top, bottom = min(self.p1.y(), self.p2.y()), max(self.p1.y(), self.p2.y())
        return QRectF(left - 120, top - 120, right - left + 560, bottom - top + 280)

    def _paint_retro(self, p: QPainter, progress: float, fade: float) -> None:
        points = [snap(self._curve(progress * i / 40.0)) for i in range(41)]
        path = QPainterPath(points[0])
        for pt in points[1:]:
            path.lineTo(pt)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setOpacity(fade)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("black"), 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap,
                      Qt.PenJoinStyle.MiterJoin))
        p.drawPath(path)
        p.setPen(QPen(QColor("white"), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap,
                      Qt.PenJoinStyle.MiterJoin))
        p.drawPath(path)
        tip, prev = points[-1], points[-5]
        angle = math.atan2(tip.y() - prev.y(), tip.x() - prev.x())

        def head(length: float, spread: float, back: float = 0.0) -> QPolygonF:
            bx = tip.x() - back * math.cos(angle)
            by = tip.y() - back * math.sin(angle)
            return QPolygonF([
                QPointF(bx, by),
                QPointF(bx - length * math.cos(angle - spread), by - length * math.sin(angle - spread)),
                QPointF(bx - length * math.cos(angle + spread), by - length * math.sin(angle + spread)),
            ])

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("black"))
        p.drawPolygon(head(30, 0.5))
        p.setBrush(QColor("white"))
        p.drawPolygon(head(18, 0.5, 5))
        start = QRectF(self.p1.x() - 6, self.p1.y() - 6, 12, 12).toAlignedRect()
        p.fillRect(start, QColor("black"))
        p.fillRect(start.adjusted(2, 2, -2, -2), QColor("white"))
        p.restore()
        draw_label_retro(p, self.label1, self.p1, self.screen_rect, fade, 18.0, "above")
        if progress > 0.9:
            draw_label_retro(p, self.label2, self.p2, self.screen_rect, fade, 36.0, "below")

    def paint(self, p: QPainter, t: float, accent: QColor, retro: bool = False) -> None:
        progress = ease((t - self.FLY) / self.DRAW)
        fade = 1 - clamp((t - self.FLY - self.DRAW - self.hold) / 0.35, 0, 1)
        if progress <= 0 or fade <= 0.01:
            return
        if retro:
            self._paint_retro(p, progress, fade)
            return
        points = [self._curve(progress * i / 40.0) for i in range(41)]
        path = QPainterPath(points[0])
        for pt in points[1:]:
            path.lineTo(pt)
        p.save()
        glow = QColor(accent)
        glow.setAlphaF(0.22 * fade)
        p.setPen(QPen(glow, 11, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(path)
        line = QColor(accent)
        line.setAlphaF(fade)
        p.setPen(QPen(line, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)
        # arrow head
        tip, prev = points[-1], points[-4]
        angle = math.atan2(tip.y() - prev.y(), tip.x() - prev.x())
        head = QPolygonF([
            tip,
            QPointF(tip.x() - 20 * math.cos(angle - 0.45), tip.y() - 20 * math.sin(angle - 0.45)),
            QPointF(tip.x() - 20 * math.cos(angle + 0.45), tip.y() - 20 * math.sin(angle + 0.45)),
        ])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(line)
        p.drawPolygon(head)
        p.drawEllipse(self.p1, 6, 6)
        p.restore()
        draw_label(p, self.label1, self.p1, self.screen_rect, fade, accent, 16.0, "above")
        if progress > 0.9:
            draw_label(p, self.label2, self.p2, self.screen_rect, fade, accent, 34.0, "below")


def _pen_path(points: list[QPointF], progress: float) -> tuple[QPainterPath, QPointF]:
    """Path along `points` up to `progress` (0-1) of its length, and the pen tip."""
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.hypot(b.x() - a.x(), b.y() - a.y()))
    total = lengths[-1] or 1.0
    goal = clamp(progress, 0, 1) * total
    path = QPainterPath(points[0])
    tip = QPointF(points[0])
    for i in range(1, len(points)):
        if lengths[i] <= goal:
            path.lineTo(points[i])
            tip = QPointF(points[i])
            continue
        seg = lengths[i] - lengths[i - 1] or 1.0
        tip = lerp(points[i - 1], points[i], (goal - lengths[i - 1]) / seg)
        path.lineTo(tip)
        break
    return path, tip


def _stroke_pens(accent: QColor, alpha: float, retro: bool, width: float = 4.0):
    if retro:
        under = QPen(QColor(0, 0, 0, int(255 * alpha)), width + 3, Qt.PenStyle.SolidLine,
                     Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        over = QColor(accent)
        over.setAlphaF(alpha)
        top = QPen(over, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        return under, top
    glow = QColor(accent)
    glow.setAlphaF(0.22 * alpha)
    under = QPen(glow, width + 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    line = QColor(accent)
    line.setAlphaF(alpha)
    top = QPen(line, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    return under, top


def _sub_points(points: list[QPointF], a: float, b: float) -> list[QPointF]:
    """The part of a polyline between fractions a and b (0-1) of its length."""
    lengths = [0.0]
    for p0, p1 in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.hypot(p1.x() - p0.x(), p1.y() - p0.y()))
    total = lengths[-1] or 1.0
    ga, gb = clamp(a, 0, 1) * total, clamp(b, 0, 1) * total

    def at(g):
        for i in range(1, len(points)):
            if lengths[i] >= g:
                seg = lengths[i] - lengths[i - 1] or 1.0
                return lerp(points[i - 1], points[i], (g - lengths[i - 1]) / seg)
        return QPointF(points[-1])

    out = [at(ga)]
    out += [QPointF(points[i]) for i in range(len(points)) if ga < lengths[i] < gb]
    out.append(at(gb))
    return out


def _marker_pen(color: QColor, alpha: float, width: float) -> QPen:
    c = QColor(color)
    c.setAlphaF(clamp(alpha, 0, 1))
    return QPen(c, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)


class MarkerAnim:
    """Buddy flies over leaving a fading marker trail, then circles the element like a marker pen."""

    FLY = 0.55
    DRAW = 0.6
    BACK = 0.45
    TRAIL_FADE = 0.45
    TAIL = 0.45            # how much of the flight path the trail shows behind the buddy

    def __init__(self, target: QPointF, label: str, hold: float, screen_rect: QRectF,
                 box_size: QSizeF | None = None):
        self.target, self.label, self.hold, self.screen_rect = target, label, hold, screen_rect
        rx, ry = 30.0, 22.0
        if box_size and box_size.width() >= 6 and box_size.height() >= 6:
            rx = clamp(box_size.width() / 2 + 12, 18, 380)
            ry = clamp(box_size.height() / 2 + 10, 14, 260)
        self.rx, self.ry = rx, ry
        # Wide or big targets (a line or paragraph of text) get a rounded-rectangle loop that
        # hugs the block; small things like buttons and icons get an oval.
        boxy = rx > 2.2 * ry or (rx > 90 and ry > 40)
        n = 5.0 if boxy else 2.0                                  # superellipse exponent
        if boxy:
            rx, ry = rx + 4, ry + 4
            self.rx, self.ry = rx, ry
        self.points = []
        steps = 96 if boxy else 72
        for i in range(steps + 1):
            a = -2.3 + (2 * math.pi * 1.1) * i / steps          # a little overshoot, like a real pen
            wobble = 1 + 0.03 * math.sin(a * 3 + 0.7) + 0.04 * (i / steps)
            c, s = math.cos(a), math.sin(a)
            cx = math.copysign(abs(c) ** (2 / n), c)
            sy = math.copysign(abs(s) ** (2 / n), s)
            self.points.append(QPointF(target.x() + rx * wobble * cx,
                                       target.y() + ry * wobble * sy))
        self.flight: list[QPointF] | None = None
        self.duration = self.FLY + self.DRAW + hold + self.BACK

    def _make_flight(self, start: QPointF) -> None:
        end = self.points[0]
        dx, dy = end.x() - start.x(), end.y() - start.y()
        length = math.hypot(dx, dy) or 1.0
        bend = min(90.0, length * 0.2)
        cx = (start.x() + end.x()) / 2 - dy / length * bend
        cy = (start.y() + end.y()) / 2 + dx / length * bend
        self.flight = []
        for i in range(41):
            s = i / 40
            a, b, c = (1 - s) ** 2, 2 * (1 - s) * s, s * s
            self.flight.append(QPointF(a * start.x() + b * cx + c * end.x(),
                                       a * start.y() + b * cy + c * end.y()))

    def buddy(self, t: float, start: QPointF, home: QPointF) -> QPointF:
        if self.flight is None:
            self._make_flight(start)
        if t < self.FLY:
            return _pen_path(self.flight, ease(t / self.FLY))[1]
        if t < self.FLY + self.DRAW:
            return _pen_path(self.points, ease((t - self.FLY) / self.DRAW))[1]
        if t < self.FLY + self.DRAW + self.hold:
            return QPointF(self.points[-1])
        return lerp(self.points[-1], home, ease((t - self.FLY - self.DRAW - self.hold) / self.BACK))

    def bounds(self) -> QRectF:
        b = QRectF(self.target.x() - self.rx * 1.3 - 180, self.target.y() - self.ry * 1.3 - 60,
                   self.rx * 2.6 + 360, self.ry * 2.6 + 120)
        if self.flight:
            xs = [p.x() for p in self.flight]
            ys = [p.y() for p in self.flight]
            b = b.united(QRectF(min(xs) - 20, min(ys) - 20, max(xs) - min(xs) + 40, max(ys) - min(ys) + 40))
        return b

    def _paint_trail(self, p: QPainter, t: float, accent: QColor) -> None:
        if not self.flight or t >= self.FLY + self.TRAIL_FADE:
            return
        head = ease(min(t, self.FLY) / self.FLY)
        fade = 1 - clamp((t - self.FLY) / self.TRAIL_FADE, 0, 1)
        tail = max(0.0, head - self.TAIL)
        pieces = 14
        for k in range(pieces):                     # thin and faint at the tail, bold at the head
            a = tail + (head - tail) * k / pieces
            b = tail + (head - tail) * (k + 1) / pieces
            if b - a <= 1e-4:
                continue
            w = (k + 1) / pieces
            pts = _sub_points(self.flight, a, b)
            path = QPainterPath(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            p.setPen(_marker_pen(accent, 0.75 * w * fade, 1.2 + 3.8 * w))
            p.drawPath(path)

    def paint(self, p: QPainter, t: float, accent: QColor, retro: bool = False) -> None:
        p.save()
        p.setBrush(Qt.BrushStyle.NoBrush)
        self._paint_trail(p, t, accent)
        progress = ease((t - self.FLY) / self.DRAW)
        fade = 1 - clamp((t - self.FLY - self.DRAW - self.hold) / 0.35, 0, 1)
        if progress > 0 and fade > 0.01:
            path, _tip = _pen_path(self.points, progress)
            p.setPen(_marker_pen(accent, 0.18 * fade, 12))     # soft highlighter halo
            p.drawPath(path)
            p.setPen(_marker_pen(accent, 0.92 * fade, 4.5))    # the marker line
            p.drawPath(path)
        p.restore()
        if progress > 0.85 and fade > 0.01 and self.label:
            if retro:
                draw_label_retro(p, self.label, self.target, self.screen_rect, fade, self.ry + 16, "above")
            else:
                draw_label(p, self.label, self.target, self.screen_rect, fade, accent, self.ry + 18, "above")


class CircleAnim:
    """Buddy flies over and draws a hand-drawn loop around an element."""

    FLY = 0.5
    DRAW = 0.7
    BACK = 0.5

    def __init__(self, target: QPointF, label: str, hold: float, screen_rect: QRectF,
                 box_size: QSizeF | None = None):
        self.target, self.label, self.hold, self.screen_rect = target, label, hold, screen_rect
        w, h = 70.0, 46.0
        if box_size and box_size.width() >= 8 and box_size.height() >= 8:
            w = clamp(box_size.width() * 0.62 + 16, 30, 380)
            h = clamp(box_size.height() * 0.62 + 14, 22, 260)
        self.rx, self.ry = w, h
        self.points = []
        steps = 64
        for i in range(steps + 1):
            a = -2.3 + (2 * math.pi * 1.12) * i / steps        # a little overshoot, like a pen
            wobble = 1 + 0.05 * math.sin(a * 3 + 0.7) + 0.03 * (i / steps)
            self.points.append(QPointF(target.x() + self.rx * wobble * math.cos(a),
                                       target.y() + self.ry * wobble * math.sin(a)))
        self.duration = self.FLY + self.DRAW + hold + self.BACK

    def buddy(self, t: float, start: QPointF, home: QPointF) -> QPointF:
        if t < self.FLY:
            return lerp(start, self.points[0], ease(t / self.FLY))
        if t < self.FLY + self.DRAW:
            return _pen_path(self.points, ease((t - self.FLY) / self.DRAW))[1]
        if t < self.FLY + self.DRAW + self.hold:
            return QPointF(self.points[-1])
        return lerp(self.points[-1], home, ease((t - self.FLY - self.DRAW - self.hold) / self.BACK))

    def bounds(self) -> QRectF:
        return QRectF(self.target.x() - self.rx * 1.2 - 180, self.target.y() - self.ry * 1.2 - 60,
                      self.rx * 2.4 + 360, self.ry * 2.4 + 120)

    def paint(self, p: QPainter, t: float, accent: QColor, retro: bool = False) -> None:
        progress = ease((t - self.FLY) / self.DRAW)
        fade = 1 - clamp((t - self.FLY - self.DRAW - self.hold) / 0.35, 0, 1)
        if progress <= 0 or fade <= 0.01:
            return
        path, _tip = _pen_path(self.points, progress)
        under, top = _stroke_pens(accent, fade, retro)
        p.save()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(under)
        p.drawPath(path)
        p.setPen(top)
        p.drawPath(path)
        p.restore()
        if progress > 0.9:
            if retro:
                draw_label_retro(p, self.label, self.target, self.screen_rect, fade, self.ry + 18, "above")
            else:
                draw_label(p, self.label, self.target, self.screen_rect, fade, accent, self.ry + 20, "above")


class DrawAnim:
    """Buddy sketches a line drawing (strokes on a 0-100 grid) next to the cursor."""

    FLY = 0.35
    BACK = 0.5
    SPEED = 520.0          # pixels of line per second

    def __init__(self, strokes: list, caption: str, origin: QPointF, size: float, hold: float,
                 screen_rect: QRectF):
        self.caption, self.screen_rect = caption, screen_rect
        self.size = size
        x = clamp(origin.x(), screen_rect.left() + 12, screen_rect.right() - size - 12)
        y = clamp(origin.y(), screen_rect.top() + 12, screen_rect.bottom() - size - 40)
        self.box = QRectF(x, y, size, size)
        self.strokes = [[QPointF(x + px / 100 * size, y + py / 100 * size) for px, py in s]
                        for s in strokes]
        # each stroke gets time in proportion to its length, plus a short pen lift
        self.times = []
        cursor = self.FLY
        for s in self.strokes:
            length = sum(math.hypot(b.x() - a.x(), b.y() - a.y()) for a, b in zip(s, s[1:]))
            dur = clamp(length / self.SPEED, 0.12, 1.4)
            self.times.append((cursor, dur))
            cursor += dur + 0.08
        self.draw_end = cursor
        self.hold = hold + 2.0
        self.duration = self.draw_end + self.hold + self.BACK

    def _state(self, t: float):
        """(index of stroke being drawn, its progress) at time t."""
        for i, (start, dur) in enumerate(self.times):
            if t < start + dur:
                return i, clamp((t - start) / dur, 0, 1)
        return len(self.strokes), 1.0

    def buddy(self, t: float, start: QPointF, home: QPointF) -> QPointF:
        first = self.strokes[0][0]
        if t < self.FLY:
            return lerp(start, first, ease(t / self.FLY))
        if t < self.draw_end:
            i, prog = self._state(t)
            if i >= len(self.strokes):
                return QPointF(self.strokes[-1][-1])
            s_start, _ = self.times[i]
            if t < s_start:          # pen lift: glide to the next stroke
                prev = self.strokes[i - 1][-1] if i else first
                return lerp(prev, self.strokes[i][0], ease((t - (s_start - 0.08)) / 0.08))
            return _pen_path(self.strokes[i], prog)[1]
        if t < self.draw_end + self.hold:
            return QPointF(self.strokes[-1][-1])
        return lerp(self.strokes[-1][-1], home, ease((t - self.draw_end - self.hold) / self.BACK))

    def bounds(self) -> QRectF:
        return self.box.adjusted(-200, -60, 200, 80)

    def paint(self, p: QPainter, t: float, accent: QColor, retro: bool = False) -> None:
        fade = 1 - clamp((t - self.draw_end - self.hold) / 0.4, 0, 1)
        if t < self.FLY or fade <= 0.01:
            return
        i, prog = self._state(t)
        under, top = _stroke_pens(accent, fade, retro, 4.0)
        paths = []
        for k, s in enumerate(self.strokes):
            if k < i:
                paths.append(_pen_path(s, 1.0)[0])
            elif k == i:
                s_start, _ = self.times[k]
                if t >= s_start:
                    paths.append(_pen_path(s, prog)[0])
        p.save()
        p.setBrush(Qt.BrushStyle.NoBrush)
        for pen in (under, top):
            p.setPen(pen)
            for path in paths:
                p.drawPath(path)
        p.restore()
        if t >= self.draw_end and self.caption:
            anchor = QPointF(self.box.center().x(), self.box.bottom())
            if retro:
                draw_label_retro(p, self.caption, anchor, self.screen_rect, fade, 14.0, "below")
            else:
                draw_label(p, self.caption, anchor, self.screen_rect, fade, accent, 14.0, "below")


# --------------------------------------------------------------------------
# the whiteboard
# --------------------------------------------------------------------------

BOARD_COLORS = {
    "modern": {"ink": "#E5E7EB", "gray": "#94A3B8", "red": "#F87171", "green": "#4ADE80",
               "orange": "#FB923C", "purple": "#C084FC", "blue": "#60A5FA"},
    "retro": {"ink": "#000000", "gray": "#606060", "red": "#C00000", "green": "#008000",
              "orange": "#C86400", "purple": "#800080", "blue": "#0000C0"},
}


class Board:
    """A see-through panel Claude draws explanations on, item by item, in time with the voice."""

    PEN = 140.0           # board units per second
    TEXT_FADE = 0.35
    LIFETIME = 120.0      # disappears on its own after this long without new drawing

    def __init__(self, rect: QRectF, retro: bool):
        self.rect = rect
        self.retro = retro
        self.items: list[tuple[float, list, list]] = []   # (start, marks, durations)
        self.opened = None
        self.last_add = 0.0
        self.pinned = False      # "pin the board": stays until "close the board"
        self.stale = False       # a new question started; the next drawing replaces this board

    def clear(self) -> None:
        self.items = []

    def add(self, marks: list, now: float) -> float:
        """Queue a group of marks to draw; returns when it will be finished."""
        start = max(now, self.end_time())
        durs = []
        for m in marks:
            if m.kind == "stroke":
                length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(m.points, m.points[1:]))
                durs.append(clamp(length / self.PEN, 0.08, 1.1))
            elif m.kind == "text":
                durs.append(0.12)
            else:
                durs.append(0.0)
        self.items.append((start, marks, durs))
        self.last_add = now
        if self.opened is None:
            self.opened = now
        return start + sum(durs)

    def end_time(self) -> float:
        if not self.items:
            return 0.0
        start, _m, durs = self.items[-1]
        return start + sum(durs)

    def expired(self, now: float) -> bool:
        if self.pinned:
            return False
        return bool(self.last_add) and now - max(self.last_add, self.end_time()) > self.LIFETIME

    def to_screen(self, pt) -> QPointF:
        s = self.rect.width() / 100.0
        pad_top = 26.0 if self.retro else 10.0
        return QPointF(self.rect.left() + pt[0] * s, self.rect.top() + pad_top + pt[1] * s)

    def pen_tip(self, now: float) -> QPointF | None:
        """Where the pen is right now, for the buddy to follow."""
        for start, marks, durs in self.items:
            t = start
            for m, d in zip(marks, durs):
                if t <= now < t + d and m.kind == "stroke" and len(m.points) > 1:
                    pts = [self.to_screen(p) for p in m.points]
                    return _pen_path(pts, (now - t) / d)[1]
                t += d
        return None

    def _color(self, name: str, accent: QColor) -> QColor:
        if name == "accent":
            return QColor(accent)
        return QColor(BOARD_COLORS["retro" if self.retro else "modern"].get(name, "#888888"))

    def paint(self, p: QPainter, now: float, accent: QColor) -> None:
        if self.opened is None:
            return
        appear = clamp((now - self.opened) / 0.25, 0, 1)
        p.save()
        p.setOpacity(appear)
        r = self.rect
        if self.retro:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            p.fillRect(r.translated(4, 4), QColor(0, 0, 0, 110))
            p.fillRect(r, QColor("#c0c0c0"))
            inner = r.adjusted(3, 22, -3, -3)
            p.fillRect(inner, QColor("white"))
            title = QRectF(r.left() + 3, r.top() + 3, r.width() - 6, 17)
            p.fillRect(title, QColor("#000080"))
            font = QFont("MS Sans Serif", 9)
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor("white"))
            p.drawText(title.adjusted(6, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter,
                       "Whiteboard  (kept)" if self.pinned else "Whiteboard")
            hint = "right-click: close or save" if self.pinned else "click to close · right-click to keep"
            p.setFont(QFont("MS Sans Serif", 8))
            p.drawText(title.adjusted(0, 0, -6, 0),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, hint)
            p.setPen(QPen(QColor("white"), 1))
            p.drawLine(r.topLeft(), r.topRight())
            p.drawLine(r.topLeft(), r.bottomLeft())
            p.setPen(QPen(QColor("#404040"), 1))
            p.drawLine(r.bottomLeft(), r.bottomRight())
            p.drawLine(r.topRight(), r.bottomRight())
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setClipRect(inner)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(15, 23, 42, 236))
            p.drawRoundedRect(r, 14, 14)
            edge = QColor(accent)
            edge.setAlphaF(0.6)
            p.setPen(QPen(edge, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r, 14, 14)
            tag = "kept · right-click to close" if self.pinned else "click to close · right-click to keep"
            p.setFont(QFont("Segoe UI", 8))
            p.setPen(QColor(148, 163, 184, 200))
            p.drawText(r.adjusted(0, 4, -12, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight, tag)
            p.setClipRect(r.adjusted(2, 2, -2, -2))

        scale = r.width() / 100.0
        sizes = {"s": 11, "m": 14, "l": 20}
        for start, marks, durs in self.items:
            t = start
            for m, d in zip(marks, durs):
                if now < t:
                    break
                prog = 1.0 if d <= 0 else clamp((now - t) / d, 0, 1)
                col = self._color(m.color, accent)
                if m.kind == "fill":
                    fill = QColor(col)
                    fill.setAlphaF(0.28)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(fill)
                    p.drawPolygon(QPolygonF([self.to_screen(pt) for pt in m.points]))
                elif m.kind == "stroke" and len(m.points) > 1:
                    pts = [self.to_screen(pt) for pt in m.points]
                    path, _tip = _pen_path(pts, prog)
                    pen = QPen(col, max(1.5, 0.42 * scale * m.width), Qt.PenStyle.SolidLine,
                               Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                    if m.dashed:
                        pen.setStyle(Qt.PenStyle.DashLine)
                    p.setPen(pen)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPath(path)
                elif m.kind == "text" and m.text:
                    font = QFont("Segoe UI" if not self.retro else "Tahoma",
                                 int(sizes.get(m.size, 14) * scale / 5.6))
                    font.setBold(m.size == "l" or m.color == "accent")
                    p.setFont(font)
                    metrics = QFontMetrics(font)
                    w = metrics.horizontalAdvance(m.text)
                    anchor = self.to_screen(m.at)
                    x = anchor.x() - (w / 2 if m.align == "center" else w if m.align == "right" else 0)
                    c = QColor(col)
                    c.setAlphaF(clamp((now - t) / self.TEXT_FADE, 0, 1))
                    p.setPen(c)
                    p.drawText(QPointF(x, anchor.y() + metrics.ascent()), m.text)
                t += d
        p.restore()


# --------------------------------------------------------------------------
# the scene
# --------------------------------------------------------------------------

BUDDY_OFFSET = QPointF(16, 20)
BUDDY_SHAPE = [(0, 0), (0, 19), (4.6, 15), (8, 22.5), (11, 21), (7.8, 14), (13.5, 14)]


class Scene:
    def __init__(self, color: str = "#3B82F6", hold: float = 3.5, show_buddy: bool = True,
                 theme: str = "modern", size: float = 0.6):
        self.size = clamp(size, 0.3, 2.0)        # 1.0 = the original (large) buddy
        self.offset = QPointF(BUDDY_OFFSET.x() * self.size, BUDDY_OFFSET.y() * self.size)
        self.accent = QColor(color)
        self.hold = hold
        self.show_buddy = show_buddy
        self.retro = theme == "retro"
        self.state = "idle"          # idle | listening | thinking | speaking
        self.follow = QPointF(-1000, -1000)
        self.buddy_pos = QPointF(self.follow)
        self.queue: list = []
        self.current = None
        self.current_start = 0.0
        self.start_pos = QPointF()
        self._last_tick = None
        self._was_active = False
        self.now = 0.0
        self._primed = False
        self.board: Board | None = None

    # -- control -------------------------------------------------------
    def set_state(self, state: str) -> None:
        self.state = state

    def play(self, anims: list) -> None:
        self.queue.extend(anims)

    def clear(self, keep_board: bool = False) -> None:
        self.queue.clear()
        self.current = None
        if self.board is not None and (keep_board or self.board.pinned):
            self.board.stale = True     # stays visible; the next drawing starts a fresh board
        else:
            self.board = None

    @property
    def busy(self) -> bool:
        return self.current is not None or bool(self.queue)

    # -- time ----------------------------------------------------------
    def tick(self, cursor: QPointF, now: float) -> bool:
        """Advance the scene; returns True if anything on screen changed."""
        dt = 0.016 if self._last_tick is None else clamp(now - self._last_tick, 0.0, 0.1)
        self._last_tick = now
        self.now = now
        home = QPointF(cursor.x() + self.offset.x(), cursor.y() + self.offset.y())
        if not self._primed:
            self.follow = QPointF(home)
            self._primed = True
        before = QPointF(self.buddy_pos)
        k = 1 - math.exp(-dt * 14.0)
        self.follow = lerp(self.follow, home, k)

        if self.current is None and self.queue:
            self.current = self.queue.pop(0)
            self.current_start = now
            self.start_pos = QPointF(self.buddy_pos)
        if self.current is not None:
            t = now - self.current_start
            if t >= self.current.duration:
                self.current = None
                self.buddy_pos = QPointF(self.follow)
            else:
                self.buddy_pos = self.current.buddy(t, self.start_pos, self.follow)
        else:
            self.buddy_pos = QPointF(self.follow)

        board_active = False
        if self.board is not None:
            if self.board.expired(now):
                self.board = None
                board_active = True          # one more repaint to erase it
            else:
                board_active = now < self.board.end_time() + 0.6 or now - (self.board.opened or now) < 0.5
                tip = self.board.pen_tip(now)
                if tip is not None and self.current is None:
                    self.buddy_pos = tip     # the buddy holds the pen

        moved = math.hypot(self.buddy_pos.x() - before.x(), self.buddy_pos.y() - before.y()) > 0.2
        active = moved or self.current is not None or self.state != "idle" or board_active
        changed = active or self._was_active
        self._was_active = active
        return changed

    # -- drawing -------------------------------------------------------
    def bounds(self) -> QRectF:
        b = QRectF(self.buddy_pos.x() - 70, self.buddy_pos.y() - 70, 190, 190)
        if self.current is not None:
            b = b.united(self.current.bounds())
        if self.board is not None:
            b = b.united(self.board.rect.adjusted(-8, -8, 12, 12))
        return b

    def paint(self, p: QPainter, origin: QPointF) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.translate(-origin.x(), -origin.y())
        if self.board is not None:
            self.board.paint(p, self.now, self.accent)
        if self.current is not None:
            self.current.paint(p, self.now - self.current_start, self.accent, self.retro)
        if self.show_buddy or self.current is not None:
            if self.retro:
                self._paint_buddy_retro(p)
            else:
                self._paint_buddy(p)

    def _paint_buddy_retro(self, p: QPainter) -> None:
        """Pixel arrow cursor with a hard colored shadow, plus tiny pixel status icons."""
        tip = self.buddy_pos
        now = self.now
        s = max(1, round(2 * self.size))
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        shadow = QColor(self.accent)
        draw_bitmap(p, ARROW, tip.x() + max(2, s * 1.5), tip.y() + max(2, s * 1.5), s,
                    {"X": shadow, "o": shadow})
        draw_bitmap(p, ARROW, tip.x(), tip.y(), s, {"X": QColor("black"), "o": QColor("white")})

        x, y = tip.x() + 12 * s + 6, tip.y() + 2 * s
        if self.state == "listening":
            chip = QRectF(x, y, 46, 18).toAlignedRect()
            p.fillRect(chip, QColor("black"))
            if int(now * 2) % 2 == 0:
                p.fillRect(QRectF(x + 5, y + 5, 8, 8).toAlignedRect(), QColor("#ff2020"))
            font = QFont("Courier New", 9)
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor("white"))
            p.drawText(QRectF(x + 15, y, 30, 18), Qt.AlignmentFlag.AlignCenter, "REC")
        elif self.state == "thinking":
            self._hourglass(p, x, y, now)
        elif self.state == "speaking":
            for k in range(4):
                height = 4 + 2 * int(4 * abs(math.sin(now * 8 + k * 1.3)))
                bar = QRectF(x + k * 8, y + 16 - height, 6, height).toAlignedRect()
                p.fillRect(bar, QColor("black"))
                p.fillRect(bar.adjusted(1, 1, -1, -1), self.accent)
        p.restore()

    @staticmethod
    def _hourglass(p: QPainter, x: float, y: float, now: float) -> None:
        s = 2
        black, white = QColor("black"), QColor("white")
        p.fillRect(QRectF(x, y, 10 * s, s).toAlignedRect(), black)
        p.fillRect(QRectF(x, y + 15 * s, 10 * s, s).toAlignedRect(), black)
        p.setPen(QPen(black, 1))
        p.setBrush(white)
        p.drawPolygon(QPolygonF([QPointF(x + s, y + s), QPointF(x + 9 * s, y + s),
                                 QPointF(x + 5 * s, y + 8 * s)]))
        p.drawPolygon(QPolygonF([QPointF(x + 5 * s, y + 8 * s), QPointF(x + 9 * s, y + 15 * s),
                                 QPointF(x + s, y + 15 * s)]))
        fill = (now * 0.8) % 1.0
        sand = QColor("#e0a800")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(sand)
        rows = int(6 * fill)
        for r in range(rows):
            width = 2 + r * 2
            p.drawRect(QRectF(x + 5 * s - width, y + (14 - r) * s, width * 2, s).toAlignedRect())
        top_rows = 5 - int(5 * fill)
        for r in range(top_rows):
            width = 8 - r * 2
            if width > 0:
                p.drawRect(QRectF(x + 5 * s - width / 2 * 2 / 2, y + (2 + r) * s, width, s).toAlignedRect())

    def _paint_buddy(self, p: QPainter) -> None:
        tip = self.buddy_pos
        now = self.now
        p.save()
        # soft glow
        glow = QRadialGradient(QPointF(tip.x() + 5, tip.y() + 9), 30)
        c = QColor(self.accent)
        c.setAlpha(90 if self.state != "idle" else 45)
        glow.setColorAt(0, c)
        c2 = QColor(self.accent)
        c2.setAlpha(0)
        glow.setColorAt(1, c2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(glow))
        p.drawEllipse(QPointF(tip.x() + 5, tip.y() + 9), 30, 30)

        # state decorations
        if self.state == "listening":
            for k in range(2):
                phase = ((now * 0.9) + k * 0.5) % 1.0
                ring = QColor(self.accent)
                ring.setAlphaF(0.7 * (1 - phase))
                p.setPen(QPen(ring, 2.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                r = 12 + 26 * phase
                p.drawEllipse(QPointF(tip.x() + 5, tip.y() + 9), r, r)
        elif self.state == "thinking":
            p.setPen(Qt.PenStyle.NoPen)
            for k in range(3):
                bounce = math.sin(now * 7 - k * 0.9)
                dot = QColor(self.accent)
                dot.setAlphaF(0.55 + 0.45 * (bounce + 1) / 2)
                p.setBrush(dot)
                p.drawEllipse(QPointF(tip.x() + 24 + k * 9, tip.y() + 12 - 4 * bounce), 3.2, 3.2)
        elif self.state == "speaking":
            p.setPen(Qt.PenStyle.NoPen)
            for k in range(4):
                height = 5 + 9 * abs(math.sin(now * 8 + k * 1.3))
                bar = QColor(self.accent)
                bar.setAlphaF(0.9)
                p.setBrush(bar)
                p.drawRoundedRect(QRectF(tip.x() + 22 + k * 7, tip.y() + 12 - height / 2, 4, height), 2, 2)

        # shadow + body
        k = self.size
        shape = QPolygonF([QPointF(tip.x() + x * k, tip.y() + y * k) for x, y in BUDDY_SHAPE])
        shadow = QPolygonF([QPointF(tip.x() + x * k + 1.5, tip.y() + y * k + 2.2) for x, y in BUDDY_SHAPE])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 70))
        p.drawPolygon(shadow)
        p.setPen(QPen(QColor(255, 255, 255, 235), 1.8, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(self.accent)
        p.drawPolygon(shape)
        p.restore()


# --------------------------------------------------------------------------
# windows
# --------------------------------------------------------------------------

class OverlayWindow(QWidget):
    def __init__(self, screen, scene: Scene):
        super().__init__()
        self.scene = scene
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self._last = QRect()

    def origin(self) -> QPointF:
        return QPointF(self.geometry().topLeft())

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        self.scene.paint(painter, self.origin())
        painter.end()

    def refresh(self) -> None:
        o = self.origin()
        rect = self.scene.bounds().translated(-o.x(), -o.y()).toAlignedRect()
        rect = rect.intersected(self.rect())
        self.update(rect.united(self._last))
        self._last = rect


class BoardHitWindow(QWidget):
    """An almost invisible window over the whiteboard that catches clicks on it.

    The drawing itself is painted by the click-through overlay; this only listens:
    left-click closes the board, right-click opens Keep / Save / Close.
    """

    def __init__(self, manager: "OverlayManager"):
        super().__init__()
        self.manager = manager
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to close · right-click to keep or save")

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 1))     # alpha 1: invisible but clickable
        p.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        board = self.manager.scene.board
        if board is None:
            self.hide()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._menu(event.globalPosition().toPoint())
        elif event.button() == Qt.MouseButton.LeftButton and not board.pinned:
            self.manager.close_board()

    def _menu(self, pos) -> None:
        from PyQt6.QtWidgets import QMenu

        board = self.manager.scene.board
        menu = QMenu(self)
        keep = menu.addAction("Unpin (close on click again)" if board.pinned else "Keep it here")
        save = menu.addAction("Save picture")
        menu.addSeparator()
        close = menu.addAction("Close")
        chosen = menu.exec(pos)
        if self.manager.scene.board is not board:
            return
        if chosen == keep:
            board.pinned = not board.pinned
        elif chosen == save:
            path = self.manager.save_board()
            if path:
                board.pinned = True
                self.manager.board_saved.emit(path)
        elif chosen == close:
            self.manager.close_board()


class OverlayManager(QObject):
    """Owns the windows and the frame timer."""

    board_saved = pyqtSignal(str)

    def __init__(self, color: str = "#3B82F6", hold: float = 3.5, show_buddy: bool = True,
                 theme: str = "modern", size: float = 0.6):
        super().__init__()
        self.scene = Scene(color, hold, show_buddy, theme, size)
        self.hit = BoardHitWindow(self)
        self.avoid: list = []            # Days' own windows: drawings are placed so they don't cover them
        self.windows: list[OverlayWindow] = []
        app = QApplication.instance()
        app.screenAdded.connect(self._rebuild)
        app.screenRemoved.connect(self._rebuild)
        self._rebuild()
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    def _rebuild(self, *_args) -> None:
        for w in self.windows:
            w.close()
            w.deleteLater()
        self.windows = []
        for screen in QApplication.screens():
            w = OverlayWindow(screen, self.scene)
            w.show()
            self.windows.append(w)

    def _tick(self) -> None:
        if self.scene.tick(QPointF(QCursor.pos()), time.monotonic()):
            for w in self.windows:
                w.refresh()
        self._sync_hit_window()

    def _sync_hit_window(self) -> None:
        board = self.scene.board
        if board is None:
            if self.hit.isVisible():
                self.hit.hide()
            return
        rect = board.rect.toAlignedRect()
        if self.hit.geometry() != rect:
            self.hit.setGeometry(rect)
        if not self.hit.isVisible():
            self.hit.show()

    def click_outside_board(self) -> None:
        """A real click happened somewhere. Close an unpinned board if it wasn't on it."""
        board = self.scene.board
        if board is None or board.pinned:
            return
        if not board.rect.contains(QPointF(QCursor.pos())):
            self.close_board()

    # -- public API ------------------------------------------------------
    def set_state(self, state: str) -> None:
        self.scene.set_state(state)

    def clear(self, keep_board: bool = False) -> None:
        self.scene.clear(keep_board)

    def save_board(self) -> str | None:
        """Render the whiteboard to a PNG in Pictures\\Days and return the path."""
        from pathlib import Path

        from PyQt6.QtGui import QImage

        board = self.scene.board
        if board is None:
            return None
        r = board.rect.toAlignedRect()
        img = QImage(r.width() + 8, r.height() + 8, QImage.Format.Format_ARGB32)
        img.fill(QColor(0, 0, 0, 0))
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.translate(-r.left(), -r.top())
        board.paint(p, board.end_time() + 10, self.scene.accent)
        p.end()
        folder = Path.home() / "Pictures" / "Days"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / time.strftime("whiteboard-%Y%m%d-%H%M%S.png")
        img.save(str(path))
        return str(path)

    def locate(self, capture, xy) -> tuple[QPointF, QRectF]:
        """Image coordinates of a capture -> global Qt position + that screen's rect."""
        screens = QApplication.screens()
        specs = [(s.geometry().x(), s.geometry().y(), s.geometry().width(),
                  s.geometry().height(), s.devicePixelRatio()) for s in screens]
        index = match_screen_index(specs, capture.monitor, getattr(capture, "monitors", None))
        geo = screens[index].geometry()
        fx, fy = capture.fraction(*xy)
        return QPointF(geo.x() + fx * geo.width(), geo.y() + fy * geo.height()), QRectF(geo)

    def board_add(self, payload: str) -> None:
        """Draw one <draw> block on the whiteboard, opening it next to the cursor if needed."""
        from .board import parse_board

        clear, groups = parse_board(payload)
        scene = self.scene
        now = time.monotonic()
        if scene.board is not None and scene.board.stale:
            scene.board = None                  # a new explanation gets a fresh board
        if scene.board is None:
            rect = self._cursor_screen()
            cur = QPointF(QCursor.pos())
            w = clamp(rect.width() * 0.34, 420, 640)
            pad = 26.0 if scene.retro else 10.0
            h = w * 0.75 + pad + 14
            far_x = rect.right() - w - 40 if cur.x() < rect.center().x() else rect.left() + 40
            near_x = rect.left() + 40 if far_x > rect.center().x() else rect.right() - w - 40
            y = clamp(cur.y() - h / 2, rect.top() + 40, rect.bottom() - h - 60)
            spot = self._free_spot(rect, w, h, [QPointF(far_x, y), QPointF(far_x, rect.top() + 40),
                                                QPointF(near_x, y), QPointF(near_x, rect.top() + 40)])
            scene.board = Board(QRectF(spot.x(), spot.y(), w, h), scene.retro)
        if clear:
            scene.board.clear()
        for marks in groups:
            scene.board.add(marks, now)

    def close_board(self) -> None:
        self.scene.board = None

    def _free_spot(self, screen: QRectF, w: float, h: float, candidates: list[QPointF]) -> QPointF:
        """First candidate top-left where a w x h box stays on screen and off Days' own windows."""
        blocked = [QRectF(wd.frameGeometry()).adjusted(-12, -12, 12, 12)
                   for wd in self.avoid if wd is not None and wd.isVisible()]
        fitted = []
        for c in candidates:
            x = clamp(c.x(), screen.left() + 12, screen.right() - w - 12)
            y = clamp(c.y(), screen.top() + 12, screen.bottom() - h - 12)
            box = QRectF(x, y, w, h)
            fitted.append(box.topLeft())
            if not any(box.intersects(b) for b in blocked):
                return box.topLeft()
        return fitted[0]

    def _cursor_screen(self) -> QRectF:
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        return QRectF(screen.geometry())

    def play(self, capture, directives) -> None:
        anims = []
        for d in directives:
            if d.kind == "draw" and d.strokes:
                rect = self._cursor_screen()
                size = clamp(min(rect.width(), rect.height()) * 0.28, 180, 360)
                cur = QPointF(QCursor.pos())
                y = clamp(cur.y() - size / 2, rect.top() + 12, rect.bottom() - size - 40)
                origin = self._free_spot(rect, size, size + 30, [
                    QPointF(cur.x() + 40, y), QPointF(cur.x() - size - 40, y),
                    QPointF(rect.center().x() - size / 2, rect.top() + 40),
                    QPointF(rect.left() + 40, y), QPointF(rect.right() - size - 40, y)])
                anims.append(DrawAnim(d.strokes, d.label, origin, size, self.scene.hold, rect))
                continue
            if capture is None:
                continue
            if d.kind in ("point", "click", "circle") and d.xy is not None:
                # marker style: fly over with a fading trail, then loop around it like a pen
                pos, rect = self.locate(capture, d.xy)
                size = None
                if d.box:
                    fx = rect.width() / capture.image_w
                    fy = rect.height() / capture.image_h
                    size = QSizeF((d.box[2] - d.box[0]) * fx, (d.box[3] - d.box[1]) * fy)
                hold = 1.2 if d.kind == "click" else self.scene.hold
                anims.append(MarkerAnim(pos, d.label, hold, rect, size))
            elif d.kind == "arrow" and d.xy is not None and d.xy2 is not None:
                p1, rect = self.locate(capture, d.xy)
                p2, _ = self.locate(capture, d.xy2)
                anims.append(ArrowAnim(p1, p2, d.label, d.label2, self.scene.hold, rect))
        self.scene.play(anims)

    def shutdown(self) -> None:
        self.timer.stop()
        self.hit.close()
        for w in self.windows:
            w.close()
