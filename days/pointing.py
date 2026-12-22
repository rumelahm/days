"""Parsing the model's pointing tags and the grounding model's coordinates.

The brain model writes tags like  [POINT:the blue Save button]  or
[ARROW:the file menu->the export option].  A grounding model then turns each
description into pixel coordinates.  Everything here is plain Python so it can
be tested without a GPU or a screen.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

Point = tuple[float, float]
Box = tuple[float, float, float, float]


@dataclass
class Directive:
    """One thing the buddy should do on screen."""

    kind: str                       # "point", "arrow", "circle" or "draw"
    label: str = ""
    label2: str = ""                # arrow end label
    xy: Point | None = None         # filled in by grounding (image coords)
    xy2: Point | None = None
    box: Box | None = None          # optional bounding box (image coords)
    box2: Box | None = None
    strokes: list | None = None     # draw: list of strokes, each a list of (x, y) on a 0-100 grid


@dataclass
class Target:
    """A located UI element, in the coordinates of the image the model saw."""

    x: float
    y: float
    box: Box | None = None


_TAG_RE = re.compile(r"\[\s*(POINT|ARROW|CIRCLE|DRAW|CLICK|LOOK|TYPE|KEY)\s*:\s*(.*?)\s*\]",
                     re.IGNORECASE | re.DOTALL)
_PAIR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")


def parse_strokes(body: str) -> tuple[str, list]:
    """'smiley: 30,20 70,20; 40,40 42,42' -> ('smiley', [[(30,20),(70,20)], [(40,40),(42,42)]])."""
    m = re.match(r"\s*([^:\d\-][^:]*?)\s*:\s*(.*)$", body, re.DOTALL)
    caption, rest = (m.group(1), m.group(2)) if m else ("", body)
    strokes = []
    for part in re.split(r"[;|\n]", rest):
        pts = [(max(0.0, min(100.0, float(x))), max(0.0, min(100.0, float(y))))
               for x, y in _PAIR_RE.findall(part)]
        if len(pts) >= 2:
            strokes.append(pts)
    return caption.strip(" ,.-"), strokes[:40]
_NUM = r"-?\d+(?:\.\d+)?"
_COORD_RE = re.compile(rf"^\s*({_NUM})\s*,\s*({_NUM})\s*(?::\s*(.*))?$", re.DOTALL)
_ARROW_COORD_RE = re.compile(
    rf"^\s*({_NUM})\s*,\s*({_NUM})\s*->\s*({_NUM})\s*,\s*({_NUM})\s*$"
)


def parse_directives(text: str) -> tuple[str, list[Directive]]:
    """Split model output into (clean text, directives)."""
    directives: list[Directive] = []

    def handle(match: re.Match) -> str:
        kind = match.group(1).lower()
        body = match.group(2).strip()
        if kind == "draw":
            caption, strokes = parse_strokes(body)
            if strokes:
                directives.append(Directive("draw", caption, strokes=strokes))
            elif body:                      # just a subject; the sketch step draws it
                directives.append(Directive("draw", body.strip(" :")))
        elif kind in ("circle", "click", "look", "key"):
            if body:
                directives.append(Directive(kind, body))
        elif kind == "type":
            if match.group(2):
                directives.append(Directive("type", match.group(2)))   # keep spaces as typed
        elif kind == "point":
            coord = _COORD_RE.match(body)
            if coord:
                directives.append(
                    Directive("point", (coord.group(3) or "").strip(),
                              xy=(float(coord.group(1)), float(coord.group(2))))
                )
            elif body:
                directives.append(Directive("point", body))
        else:
            coords = _ARROW_COORD_RE.match(body)
            if coords:
                x1, y1, x2, y2 = (float(coords.group(i)) for i in range(1, 5))
                directives.append(Directive("arrow", xy=(x1, y1), xy2=(x2, y2)))
            elif "->" in body:
                first, second = (part.strip() for part in body.split("->", 1))
                if first and second:
                    directives.append(Directive("arrow", first, second))
        return ""

    clean = _TAG_RE.sub(handle, text)
    clean = re.sub(r"[ \t]+", " ", clean)
    clean = re.sub(r"\s+([.,!?;:])", r"\1", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    return clean, directives


def _clamp_pt(x: float, y: float) -> Point:
    return (max(0.0, min(100.0, x)), max(0.0, min(100.0, y)))


def smooth(points: list[Point], steps: int = 8) -> list[Point]:
    """Catmull-Rom curve through the points."""
    if len(points) < 3:
        return points
    pts = [points[0], *points, points[-1]]
    out = [points[0]]
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(1, steps + 1):
            t = s / steps
            t2, t3 = t * t, t * t * t
            out.append(tuple(
                0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                       + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)
                for k in (0, 1)))
    return out


def _ellipse(cx, cy, rx, ry, a0=0.0, a1=360.0) -> list[Point]:
    n = max(12, int(abs(a1 - a0) / 360 * 48))
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def shapes_to_strokes(reply: str) -> list:
    """Turn the sketch model's shape list into pen strokes on the 0-100 grid.

    Reads shapes with regexes so cut-off or slightly broken JSON still works.
    """
    num = r"-?\d+(?:\.\d+)?"
    nums = lambda s: [float(v) for v in re.findall(num, s)]  # noqa: E731
    pair_list = rf"\[\s*\[\s*{num}\s*,\s*{num}\s*\](?:\s*,\s*\[\s*{num}\s*,\s*{num}\s*\])*\s*\]"
    strokes = []
    pattern = re.compile(
        rf'"(circle|ellipse|arc|line)"\s*:\s*\[([^\[\]]*)\]|"(poly|curve|points|stroke)"\s*:\s*({pair_list})',
        re.IGNORECASE)
    for m in pattern.finditer(reply):
        kind = (m.group(1) or m.group(3)).lower()
        if m.group(1):
            v = nums(m.group(2))
            if kind == "circle" and len(v) >= 3:
                pts = _ellipse(v[0], v[1], v[2], v[2])
            elif kind == "ellipse" and len(v) >= 4:
                pts = _ellipse(v[0], v[1], v[2], v[3])
            elif kind == "arc" and len(v) >= 5:
                pts = _ellipse(v[0], v[1], v[2], v[2], v[3], v[4])
            elif kind == "line" and len(v) >= 4:
                pts = [(v[0], v[1]), (v[2], v[3])]
            else:
                continue
        else:
            v = nums(m.group(4))
            pts = list(zip(v[0::2], v[1::2]))
            if kind == "curve":
                pts = smooth(pts)
        if len(pts) >= 2:
            strokes.append(pts)
    return fit_strokes(strokes[:40])


def fit_strokes(strokes: list, margin: float = 4.0) -> list:
    """Scale and centre a drawing to fit the 0-100 canvas, so nothing is cut off or flattened."""
    pts = [p for s in strokes for p in s]
    if not pts:
        return strokes
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if x0 >= 0 and y0 >= 0 and x1 <= 100 and y1 <= 100:
        return strokes                                   # already fits: leave it as drawn
    span = max(x1 - x0, y1 - y0) or 1.0
    k = (100 - 2 * margin) / span
    ox = (100 - (x1 - x0) * k) / 2 - x0 * k
    oy = (100 - (y1 - y0) * k) / 2 - y0 * k
    return [[_clamp_pt(ox + x * k, oy + y * k) for x, y in s] for s in strokes]


def strip_tags(text: str) -> str:
    return parse_directives(text)[0]


# --- grounding model output -------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _from_json(obj) -> Target | None:
    if isinstance(obj, list):
        for item in obj:
            found = _from_json(item)
            if found:
                return found
        return None
    if isinstance(obj, dict):
        for key in ("point_2d", "point", "click", "coordinate", "coordinates", "position", "xy"):
            value = obj.get(key)
            if isinstance(value, (list, tuple)) and len(value) >= 2 and all(
                isinstance(v, (int, float)) for v in value[:2]
            ):
                return Target(float(value[0]), float(value[1]))
            if isinstance(value, dict):
                found = _from_json(value)
                if found:
                    return found
        for key in ("bbox_2d", "bbox", "box", "bounding_box"):
            value = obj.get(key)
            if isinstance(value, (list, tuple)) and len(value) == 4 and all(
                isinstance(v, (int, float)) for v in value
            ):
                x1, y1, x2, y2 = (float(v) for v in value)
                return Target((x1 + x2) / 2, (y1 + y2) / 2, (x1, y1, x2, y2))
        if "x" in obj and "y" in obj and isinstance(obj["x"], (int, float)):
            return Target(float(obj["x"]), float(obj["y"]))
        for value in obj.values():
            if isinstance(value, (dict, list)):
                found = _from_json(value)
                if found:
                    return found
    return None


def parse_grounding(text: str) -> Target | None:
    """Pull a click point (or box centre) out of whatever the model said."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)] or [text]
    for chunk in candidates:
        chunk = chunk.strip()
        try:
            found = _from_json(json.loads(chunk))
            if found:
                return found
        except json.JSONDecodeError:
            pass
        # JSON embedded in prose
        for match in re.finditer(r"[\[{].*[\]}]", chunk, re.DOTALL):
            try:
                found = _from_json(json.loads(match.group(0)))
                if found:
                    return found
            except json.JSONDecodeError:
                continue

    # <point>x y</point> / <box>x1 y1 x2 y2</box> style
    m = re.search(rf"<point>\s*\(?({_NUM})[\s,]+({_NUM})\)?\s*</point>", text, re.IGNORECASE)
    if m:
        return Target(float(m.group(1)), float(m.group(2)))
    m = re.search(
        rf"<(?:box|bbox)>\s*\(?({_NUM})[\s,]+({_NUM})[\s,]+({_NUM})[\s,]+({_NUM})\)?\s*</(?:box|bbox)>",
        text, re.IGNORECASE)
    if m:
        x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
        return Target((x1 + x2) / 2, (y1 + y2) / 2, (x1, y1, x2, y2))

    # click(x=1, y=2) / x=1, y=2
    m = re.search(rf"x\s*=\s*({_NUM})\D+y\s*=\s*({_NUM})", text, re.IGNORECASE)
    if m:
        return Target(float(m.group(1)), float(m.group(2)))

    # four numbers => a box
    m = re.search(rf"\(?\[?\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*\]?\)?", text)
    if m:
        x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
        if x2 > x1 and y2 > y1:
            return Target((x1 + x2) / 2, (y1 + y2) / 2, (x1, y1, x2, y2))

    # (x, y) or [x, y]
    m = re.search(rf"[\(\[]\s*({_NUM})\s*,\s*({_NUM})\s*[\)\]]", text)
    if m:
        return Target(float(m.group(1)), float(m.group(2)))
    return None


def normalize_target(target: Target, width: int, height: int, mode: str) -> Target:
    """Convert model coordinates into pixels of the image that was sent."""
    if mode == "normalized1000":
        sx, sy = width / 1000.0, height / 1000.0
        box = None
        if target.box:
            x1, y1, x2, y2 = target.box
            box = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        return Target(target.x * sx, target.y * sy, box)
    return target


def inside(target: Target, width: int, height: int, slack: float = 0.02) -> bool:
    mx, my = width * slack, height * slack
    return -mx <= target.x <= width + mx and -my <= target.y <= height + my
