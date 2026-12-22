"""The whiteboard: Claude describes drawings as JSON, this turns them into marks.

Board coordinates are 0-100 across and 0-75 down.  A "mark" is one thing the
overlay paints: a stroke (polyline), a fill (polygon), or a piece of text.
Everything here is plain Python so it can be tested without a screen.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field

BOARD_W, BOARD_H = 100.0, 75.0
COLORS = {"accent", "ink", "red", "green", "orange", "purple", "gray", "blue"}


@dataclass
class Mark:
    kind: str                         # "stroke" | "fill" | "text"
    points: list = field(default_factory=list)
    text: str = ""
    at: tuple = (0.0, 0.0)
    size: str = "m"                   # s | m | l
    align: str = "left"               # left | center | right
    color: str = "ink"
    width: float = 1.0                # stroke weight multiplier
    dashed: bool = False


# --------------------------------------------------------------- safe maths
def _normal(x, mu=0.0, sigma=1.0):
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


_FUNCS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log,
    "ln": math.log, "log10": math.log10, "sqrt": math.sqrt, "abs": abs, "floor": math.floor,
    "ceil": math.ceil, "normal": _normal, "min": min, "max": max, "atan": math.atan,
    "asin": math.asin, "acos": math.acos, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
}
_CONSTS = {"pi": math.pi, "e": math.e}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def compile_expr(expr: str):
    """'normal(x, 165, 8)' -> f(x).  Only arithmetic and whitelisted functions are allowed."""
    expr = expr.replace("^", "**").replace("×", "*").replace("−", "-")
    expr = re.sub(r"^\s*(?:y|f\(x\))\s*=\s*", "", expr)
    expr = re.sub(r"(\d)\s*([a-z(])", r"\1*\2", expr)          # 2x -> 2*x
    tree = ast.parse(expr, mode="eval")

    def ev(node, x):
        if isinstance(node, ast.Expression):
            return ev(node.body, x)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "x":
                return x
            if node.id in _CONSTS:
                return _CONSTS[node.id]
            raise ValueError(f"unknown name {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](ev(node.left, x), ev(node.right, x))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand, x))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return _FUNCS[node.func.id](*(ev(a, x) for a in node.args))
        raise ValueError("unsupported expression")

    try:
        ev(tree, 1.0)            # reject unsupported syntax up front
    except ValueError:
        raise
    except Exception:
        pass                     # maths errors at x=1 (like log(0)) are fine
    return lambda x: ev(tree, x)


# --------------------------------------------------------------- helpers
def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _color(el: dict, default: str = "ink") -> str:
    c = str(el.get("color", default)).lower()
    return c if c in COLORS else default


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = math.ceil(lo / step) * step
    ticks, v = [], start
    while v <= hi + 1e-9 and len(ticks) < 12:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.3g}"


def _ellipse(cx, cy, rx, ry, a0=0.0, a1=360.0, n=48):
    n = max(8, int(n * abs(a1 - a0) / 360))
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def _arrow_head(x1, y1, x2, y2, size=2.2):
    ang = math.atan2(y2 - y1, x2 - x1)
    return [(x2 - size * math.cos(ang - 0.45), y2 - size * math.sin(ang - 0.45)), (x2, y2),
            (x2 - size * math.cos(ang + 0.45), y2 - size * math.sin(ang + 0.45))]


def _pts(v) -> list:
    out = []
    for p in v or []:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            out.append((_num(p[0]), _num(p[1])))
    return out


# --------------------------------------------------------------- graph
def _graph(g: dict) -> list[Mark]:
    marks: list[Mark] = []
    box = g.get("at") or g.get("box") or [8, 6, 86, 60]
    bx, by, bw, bh = (_num(v) for v in (list(box) + [0, 0, 0, 0])[:4])
    bw, bh = bw or 86, bh or 60
    xr = g.get("x") or g.get("x_range") or [0, 10]
    yr = g.get("y") or g.get("y_range")
    xmin, xmax = _num(xr[0]), _num(xr[1], 10)
    if xmax <= xmin:
        xmax = xmin + 1

    funcs = []
    for p in g.get("plots", []) or []:
        if isinstance(p, str):
            p = {"f": p}
        try:
            funcs.append((p, compile_expr(str(p.get("f") or p.get("expr")))))
        except Exception:
            continue

    samples = {}
    for p, f in funcs:
        vals = []
        for i in range(161):
            x = xmin + (xmax - xmin) * i / 160
            try:
                y = f(x)
                vals.append((x, y if math.isfinite(y) else None))
            except Exception:
                vals.append((x, None))
        samples[id(p)] = vals

    if yr:
        ymin, ymax = _num(yr[0]), _num(yr[1], 1)
    else:   # fit to the data
        ys = [y for vals in samples.values() for _, y in vals if y is not None]
        ys += [_num(b[1]) for b in g.get("bars", []) or [] if isinstance(b, (list, tuple)) and len(b) > 1]
        ys += [y for _, y in _pts(g.get("points"))]
        ymin = min([0.0] + ys) if ys else 0.0
        ymax = max(ys) * 1.1 if ys and max(ys) > ymin else ymin + 1
    if ymax <= ymin:
        ymax = ymin + 1

    def X(v):
        return bx + (v - xmin) / (xmax - xmin) * bw

    def Y(v):
        return by + bh - (min(max(v, ymin), ymax) - ymin) / (ymax - ymin) * bh

    base_y = Y(max(ymin, 0.0) if ymin <= 0 <= ymax else ymin)

    # axes
    marks.append(Mark("stroke", [(bx, by + bh), (bx + bw, by + bh)], color="gray"))
    marks.append(Mark("stroke", [(bx, by + bh), (bx, by)], color="gray"))
    xt = g.get("ticks_x") or g.get("x_ticks") or _nice_ticks(xmin, xmax)
    for v in xt:
        v = _num(v)
        if xmin - 1e-9 <= v <= xmax + 1e-9:
            marks.append(Mark("stroke", [(X(v), by + bh), (X(v), by + bh + 1.2)], color="gray"))
            marks.append(Mark("text", text=_fmt(v), at=(X(v), by + bh + 1.6), size="s",
                              align="center", color="gray"))
    if g.get("show_y_ticks", bool(yr) or not funcs):
        for v in g.get("ticks_y") or _nice_ticks(ymin, ymax, 4):
            v = _num(v)
            marks.append(Mark("text", text=_fmt(v), at=(bx - 1.2, Y(v) - 1.4), size="s",
                              align="right", color="gray"))
    if g.get("x_label"):
        marks.append(Mark("text", text=str(g["x_label"]), at=(bx + bw / 2, by + bh + 5.5),
                          size="s", align="center", color="gray"))
    if g.get("y_label"):
        marks.append(Mark("text", text=str(g["y_label"]), at=(bx, by - 4.5), size="s",
                          align="left", color="gray"))
    if g.get("title"):
        marks.append(Mark("text", text=str(g["title"]), at=(bx + bw / 2, by - 8.5), size="m",
                          align="center"))

    # bars
    for i, b in enumerate(g.get("bars", []) or []):
        if not isinstance(b, (list, tuple)) or len(b) < 2:
            continue
        x, h = _num(b[0]), _num(b[1])
        width = _num(g.get("bar_width"), (xmax - xmin) / max(1, len(g["bars"])) * 0.7)
        x0, x1 = X(x - width / 2), X(x + width / 2)
        rect = [(x0, base_y), (x0, Y(h)), (x1, Y(h)), (x1, base_y)]
        marks.append(Mark("fill", rect, color=_color(g, "accent")))
        marks.append(Mark("stroke", rect + [rect[0]], color=_color(g, "accent")))
        if len(b) > 2:
            marks.append(Mark("text", text=str(b[2]), at=((x0 + x1) / 2, by + bh + 1.6), size="s",
                              align="center", color="gray"))

    # curves + shading
    for p, _f in funcs:
        col = _color(p, "accent")
        vals = samples[id(p)]
        shade = p.get("shade")
        if isinstance(shade, (list, tuple)) and len(shade) == 2:
            a, b = sorted((_num(shade[0], xmin), _num(shade[1], xmax)))
            a, b = max(a, xmin), min(b, xmax)
            poly = [(X(a), base_y)] + [(X(x), Y(y)) for x, y in vals if y is not None and a <= x <= b] \
                + [(X(b), base_y)]
            if len(poly) > 2:
                marks.append(Mark("fill", poly, color=_color({"color": p.get("shade_color", col)}, col)))
        seg: list = []
        for x, y in vals:
            if y is None or y < ymin - (ymax - ymin) or y > ymax + (ymax - ymin):
                if len(seg) > 1:
                    marks.append(Mark("stroke", seg, color=col, width=1.4))
                seg = []
            else:
                seg.append((X(x), Y(y)))
        if len(seg) > 1:
            marks.append(Mark("stroke", seg, color=col, width=1.4))
        if p.get("label"):
            lx = vals[int(len(vals) * 0.72)]
            if lx[1] is not None:
                marks.append(Mark("text", text=str(p["label"]), at=(X(lx[0]) + 1.5, Y(lx[1]) - 4),
                                  size="s", color=col))

    # line through points
    line = _pts(g.get("line"))
    if len(line) > 1:
        marks.append(Mark("stroke", [(X(x), Y(y)) for x, y in line], color=_color(g, "orange"), width=1.2))

    # scatter points
    for x, y in _pts(g.get("points")):
        marks.append(Mark("fill", _ellipse(X(x), Y(y), 0.8, 0.8, n=12), color=_color(g, "accent")))

    # vertical markers
    for v in g.get("vlines", []) or []:
        if not isinstance(v, dict):
            v = {"x": v}
        x = _num(v.get("x"))
        if xmin <= x <= xmax:
            col = _color(v, "red")
            marks.append(Mark("stroke", [(X(x), by + bh), (X(x), by)], color=col, dashed=True))
            if v.get("label"):
                marks.append(Mark("text", text=str(v["label"]), at=(X(x), by - 3.5), size="s",
                                  align="center", color=col))
    return marks


def _network(n: dict) -> list[Mark]:
    """Graph-theory diagrams: dots (vertices) joined by lines (edges), laid out automatically.

    {"parts": [["a1","a2"],["b1","b2","b3"]], "complete": true}   -> complete bipartite K2,3
    {"nodes": ["1","2","3","4"], "complete": true}                -> K4 on a circle
    {"nodes": [...], "edges": [["1","2"], ...], "directed": true}
    Nodes may also be {"id": "a", "label": "A", "x": 30, "y": 20} to place them by hand.
    """
    box = n.get("at") or n.get("box") or [10, 8, 80, 58]
    bx, by, bw, bh = (_num(v) for v in (list(box) + [0, 0, 0, 0])[:4])
    bw, bh = bw or 80, bh or 58
    if n.get("title"):
        by += 6
        bh -= 6
    pos: dict[str, tuple[float, float]] = {}
    labels: dict[str, str] = {}
    order: list[str] = []

    def add(node, x=None, y=None):
        if isinstance(node, dict):
            nid = str(node.get("id", node.get("label", len(order))))
            labels[nid] = str(node.get("label", nid))
            if "x" in node and "y" in node:
                x, y = _num(node["x"]), _num(node["y"])
        else:
            nid = str(node)
            labels.setdefault(nid, nid)
        if nid not in pos:
            order.append(nid)
        pos[nid] = (x, y)
        return nid

    parts = [p for p in n.get("parts", []) or [] if isinstance(p, (list, tuple)) and p]
    part_of: dict[str, int] = {}
    if parts:                                   # columns, one per part (bipartite, tripartite, ...)
        for k, part in enumerate(parts):
            x = bx + bw * (k + 0.5) / len(parts) if len(parts) > 2 else (bx + bw * (0.2 if k == 0 else 0.8))
            for i, node in enumerate(part):
                y = by + bh * (i + 0.5) / len(part)
                part_of[add(node, x, y)] = k
    else:
        nodes = n.get("nodes", []) or []
        if isinstance(nodes, int):
            nodes = [str(i + 1) for i in range(nodes)]
        layout = str(n.get("layout", "circle"))
        count = max(1, len(nodes))
        for i, node in enumerate(nodes):
            if layout == "row":
                x, y = bx + bw * (i + 0.5) / count, by + bh / 2
            else:
                ang = -math.pi / 2 + 2 * math.pi * i / count
                r = min(bw, bh) * 0.42
                x, y = bx + bw / 2 + r * math.cos(ang), by + bh / 2 + r * math.sin(ang)
            add(node, x, y)
    # any node still without a spot (named only in edges) goes on a row underneath
    edges = [e for e in n.get("edges", []) or [] if isinstance(e, (list, tuple)) and len(e) >= 2]
    for e in edges:
        for nid in (str(e[0]), str(e[1])):
            if nid not in pos:
                add(nid)
    loose = [k for k in order if pos[k][0] is None]
    for i, k in enumerate(loose):
        pos[k] = (bx + bw * (i + 0.5) / len(loose), by + bh + 4)

    pairs: list[tuple[str, str]] = [(str(a), str(b)) for a, b, *_ in edges]
    if n.get("complete"):
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                if not part_of or part_of.get(a) != part_of.get(b):
                    pairs.append((a, b))

    r = _num(n.get("node_size"), 2.0)
    marks: list[Mark] = []
    if n.get("title"):
        marks.append(Mark("text", text=str(n["title"]), at=(bx + bw / 2, by - 7), size="m", align="center"))
    edge_col = _color({"color": n.get("edge_color", "ink")}, "ink")
    for a, b in pairs:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        d = math.hypot(x2 - x1, y2 - y1) or 1
        ux, uy = (x2 - x1) / d, (y2 - y1) / d
        s, e = (x1 + ux * r, y1 + uy * r), (x2 - ux * r, y2 - uy * r)
        marks.append(Mark("stroke", [s, e], color=edge_col, width=0.7))
        if n.get("directed"):
            marks.append(Mark("stroke", _arrow_head(*s, *e, size=1.8), color=edge_col, width=0.7))
    hot = {str(h) for h in n.get("highlight", []) or []}
    for k in order:
        x, y = pos[k]
        col = "orange" if k in hot else _color(n, "accent")
        circle = _ellipse(x, y, r, r, n=20)
        marks.append(Mark("fill", circle, color=col))
        marks.append(Mark("stroke", circle, color=col, width=0.8))
        if n.get("show_labels", True):
            left_side = part_of.get(k) == 0 and len(parts) == 2
            lx = x - r - 0.8 if left_side else x + r + 0.8
            marks.append(Mark("text", text=labels[k], at=(lx, y - 2.2), size="s",
                              align="right" if left_side else "left", color="gray"))
    if n.get("label"):
        marks.append(Mark("text", text=str(n["label"]), at=(bx + bw / 2, by + bh + 2), size="m",
                          align="center", color="accent"))
    return marks


def _table(t: dict) -> list[Mark]:
    rows = [r for r in t.get("rows", []) if isinstance(r, (list, tuple))]
    if not rows:
        return []
    x, y = (_num(v) for v in (list(t.get("at") or [10, 10]) + [0, 0])[:2])
    cols = max(len(r) for r in rows)
    cw = _num(t.get("col_width"), min(22.0, 80.0 / cols))
    rh = 6.0
    marks = []
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            marks.append(Mark("text", text=str(cell), at=(x + j * cw + cw / 2, y + i * rh + 1.2),
                              size="s", align="center", color="ink" if i else "accent"))
    total_w, total_h = cw * cols, rh * len(rows)
    marks.append(Mark("stroke", [(x, y), (x + total_w, y), (x + total_w, y + total_h), (x, y + total_h), (x, y)],
                      color="gray"))
    marks.append(Mark("stroke", [(x, y + rh), (x + total_w, y + rh)], color="gray"))
    for j in range(1, cols):
        marks.append(Mark("stroke", [(x + j * cw, y), (x + j * cw, y + total_h)], color="gray"))
    return marks


# --------------------------------------------------------------- elements
def element_marks(el: dict) -> list[Mark]:
    if not isinstance(el, dict):
        return []
    col = _color(el)
    if "text" in el or "math" in el:
        at = _pts([el.get("at") or [10, 10]])[0]
        size = str(el.get("size", "m"))[:1].lower()
        return [Mark("text", text=str(el.get("text") or el.get("math")), at=at,
                     size=size if size in "sml" else "m", align=str(el.get("align", "left")), color=col)]
    if "graph" in el and isinstance(el["graph"], dict):
        return _graph(el["graph"])
    if "table" in el and isinstance(el["table"], dict):
        return _table(el["table"])
    for key in ("line", "arrow"):
        if key in el:
            v = [_num(n) for n in el[key]][:4]
            if len(v) == 4:
                marks = [Mark("stroke", [(v[0], v[1]), (v[2], v[3])], color=col, dashed=bool(el.get("dashed")))]
                if key == "arrow":
                    marks.append(Mark("stroke", _arrow_head(*v), color=col))
                if el.get("label"):
                    marks.append(Mark("text", text=str(el["label"]), at=((v[0] + v[2]) / 2, (v[1] + v[3]) / 2 - 4),
                                      size="s", align="center", color=col))
                return marks
    if "rect" in el:
        v = [_num(n) for n in el["rect"]][:4]
        if len(v) == 4:
            x, y, w, h = v
            pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
            marks = []
            if el.get("fill"):
                marks.append(Mark("fill", pts[:4], color=col))
            marks.append(Mark("stroke", pts, color=col))
            if el.get("label"):
                marks.append(Mark("text", text=str(el["label"]), at=(x + w / 2, y + h / 2 - 2.2),
                                  size="s", align="center", color="ink"))
            return marks
    if "circle" in el:
        v = [_num(n) for n in el["circle"]][:3]
        if len(v) == 3:
            pts = _ellipse(v[0], v[1], v[2], v[2])
            marks = []
            if el.get("fill"):
                marks.append(Mark("fill", pts, color=col))
            marks.append(Mark("stroke", pts, color=col))
            if el.get("label"):
                marks.append(Mark("text", text=str(el["label"]), at=(v[0], v[1] - 2.2), size="s",
                                  align="center", color="ink"))
            return marks
    if "network" in el and isinstance(el["network"], dict):
        return _network(el["network"])
    if "poly" in el or "curve" in el:
        from .pointing import smooth

        pts = _pts(el.get("poly") or el.get("curve"))
        if "curve" in el:
            pts = smooth(pts)
        if len(pts) > 1:
            marks = []
            if el.get("fill"):
                marks.append(Mark("fill", pts, color=col))
            marks.append(Mark("stroke", pts, color=col))
            return marks
    return []


def parse_board(payload: str) -> tuple[bool, list[list[Mark]]]:
    """Text inside <draw>...</draw> -> (clear first?, groups of marks, one per element)."""
    payload = payload.strip()
    payload = re.sub(r"^```(?:json)?|```$", "", payload).strip()
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        # tolerate a missing outer bracket around several objects
        try:
            data = json.loads("[" + payload + "]")
        except json.JSONDecodeError:
            return False, []
    items = data if isinstance(data, list) else [data]
    clear = False
    groups = []
    for el in items:
        if isinstance(el, dict) and el.get("clear"):
            clear = True
            continue
        try:
            marks = element_marks(el)
        except Exception:
            marks = []
        if marks:
            groups.append(marks)
    return clear, groups
