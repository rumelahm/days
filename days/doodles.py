"""Real human doodles from Google's Quick, Draw! dataset (CC BY 4.0).

For a subject like "a sleeping cat" we find the matching category ("cat"),
download a small slice of that category's simplified drawings once, cache it,
and hand back one recognised doodle as strokes on a 0-100 grid.
"""
from __future__ import annotations

import json
import random
import re
import urllib.request
from pathlib import Path

from .config import data_dir

CATEGORIES_URL = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
DATA_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{name}.ndjson"
SLICE_BYTES = 250_000          # ~100 drawings per category
TIMEOUT = 15

SYNONYMS = {
    "kitty": "cat", "kitten": "cat", "puppy": "dog", "doggy": "dog", "automobile": "car",
    "plane": "airplane", "aeroplane": "airplane", "bike": "bicycle", "boat": "sailboat",
    "spaceship": "rocket", "spacecraft": "rocket", "kid": "face", "person": "face",
    "smiley": "smiley face", "happy face": "smiley face", "home": "house", "flowers": "flower",
    "sun": "sun", "ocean": "ocean", "sea": "ocean", "mouse": "mouse", "bunny": "rabbit",
    "heart": "heart", "star": "star", "pc": "computer", "laptop": "laptop", "phone": "cell phone",
    "cellphone": "cell phone", "mobile": "cell phone", "unicorn": "horse", "pony": "horse",
    "puppies": "dog", "kittens": "cat", "trees": "tree", "cars": "car",
}


def _cache_dir() -> Path:
    path = data_dir() / "quickdraw"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get(url: str, byte_range: int | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Days/1.0"})
    if byte_range:
        req.add_header("Range", f"bytes=0-{byte_range - 1}")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read()


def categories() -> list[str]:
    path = _cache_dir() / "categories.txt"
    if not path.exists():
        path.write_bytes(_get(CATEGORIES_URL))
    return [c.strip() for c in path.read_text(encoding="utf-8").splitlines() if c.strip()]


def _words(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower())
    out = []
    for w in words:
        out.append(w)
        if len(w) > 3 and w.endswith("s"):
            out.append(w[:-1])
    return out


_FILLER = set("""a an the some my your one cute little big small simple happy sad funny sleeping
running flying tiny giant nice cool pretty old new red blue green yellow black white orange pink
purple brown cartoon drawing doodle sketch picture of""".split())


def match_category(subject: str, cats: list[str]) -> str | None:
    """'a sleeping cat' -> 'cat'; 'the eiffel tower' -> 'The Eiffel Tower'.

    Only short subjects match, so 'a rocket ship with a pointed nose' doesn't become a nose.
    """
    core = [w for w in re.findall(r"[a-z]+", subject.lower()) if w not in _FILLER]
    if not core or len(core) > 3:
        return None
    text = " " + " ".join(_words(subject)) + " "
    for alias, target in SYNONYMS.items():
        if f" {alias} " in text:
            text += f" {target} "
    best = None
    for cat in cats:
        cw = [w for w in _words(cat) if w != "the"]
        if cw and all(f" {w} " in text for w in cw):
            # prefer the most specific (longest) match, e.g. "hot air balloon" over "balloon"
            if best is None or len(cw) > len([w for w in _words(best) if w != "the"]):
                best = cat
    return best


def _load(cat: str) -> list[list]:
    safe = re.sub(r"[^a-z0-9]+", "_", cat.lower())
    path = _cache_dir() / f"{safe}.ndjson"
    if not path.exists():
        raw = _get(DATA_URL.format(name=urllib.request.quote(cat)), SLICE_BYTES)
        raw = raw[: raw.rfind(b"\n") + 1]          # drop the cut-off last line
        path.write_bytes(raw)
    drawings = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if item.get("recognized") and 2 <= len(item.get("drawing", [])) <= 25:
            drawings.append(item["drawing"])
    return drawings


def to_grid(drawing: list) -> list:
    """Quick, Draw! strokes ([[xs], [ys]] on 0-255) -> list of (x, y) on 0-100, centred."""
    xs = [x for s in drawing for x in s[0]]
    ys = [y for s in drawing for y in s[1]]
    w = max(xs) - min(xs) or 1
    h = max(ys) - min(ys) or 1
    scale = 90.0 / max(w, h)
    ox = (100 - w * scale) / 2 - min(xs) * scale
    oy = (100 - h * scale) / 2 - min(ys) * scale
    strokes = []
    for sx, sy in ((s[0], s[1]) for s in drawing):
        pts = [(ox + x * scale, oy + y * scale) for x, y in zip(sx, sy)]
        if len(pts) == 1:
            pts.append((pts[0][0] + 0.5, pts[0][1]))
        strokes.append(pts)
    return strokes


def find_doodle(subject: str, rng: random.Random | None = None) -> tuple[str, list] | None:
    """Return (category, strokes) for a subject, or None if there's no matching category."""
    try:
        cat = match_category(subject, categories())
        if not cat:
            return None
        drawings = _load(cat)
    except Exception:
        return None
    if not drawings:
        return None
    # the middle of the pack: very sparse doodles are vague, very dense ones are scribbles
    drawings.sort(key=lambda d: sum(len(s[0]) for s in d))
    n = len(drawings)
    pool = drawings[n // 3: max(n // 3 + 1, 2 * n // 3)]
    return cat, to_grid((rng or random).choice(pool))
