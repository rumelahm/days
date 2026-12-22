"""Screenshots, sized so the vision model's coordinates map back exactly."""
from __future__ import annotations

import base64
import io
import sys
from dataclasses import dataclass, field


def target_size(width: int, height: int, max_side: int = 1288, multiple: int = 28) -> tuple[int, int]:
    """Scale to fit `max_side`, then round to a multiple of `multiple`.

    Qwen2.5-VL reads pixel coordinates from the image it is given, and it
    rounds image sizes to multiples of 28 internally.  If we hand it an image
    that is already a multiple of 28 nothing gets resized behind our back, so
    the coordinates it returns line up with the picture we sent.
    """
    scale = min(1.0, max_side / max(width, height))
    w = max(multiple, round(width * scale / multiple) * multiple)
    h = max(multiple, round(height * scale / multiple) * multiple)
    return int(w), int(h)


@dataclass
class Capture:
    png_b64: str
    image_w: int
    image_h: int
    monitor: dict          # {"left","top","width","height"} in physical pixels
    monitor_index: int = 0
    monitors: list = field(default_factory=list)   # every monitor, for matching to Qt screens
    full: object = field(default=None, repr=False)  # full-resolution PIL image, for crops

    def crop_png_b64(self, box, pad: float = 0.08, max_side: int = 1568) -> str | None:
        """Crop a box (image coords) from the full-resolution screenshot -> base64 PNG."""
        if self.full is None or not box:
            return None
        from PIL import Image

        x1, y1, x2, y2 = box
        sx, sy = self.full.width / self.image_w, self.full.height / self.image_h
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        left, top = max(0, int((x1 - px) * sx)), max(0, int((y1 - py) * sy))
        right = min(self.full.width, int((x2 + px) * sx))
        bottom = min(self.full.height, int((y2 + py) * sy))
        if right - left < 16 or bottom - top < 16:
            return None
        part = self.full.crop((left, top, right, bottom))
        scale = min(1.0, max_side / max(part.size))
        if scale < 1.0:
            part = part.resize((int(part.width * scale), int(part.height * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        part.convert("RGB").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        """Image coordinates -> physical desktop pixels."""
        px = self.monitor["left"] + x * self.monitor["width"] / self.image_w
        py = self.monitor["top"] + y * self.monitor["height"] / self.image_h
        return px, py

    def fraction(self, x: float, y: float) -> tuple[float, float]:
        """Image coordinates -> (0..1, 0..1) position inside the monitor."""
        return x / self.image_w, y / self.image_h


def cursor_position() -> tuple[int, int] | None:
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            point = wintypes.POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):
                return point.x, point.y
        except Exception:
            return None
    return None


def encode_image(image, max_side: int, multiple: int = 28) -> tuple[str, int, int]:
    """PIL image -> (base64 PNG, width, height) at the model-friendly size."""
    from PIL import Image

    w, h = target_size(image.width, image.height, max_side, multiple)
    if (w, h) != image.size:
        image = image.resize((w, h), Image.LANCZOS)
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii"), w, h


class ScreenGrabber:
    """Captures the monitor the mouse is on."""

    def __init__(self, max_side: int = 1288):
        self.max_side = max_side

    def capture(self, cursor: tuple[int, int] | None = None) -> Capture:
        import mss
        from PIL import Image

        with mss.mss() as sct:
            monitors = sct.monitors[1:] or [sct.monitors[0]]
            cursor = cursor or cursor_position()
            index = 0
            if cursor:
                for i, mon in enumerate(monitors):
                    if (mon["left"] <= cursor[0] < mon["left"] + mon["width"]
                            and mon["top"] <= cursor[1] < mon["top"] + mon["height"]):
                        index = i
                        break
            mon = monitors[index]
            shot = sct.grab(mon)
            image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        b64, w, h = encode_image(image, self.max_side)
        return Capture(
            png_b64=b64, image_w=w, image_h=h,
            monitor={k: int(mon[k]) for k in ("left", "top", "width", "height")},
            monitor_index=index,
            monitors=[{k: int(m[k]) for k in ("left", "top", "width", "height")} for m in monitors],
            full=image,
        )


class ImageFileGrabber:
    """Stand-in grabber that loads a picture instead of the screen (testing)."""

    def __init__(self, path: str, max_side: int = 1288):
        self.path = path
        self.max_side = max_side

    def capture(self, cursor=None) -> Capture:
        from PIL import Image

        image = Image.open(self.path)
        b64, w, h = encode_image(image, self.max_side)
        return Capture(
            png_b64=b64, image_w=w, image_h=h,
            monitor={"left": 0, "top": 0, "width": image.width, "height": image.height},
            full=image.convert("RGB"),
        )
