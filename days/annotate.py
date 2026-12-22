"""Draw the model's pointing result onto the screenshot it saw.

Handy for judging a grounding model without running the live overlay:
    python -m days --ask "where is the save button" --annotate out.png
"""
from __future__ import annotations

import base64
import io


def annotate_capture(capture, directives, path: str) -> str:
    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(base64.b64decode(capture.png_b64))).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    colour = (59, 130, 246, 255)

    def ring(xy, label, number):
        x, y = xy
        for radius, width in ((26, 2), (16, 4)):
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=colour, width=width)
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=colour)
        text = f"{number}. {label}" if label else str(number)
        tw = draw.textlength(text)
        draw.rectangle([x + 22, y + 18, x + 30 + tw, y + 38], fill=(15, 23, 42, 220))
        draw.text((x + 26, y + 22), text, fill=(255, 255, 255, 255))

    for number, d in enumerate(directives, 1):
        if d.box:
            draw.rectangle(d.box, outline=(250, 204, 21, 255), width=2)
        if d.kind == "point" and d.xy:
            ring(d.xy, d.label, number)
        elif d.kind == "arrow" and d.xy and d.xy2:
            draw.line([d.xy, d.xy2], fill=colour, width=4)
            ring(d.xy, d.label, number)
            ring(d.xy2, d.label2, number)
    image.save(path)
    return path
