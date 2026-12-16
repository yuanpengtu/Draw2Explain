"""Render a StructGraph into a structure sketch used as the generator's condition image.

Visual language (identical for training sketches derived from real images and for
planner-produced sketches at inference):
  * components   -> pastel rounded boxes with a darker outline, no text
  * object bbox  -> thin grey dashed silhouette frame
  * cut regions  -> diagonal hatching inside the region
  * panels       -> thin grey frames
  * labels       -> exact black text at the label box + leader line + dot at the anchor
  * flows        -> thick blue arrows through component centres in path order (drawn arrows only)
"""

from __future__ import annotations

import colorsys
import hashlib
import math
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# Fonts are not redistributed with the code: place DejaVuSans.ttf (DejaVu fonts license) and
# NotoSansCJK-Regular.ttc (SIL Open Font License) in ./fonts or point STRUCTPLAN_FONT_DIR at them.
FONT_DIR = Path(os.environ.get("STRUCTPLAN_FONT_DIR", Path(__file__).resolve().parent / "fonts"))
LATIN_FONT = FONT_DIR / "DejaVuSans.ttf"
CJK_FONT = FONT_DIR / "NotoSansCJK-Regular.ttc"
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font(text: str, size: int) -> ImageFont.FreeTypeFont:
    path = CJK_FONT if any(ord(ch) > 0x2E80 for ch in text) else LATIN_FONT
    key = (path.name, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(str(path), size)
    return _FONT_CACHE[key]


def _color(name: str, light: bool) -> tuple[int, int, int]:
    hue = int(hashlib.md5(name.lower().encode()).hexdigest()[:4], 16) / 0xFFFF
    sat, val = (0.28, 0.97) if light else (0.55, 0.55)
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return int(r * 255), int(g * 255), int(b * 255)


def _px(box: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    return (box[0] * width // 1000, box[1] * height // 1000, box[2] * width // 1000, box[3] * height // 1000)


def _center(box: tuple[int, int, int, int]) -> tuple[int, int]:
    return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2


def _dashed_rect(draw: ImageDraw.ImageDraw, box, fill, width: int, dash: int = 14) -> None:
    x1, y1, x2, y2 = box
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        length = math.hypot(bx - ax, by - ay)
        steps = max(1, int(length // dash))
        for i in range(0, steps, 2):
            t0, t1 = i / steps, min(1.0, (i + 1) / steps)
            draw.line((ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1),
                      fill=fill, width=width)


def _hatch(draw: ImageDraw.ImageDraw, box, spacing: int, fill, width: int) -> None:
    x1, y1, x2, y2 = box
    for offset in range(-(y2 - y1), x2 - x1, spacing):
        ax, ay = x1 + offset, y2
        bx, by = x1 + offset + (y2 - y1), y1
        # clip the 45-degree segment to the box
        if ax < x1:
            ay -= x1 - ax
            ax = x1
        if bx > x2:
            by += bx - x2
            bx = x2
        if ay > by:
            draw.line((ax, ay, bx, by), fill=fill, width=width)


def _arrow(draw: ImageDraw.ImageDraw, points, fill, width: int) -> None:
    if len(points) < 2:
        return
    draw.line(points, fill=fill, width=width, joint="curve")
    (ax, ay), (bx, by) = points[-2], points[-1]
    angle = math.atan2(by - ay, bx - ax)
    head = width * 4
    left = (bx - head * math.cos(angle - 0.45), by - head * math.sin(angle - 0.45))
    right = (bx - head * math.cos(angle + 0.45), by - head * math.sin(angle + 0.45))
    draw.polygon([(bx, by), left, right], fill=fill)


def _fit_text(text: str, box: tuple[int, int, int, int]) -> tuple[ImageFont.FreeTypeFont, int, int]:
    """Largest font whose (possibly multi-line) text fits the box; returns font and top-left."""
    bw, bh = max(8, box[2] - box[0]), max(8, box[3] - box[1])
    lines = text.split("\n")
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    size = max(8, min(int(bh * 0.85 / len(lines)), 64))
    while size > 8:
        left, top, right, bottom = probe.multiline_textbbox((0, 0), text, font=_font(text, size), spacing=2)
        if right - left <= bw * 1.05 and bottom - top <= bh * 1.1:
            break
        size -= 1
    font = _font(text, size)
    left, top, right, bottom = probe.multiline_textbbox((0, 0), text, font=font, spacing=2)
    return font, box[0] + (bw - (right - left)) // 2 - left, box[1] + (bh - (bottom - top)) // 2 - top


def render(graph: dict[str, Any], width: int, height: int, draw_labels: bool = True) -> Image.Image:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    scale = max(1, min(width, height) // 512)

    for panel in graph.get("panels", []):
        draw.rectangle(_px(panel["bbox"], width, height), outline=(170, 170, 170), width=scale)
    obj = graph.get("object") or {}
    if obj.get("bbox"):
        _dashed_rect(draw, _px(obj["bbox"], width, height), (120, 120, 120), 2 * scale)

    # big components first so small parts stay visible on top
    components = sorted(graph.get("components", []),
                        key=lambda c: -(c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]))
    centers: dict[str, tuple[int, int]] = {}
    for comp in components:
        box = _px(comp["bbox"], width, height)
        radius = max(2, min(box[2] - box[0], box[3] - box[1]) // 6)
        draw.rounded_rectangle(box, radius=radius, fill=(*_color(comp["name"], True), 200),
                               outline=_color(comp["name"], False), width=2 * scale)
        centers[comp["id"]] = _center(box)

    for cut in graph.get("cut_regions", []):
        box = _px(cut["bbox"], width, height)
        _hatch(draw, box, spacing=12 * scale, fill=(60, 60, 60, 90), width=scale)
        draw.rectangle(box, outline=(40, 40, 40), width=2 * scale)

    for flow in graph.get("flows", []):
        if not flow.get("arrows_drawn", True):
            continue  # inferred-but-undrawn paths would teach the generator to ignore arrows
        points = [centers[c] for c in flow.get("path", []) if c in centers]
        _arrow(draw, points, (30, 90, 220, 230), 4 * scale)

    if draw_labels:
        for label in graph.get("labels", []):
            box = _px(label["bbox"], width, height)
            text = label.get("display") or label["text"]
            font, x, y = _fit_text(text, box)
            anchor = label.get("anchor")
            if anchor and label.get("target"):
                ax, ay = anchor[0] * width // 1000, anchor[1] * height // 1000
                lx = min(max(ax, box[0]), box[2])
                ly = min(max(ay, box[1]), box[3])
                draw.line((lx, ly, ax, ay), fill=(0, 0, 0), width=max(1, scale))
                r = 3 * scale
                draw.ellipse((ax - r, ay - r, ax + r, ay + r), fill=(0, 0, 0))
            draw.multiline_text((x, y), text, fill=(0, 0, 0), font=font, spacing=2, align="center")
    return image


def draw_callouts(image: Image.Image, graph: dict[str, Any]) -> Image.Image:
    """Typeset the graph's callouts (exact text, leader, anchor dot) over a generated plate.

    Same visual language as the sketch's label layer; label boxes and anchors are 0-1000 canvas
    coordinates (layout.place_labels). A white backing keeps text legible over busy pixels.
    """
    image = image.convert("RGB").copy()
    width, height = image.size
    draw = ImageDraw.Draw(image)
    scale = max(1, min(width, height) // 512)
    for label in graph.get("labels", []):
        box = _px(label["bbox"], width, height)
        text = label.get("display") or label["text"]
        font, x, y = _fit_text(text, box)
        anchor = label.get("anchor")
        if anchor and label.get("target"):
            ax, ay = anchor[0] * width // 1000, anchor[1] * height // 1000
            lx = min(max(ax, box[0]), box[2])
            ly = min(max(ay, box[1]), box[3])
            draw.line((lx, ly, ax, ay), fill=(20, 20, 20), width=max(1, scale))
            r = 3 * scale
            draw.ellipse((ax - r, ay - r, ax + r, ay + r), fill=(20, 20, 20))
        left, top, right, bottom = draw.multiline_textbbox((x, y), text, font=font, spacing=2, align="center")
        draw.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill=(255, 255, 255))
        draw.multiline_text((x, y), text, fill=(0, 0, 0), font=font, spacing=2, align="center")
    return image
