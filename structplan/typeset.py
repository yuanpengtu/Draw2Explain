"""Typesetting v2 for text-free plates (annotate_plate.py --style v2).

Compared with sketch.draw_callouts over an in-image layout (v1):
  * callout columns live in white margins added beside the drawing, so labels never cover structure;
  * labels that name a view, section or the plate itself (titles, "midship section", "eight cross-sections") become
    captions centred under their localized region instead of leader callouts;
  * callouts in each column are ordered by anchor height (no crossing leaders) and set in one modest size; anchors
    sit on drawn pixels nearest the part centre and coinciding anchors are spread apart;
  * stray pseudo-text that the generator drew anyway is painted out with the local background first, together with
    its orphaned leader strokes (erase_leaders).
All boxes are 0-1000 coordinates of the input image.
"""

from __future__ import annotations

import re

from PIL import Image, ImageDraw

import sketch

CAPTION = re.compile(r"\b(identification|title|view|views|section|sections|cross-sections?|elevation|plan|diagram|"
                     r"legend|table|inset|detail|panel|plate|figure|fig\.?|chart|schematic|layout|arrangement)\b", re.I)
MARGIN_FRAC = 0.24   # width of one callout column, as a fraction of the image width
WRAP = 22


def wrap(text: str, limit: int = WRAP) -> str:
    words, lines, line = text.split(), [], ""
    for word in words:
        if line and len(line) + 1 + len(word) > limit:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join(lines + [line])


def erase(image: Image.Image, boxes: list[list[int]]) -> Image.Image:
    """Paint each 0-1000 box with the median colour of a ring around it."""
    image = image.convert("RGB").copy()
    width, height = image.size
    draw = ImageDraw.Draw(image)
    for x1, y1, x2, y2 in boxes:
        box = (x1 * width // 1000 - 3, y1 * height // 1000 - 3, x2 * width // 1000 + 3, y2 * height // 1000 + 3)
        w, h = box[2] - box[0], box[3] - box[1]
        if w * h > (0.15 if w > 3 * h else 0.04) * width * height:  # too big for a text line or label: not text
            continue
        ring = [image.getpixel((min(max(x, 0), width - 1), min(max(y, 0), height - 1)))
                for x in range(box[0] - 4, box[2] + 5, 4) for y in (box[1] - 4, box[3] + 4)]
        draw.rectangle(box, fill=tuple(sorted(c[k] for c in ring)[len(ring) // 2] for k in range(3)))
    return image


def foreground(image: Image.Image) -> tuple[tuple[int, int, int], Image.Image]:
    """Background colour (median of the border) and the mask of pixels that differ from it."""
    from PIL import ImageChops

    width, height = image.size
    border = [image.getpixel((x, y)) for x in range(0, width, 8) for y in (0, height - 1)] + \
             [image.getpixel((x, y)) for y in range(0, height, 8) for x in (0, width - 1)]
    bg = tuple(sorted(c[k] for c in border)[len(border) // 2] for k in range(3))
    diff = ImageChops.difference(image, Image.new("RGB", image.size, bg)).split()
    return bg, ImageChops.lighter(ImageChops.lighter(diff[0], diff[1]), diff[2]).point(lambda v: 255 if v > 40 else 0)


def erase_leaders(image: Image.Image, boxes: list[list[int]]) -> Image.Image:
    """Paint out the generator's own leader lines: thin strokes on the background connected to a stray text box.

    The text-free generator still draws pseudo-callouts (gibberish + leader); erase() removes the text, this removes
    the now orphaned leaders. A stroke counts as thin if a morphological opening deletes it; strokes adjacent to the
    drawing's thick structure are kept, so only the part of a leader that crosses empty background is removed.
    """
    from PIL import ImageChops, ImageFilter

    image = image.convert("RGB")
    width, height = image.size
    bg, mask = foreground(image)
    k = max(5, round(min(width, height) * 0.006)) | 1
    thick = mask.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
    thin = ImageChops.subtract(mask, thick.filter(ImageFilter.MaxFilter(k))).filter(ImageFilter.MaxFilter(3))
    pixels = thin.load()
    pad = round(0.02 * max(width, height))
    cap = 0.006 * width * height  # a leader is at most ~0.7 image widths long and a few pixels wide
    for x1, y1, x2, y2 in boxes:
        box = (max(0, x1 * width // 1000 - pad), max(0, y1 * height // 1000 - pad),
               min(width - 1, x2 * width // 1000 + pad), min(height - 1, y2 * height // 1000 + pad))
        for y in range(box[1], box[3] + 1, 2):
            for x in range(box[0], box[2] + 1, 2):
                if pixels[x, y] == 255:
                    before = thin.histogram()[128]
                    ImageDraw.floodfill(thin, (x, y), 128)
                    if thin.histogram()[128] - before > cap:  # a thin-line drawing, not a leader: keep it
                        ImageDraw.floodfill(thin, (x, y), 64)
    leaders = thin.point(lambda v: 255 if v == 128 else 0).filter(ImageFilter.MaxFilter(3))
    leaders = ImageChops.subtract(leaders, thick)
    return Image.composite(Image.new("RGB", image.size, bg), image, leaders)


def snap(drawn, box: list[int], width: int, height: int) -> tuple[float, float]:
    """The drawn (non-background) pixel nearest to the box centre, searched in rings inside the box."""
    x1, y1, x2, y2 = (box[0] * width / 1000, box[1] * height / 1000, box[2] * width / 1000, box[3] * height / 1000)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    step = max(2, round(min(width, height) * 0.004))
    for r in range(0, round(max(x2 - x1, y2 - y1) / 2) + step, step):
        ring = [(cx + dx, cy + dy) for dx in range(-r, r + 1, step) for dy in (-r, r)] + \
               [(cx + dx, cy + dy) for dy in range(-r, r + 1, step) for dx in (-r, r)]
        hits = [(x, y) for x, y in ring if x1 <= x <= x2 and y1 <= y <= y2 and 0 <= x < width and 0 <= y < height
                and drawn[int(x), int(y)]]
        if hits:
            return min(hits, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
    return cx, cy


def iou(a: list[int], b: list[int]) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def is_caption(label: str) -> bool:
    return bool(CAPTION.search(label))


def typeset(image: Image.Image, labels: list[str], boxes: dict[str, list[int]]) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    font_size = max(14, round(height * 0.021))
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    callouts, captions, loose = [], [], []
    for text in labels:
        box = boxes.get(text)
        if is_caption(text):
            captions.append((text, box))
        elif box and text == labels[0] and ((box[2] - box[0]) * (box[3] - box[1]) > 350_000 or (
                "__object__" in boxes and iou(box, boxes["__object__"]) > 0.6)):  # names the whole object: title
            captions.append((text, None))
        elif box:
            callouts.append({"text": text, "box": box, "anchor": ((box[0] + box[2]) / 2 * width / 1000,
                                                                (box[1] + box[3]) / 2 * height / 1000)})
        else:
            loose.append(text)
    left = [c for c in callouts if c["anchor"][0] < width / 2]
    right = [c for c in callouts if c["anchor"][0] >= width / 2]
    while abs(len(left) - len(right)) > 2:  # balance: move the most central anchor to the emptier side
        source, sink = (left, right) if len(left) > len(right) else (right, left)
        source.sort(key=lambda c: abs(c["anchor"][0] - width / 2))
        sink.append(source.pop(0))
    bg, drawn = foreground(image)
    drawn = drawn.load()
    paper = bg if sum(bg) > 3 * 200 else (255, 255, 255)  # margins continue a light background; dark -> white
    for items in (left, right):  # anchor on drawn pixels near the part centre
        placed = []
        for item in sorted(items, key=lambda c: c["anchor"][1]):
            ax, ay = snap(drawn, item["box"], width, height)
            for px, py in placed:  # spread anchors that would coincide, within the part box
                if abs(px - ax) < width * 0.02 and abs(py - ay) < height * 0.02:
                    ay = min(item["box"][3] * height / 1000 - 2, ay + height * 0.03)
            placed.append((ax, ay))
            item["anchor"] = (ax, ay)
    for text in loose:  # parts the grounding model did not find: listed in the emptier column, no leader
        (left if len(left) <= len(right) else right).append({"text": text, "anchor": None})
    def text_width(text: str) -> int:
        l, t, r, b = probe.multiline_textbbox((0, 0), wrap(text), font=sketch._font(text, font_size), spacing=3)
        return r - l

    widest = max([text_width(c["text"]) for c in left + right], default=0)
    column = max(round(width * MARGIN_FRAC), widest + 2 * font_size)  # never clip a label
    pad_left, pad_right = (column if left else 0), (column if right else 0)
    canvas = Image.new("RGB", (width + pad_left + pad_right, height), paper)
    canvas.paste(image, (pad_left, 0))
    draw = ImageDraw.Draw(canvas)
    line_w = max(1, height // 700)

    def stack(items: list[dict], x0: int, align_right: bool) -> None:
        items.sort(key=lambda c: c["anchor"][1] if c["anchor"] else height)
        gap = font_size // 2
        sized = []
        for item in items:
            text = wrap(item["text"])
            font = sketch._font(text, font_size)
            l, t, r, b = probe.multiline_textbbox((0, 0), text, font=font, spacing=3)
            sized.append((item, text, font, r - l, b - t))
        total = sum(h for *_, h in sized) + gap * max(0, len(sized) - 1)
        y = max(gap, (height - total) // 2) if total < height else gap
        ys = []
        for item, text, font, w, h in sized:  # place near the anchor, never above the previous label
            want = (item["anchor"][1] - h / 2) if item["anchor"] else y
            y = max(y, min(want, height - h - gap))
            ys.append(y)
            y += h + gap
        overflow = ys[-1] + sized[-1][4] - (height - gap) if ys else 0
        if overflow > 0:
            ys = [v - overflow for v in ys]
        for (item, text, font, w, h), y in zip(sized, ys):
            x = x0 + column - w - font_size // 2 if align_right else x0 + font_size // 2
            draw.multiline_text((x, y), text, fill=(15, 15, 15), font=font, spacing=3, align="right" if align_right else "left")
            if item["anchor"]:
                ax, ay = item["anchor"][0] + pad_left, item["anchor"][1]
                lx = x + w + 4 if align_right else x - 4
                ly = y + h / 2
                leaders.append((lx, ly, ax, ay))

    leaders: list[tuple[float, float, float, float]] = []
    stack(left, 0, True)
    stack(right, pad_left + width, False)
    halo, r = max(1, line_w), 2 * line_w + 1
    for lx, ly, ax, ay in leaders:  # light casing first, so leaders stay visible over dark structure
        draw.line((lx, ly, ax, ay), fill=paper, width=line_w + 2 * halo)
        draw.ellipse((ax - r - halo, ay - r - halo, ax + r + halo, ay + r + halo), fill=paper)
    for lx, ly, ax, ay in leaders:
        draw.line((lx, ly, ax, ay), fill=(25, 25, 25), width=line_w)
        draw.ellipse((ax - r, ay - r, ax + r, ay + r), fill=(25, 25, 25))
    for text, box in captions:  # under the localized view, else as a title line at the top
        font = sketch._font(text, font_size)
        l, t, r, b = probe.textbbox((0, 0), text, font=font)
        if box:
            cx = pad_left + (box[0] + box[2]) / 2 * width / 1000
            cy = min(box[3] * height / 1000 + font_size * 0.4, height - (b - t) - 4)
        else:
            cx, cy = pad_left + width / 2, font_size * 0.6
        x = min(max(cx - (r - l) / 2, pad_left + 4), pad_left + width - (r - l) - 4)
        draw.rectangle((x - 4, cy - 2, x + (r - l) + 4, cy + (b - t) + 6), fill=paper)
        draw.text((x - l, cy - t), text, fill=(15, 15, 15), font=font)
    return canvas
