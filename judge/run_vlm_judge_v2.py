#!/usr/bin/env python3
"""StructScore judge protocol v2 (v2b): the fixed strong judge (Qwen3-VL-32B + repair-before-fallback) with two
safeguards against text-driven credit, found by controls (typeset callouts with random leader targets keep their
callout-grounding score; callouts that merely name required components raise component recall):

1. Text-masked structure audit. The judge transcribes all visible text with boxes; the boxes are painted out with
   the local background. Components, relations, functional paths, object identity, cutaway clarity and technical
   plausibility are audited on the masked image (with a note that text was removed); label recognition, callout
   decisions, plate requirements, forbidden content, layout legibility and critical errors on the original.
2. Grounding probe. For every required label the audit marks correct, the judge returns the point where that
   label's leader line ends (geometry only); fixed-size crops centred on these points are cut from the masked image
   (so they cannot be read), tiled into one numbered grid, and the judge says per tile whether the part at the
   centre is the named part. Failed labels become "incorrect".

Output format, parsing and scoring are unchanged (same annotation schema as run_vlm_judge.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

import judge_fix  # noqa: E402
import run_vlm_judge_strong as strong  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

jm = strong.judge_module
judge_fix.patch(jm)

TRANSCRIBE = """Transcribe every piece of text visible in this image (labels, titles, numbers, notes), each item with its bounding box.
Answer with JSON only: [{"text": "...", "bbox_2d": [x1, y1, x2, y2]}, ...] using coordinates normalized to 0-1000. Answer [] if there is no text."""
MASK_NOTE = """

NOTE FOR THIS AUDIT: all text in this image has been deliberately painted out. Judge the drawing only: do not
penalize missing or unreadable labels, and decide components, relations and paths from the depicted structure."""
LOCATE = """Each of these labels has a leader line (or arrow) drawn from the text to the drawing. For each label, follow its line and return the point where the line ENDS on the drawing (its tip or dot), regardless of what is drawn there.
Labels: {names}
Answer with JSON only: [{{"label": "<label exactly as given>", "point_2d": [x, y]}}, ...] using coordinates normalized to 0-1000. Omit labels without a visible leader line."""
VERIFY = """This grid shows numbered crops of an engineering illustration (text has been removed). Each crop is centred on one point. For each numbered tile, answer whether the part at the CENTRE of the tile is the named part.
{items}
Answer with JSON only: {{"1": "yes" or "no", "2": ...}}"""
STRUCTURE_FIELDS = ("c", "r", "p")
STRUCTURE_LIKERT = ("object_identity", "cutaway_clarity", "technical_plausibility")
TILE = 320
CROP = 0.22  # crop side as a fraction of the shorter image side, centred on the leader end

state: dict = {}


def json_array(text: str) -> list:
    match = re.search(r"\[.*\]", text, re.S)
    try:
        value = json.loads(match.group(0)) if match else []
    except json.JSONDecodeError:
        return []
    return value if isinstance(value, list) else []


def box_of(item) -> list[int] | None:
    box = item.get("bbox_2d") if isinstance(item, dict) else None
    if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        x1, y1, x2, y2 = (int(max(0, min(1000, v))) for v in box)
        if x2 > x1 and y2 > y1:
            return [x1, y1, x2, y2]
    return None


def mask_text(image: Image.Image, boxes: list[list[int]]) -> Image.Image:
    image = image.convert("RGB").copy()
    width, height = image.size
    draw = ImageDraw.Draw(image)
    for x1, y1, x2, y2 in boxes:
        box = (x1 * width // 1000 - 3, y1 * height // 1000 - 3, x2 * width // 1000 + 3, y2 * height // 1000 + 3)
        w, h = box[2] - box[0], box[3] - box[1]
        if w * h > (0.15 if w > 3 * h else 0.04) * width * height:
            continue
        ring = [image.getpixel((min(max(x, 0), width - 1), min(max(y, 0), height - 1)))
                for x in range(box[0] - 4, box[2] + 5, 4) for y in (box[1] - 4, box[3] + 4)]
        draw.rectangle(box, fill=tuple(sorted(c[k] for c in ring)[len(ring) // 2] for k in range(3)))
    return image


def grounding_probe(judge, labels: list[str]) -> dict[str, bool]:
    """label -> whether the part its leader points to is the named part (judged on unreadable crops)."""
    original, masked = state["image"], state["masked"]
    located = {}
    for item in json_array(judge.respond(original, LOCATE.format(names="; ".join(labels)), max_new_tokens=1024)):
        name = str(item.get("label", "")).strip().upper() if isinstance(item, dict) else ""
        match = next((label for label in labels if label.strip().upper() == name), None)
        point = item.get("point_2d") if isinstance(item, dict) else None
        if match and isinstance(point, list) and len(point) == 2 and all(isinstance(v, (int, float)) for v in point):
            located[match] = [max(0, min(1000, point[0])), max(0, min(1000, point[1]))]
    ok = {label: False for label in labels}
    tiles = [(label, box) for label, box in located.items()]
    if not tiles:
        return ok
    width, height = masked.size
    cols = min(4, len(tiles))
    grid = Image.new("RGB", (cols * TILE, ((len(tiles) + cols - 1) // cols) * (TILE + 28)), "white")
    draw = ImageDraw.Draw(grid)
    half = CROP * min(width, height) / 2
    for index, (label, (px, py)) in enumerate(tiles):
        cx, cy = px * width / 1000, py * height / 1000
        crop = masked.crop((max(0, cx - half), max(0, cy - half), min(width, cx + half), min(height, cy + half)))
        mark = ImageDraw.Draw(crop)  # small centre cross so "the centre" is unambiguous
        mx, my = cx - max(0, cx - half), cy - max(0, cy - half)
        mark.line((mx - 6, my, mx + 6, my), fill=(255, 0, 0), width=2)
        mark.line((mx, my - 6, mx, my + 6), fill=(255, 0, 0), width=2)
        crop.thumbnail((TILE - 8, TILE - 8))
        gx, gy = (index % cols) * TILE, (index // cols) * (TILE + 28)
        grid.paste(crop, (gx + (TILE - crop.width) // 2, gy + 28 + (TILE - crop.height) // 2))
        draw.text((gx + 6, gy + 4), str(index + 1), fill=(200, 0, 0))
    items = "\n".join(f"Tile {i + 1}: {label}" for i, (label, _) in enumerate(tiles))
    answer = judge.respond(grid, VERIFY.format(items=items), max_new_tokens=256)
    match = re.search(r"\{.*\}", answer, re.S)
    try:
        verdicts = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        verdicts = {}
    for i, (label, _) in enumerate(tiles):
        ok[label] = str(verdicts.get(str(i + 1), "")).strip().lower().startswith("y")
    return ok


_observe, _evaluate, _judge_prompt = jm.Judge.observe, jm.Judge.evaluate, jm.judge_prompt


def observe(self, image):
    boxes = [b for b in (box_of(item) for item in json_array(self.respond(image, TRANSCRIBE, max_new_tokens=1536))) if b]
    state.update(image=image.convert("RGB"), masked=mask_text(image, boxes), text_boxes=len(boxes))
    return _observe(self, state["masked"])  # blind inventory of the drawing itself


def judge_prompt(record, blind_observation):
    state["record"] = record
    return _judge_prompt(record, blind_observation)


def evaluate(self, image, contract):
    original_text = _evaluate(self, state["image"], contract)  # counts the attempt (judge_fix)
    if "COMPONENTS c" not in contract:  # compact fallback: nothing to merge
        return original_text
    try:
        merged = jm.extract_json(original_text)
        masked = jm.extract_json(self.respond(state["masked"], contract + MASK_NOTE))
    except Exception:  # noqa: BLE001 - let the protocol's validation and retry logic handle the original text
        return original_text
    for key in STRUCTURE_FIELDS:
        if key in masked:
            merged[key] = masked[key]
    if isinstance(merged.get("l"), dict) and isinstance(masked.get("l"), dict):
        merged["l"].update({k: masked["l"][k] for k in STRUCTURE_LIKERT if k in masked["l"]})
    labels = state["record"]["prompt"].get("required_labels", [])
    decisions = merged.get("a") if isinstance(merged.get("a"), dict) else {}
    correct = [labels[int(k)] for k, v in decisions.items()
               if str(k).isdigit() and int(k) < len(labels) and str(v).strip().lower() == "correct"]
    if correct:
        verdict = grounding_probe(self, correct)
        for k in list(decisions):
            if str(k).isdigit() and int(k) < len(labels) and labels[int(k)] in verdict and not verdict[labels[int(k)]]:
                decisions[k] = "incorrect"
    return json.dumps(merged, ensure_ascii=False)


jm.Judge.observe = observe
jm.Judge.evaluate = evaluate
jm.judge_prompt = judge_prompt

if __name__ == "__main__":
    raise SystemExit(jm.main())
