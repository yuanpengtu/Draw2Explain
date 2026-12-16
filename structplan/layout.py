"""Deterministic post-processing of planned StructGraphs.

The planner decides *what* is labelled and *which part* each label points to; the
callout geometry is then laid out algorithmically, because LLM-placed label boxes
often overlap parts, collide with each other, or cross leaders:

  * duplicate label texts are removed (benchmark contracts require each label once);
  * every grounded label gets an anchor inside its target component;
  * labels go to the left/right margins (side chosen by anchor x), stacked in anchor-y
    order on each side, so straight leaders never cross;
  * cut regions are clipped to the object silhouette.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from quality import same_text

LABEL_H = 30          # label box height in 0-1000 units (of canvas height)
LABEL_GAP = 18           # visible gap so stacked callouts are not read as one multi-line label
CHAR_W = 11           # approximate text width per character (0-1000 units of canvas width, 3:2)
MARGIN = 20
MAX_UPSCALE = 1.6


def _inside(point, box) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def _clip(box, frame):
    x1, y1 = max(box[0], frame[0]), max(box[1], frame[1])
    x2, y2 = min(box[2], frame[2]), min(box[3], frame[3])
    return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else None


def _match_component(text: str, comps) -> dict | None:
    """Ground an untargeted label by name overlap with a component."""
    words = {w for w in text.lower().replace("-", " ").split() if len(w) > 2}
    best, best_score = None, 0.0
    for comp in comps:
        name = {w for w in comp["name"].lower().replace("-", " ").split() if len(w) > 2}
        if not words or not name:
            continue
        score = len(words & name) / len(words | name)
        if score > best_score:
            best, best_score = comp, score
    return best if best_score >= 0.34 else None


def wrap(text: str, limit: int = 16) -> str:
    """Split a long callout into two balanced lines at the space nearest the middle."""
    if len(text) <= limit or " " not in text or "\n" in text:
        return text
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    cut = min(spaces, key=lambda i: abs(i - len(text) / 2))
    return text[:cut] + "\n" + text[cut + 1:]


def _area(box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _visible_anchor(target: dict, comps, side_left: bool, taken: list) -> list[int]:
    """Pick a point inside the target that is not covered by a smaller part, faces the label
    column, and keeps distance from anchors already used (so leaders stay distinguishable)."""
    box = target["bbox"]
    smaller = [c["bbox"] for c in comps if c is not target and _area(c["bbox"]) < _area(box)]
    candidates = []
    for i in range(1, 10):
        for j in range(1, 10):
            point = [box[0] + (box[2] - box[0]) * i // 10, box[1] + (box[3] - box[1]) * j // 10]
            if any(_inside(point, other) for other in smaller):
                continue
            candidates.append(point)
    if not candidates:
        candidates = [[(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]]

    def cost(point):
        side = (point[0] - box[0]) / max(1, box[2] - box[0])
        side = side if side_left else 1 - side
        crowd = min([abs(point[0] - t[0]) + abs(point[1] - t[1]) for t in taken] or [1000])
        centre = abs(point[1] - (box[1] + box[3]) / 2) / max(1, box[3] - box[1])
        return side + 0.5 * centre - min(crowd, 80) / 40

    return [int(v) for v in min(candidates, key=cost)]


def _stack(items: list[dict], top: int, bottom: int) -> None:
    """Assign y positions in anchor order, spreading evenly and resolving overlaps."""
    if not items:
        return
    items.sort(key=lambda it: it["anchor"][1])
    for item in items:
        item["h"] = int(LABEL_H * (1 + 0.85 * (item["label"].get("_lines", 1) - 1)))
        item["y"] = min(max(item["anchor"][1] - item["h"] // 2, top), bottom - item["h"])
    for previous, current in zip(items, items[1:]):  # push down
        current["y"] = max(current["y"], previous["y"] + previous["h"] + LABEL_GAP)
    overflow = items[-1]["y"] + items[-1]["h"] - bottom
    if overflow > 0:  # push everything up, then re-resolve from the top
        for item in items:
            item["y"] -= overflow
        items[0]["y"] = max(items[0]["y"], top)
        for previous, current in zip(items, items[1:]):
            current["y"] = max(current["y"], previous["y"] + previous["h"] + LABEL_GAP)


def place_labels(graph: dict[str, Any]) -> dict[str, Any]:
    graph = copy.deepcopy(graph)
    comps = {c["id"]: c for c in graph.get("components", [])}
    obj_box = (graph.get("object") or {}).get("bbox")
    if not obj_box and comps:
        boxes = [c["bbox"] for c in comps.values()]
        obj_box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    if not obj_box:
        return graph

    seen, labels = set(), []
    for label in graph.get("labels", []):
        key = label["text"].strip().upper()
        if key in seen:
            continue
        seen.add(key)
        labels.append(label)

    left, right, free = [], [], []
    center_x = (obj_box[0] + obj_box[2]) / 2
    for label in labels:
        target = comps.get(label.get("target") or "") or _match_component(label["text"], comps.values())
        label["display"] = wrap(label["text"])
        lines = label["display"].split("\n")
        width = min(round(27 * CHAR_W), CHAR_W * max(len(line) for line in lines) + 12)  # cap ~300 at CHAR_W=11
        label["_lines"] = len(lines)
        if target is None:
            free.append({"label": label, "anchor": [center_x, (label["bbox"][1] + label["bbox"][3]) // 2],
                         "width": width, "free": True})
            continue
        label["target"] = target["id"]
        box = target["bbox"]
        side_left = (box[0] + box[2]) / 2 < center_x
        anchor = _visible_anchor(target, comps.values(), side_left, [it["anchor"] for it in left + right])
        item = {"label": label, "anchor": anchor, "width": width}
        (left if side_left else right).append(item)
    # balance columns: move the most central anchors to the emptier side
    while abs(len(left) - len(right)) > 2 and min(len(left), len(right)) >= 0:
        source, sink, key = (left, right, lambda it: -it["anchor"][0]) if len(left) > len(right) else \
            (right, left, lambda it: it["anchor"][0])
        source.sort(key=key)
        sink.append(source.pop(0))
    for item in free:  # unmatched labels (titles, notes) fill the emptier column, without leaders
        (left if len(left) <= len(right) else right).append(item)

    # keep the object inside the free band between the label columns
    widest_left = max([it["width"] for it in left], default=0)
    widest_right = max([it["width"] for it in right], default=0)
    top, bottom = MARGIN, 1000 - MARGIN
    _stack(left, top, bottom)
    _stack(right, top, bottom)
    for item in left:
        x1 = max(MARGIN, obj_box[0] - 30 - item["width"])
        item["label"]["bbox"] = [x1, item["y"], min(x1 + item["width"], 1000), item["y"] + item["h"]]
        item["label"]["anchor"] = None if item.get("free") else item["anchor"]
    for item in right:
        x1 = min(obj_box[2] + 30, 1000 - MARGIN - item["width"])
        item["label"]["bbox"] = [x1, item["y"], x1 + item["width"], item["y"] + item["h"]]
        item["label"]["anchor"] = None if item.get("free") else item["anchor"]
    graph["labels"] = [it["label"] for it in left + right]
    graph["label_columns"] = {"left_width": widest_left, "right_width": widest_right}

    graph["cut_regions"] = [
        {**cut, "bbox": clipped} for cut in graph.get("cut_regions", [])
        if (clipped := _clip(cut["bbox"], obj_box))
    ]
    return graph


def fit_object_between_columns(graph: dict[str, Any]) -> dict[str, Any]:
    """Scale/shift object, panels and components (uniformly) into the band between label columns."""
    graph = copy.deepcopy(graph)
    cols = graph.get("label_columns") or {}
    lw, rw = cols.get("left_width", 0), cols.get("right_width", 0)
    boxes = [b for b in [(graph.get("object") or {}).get("bbox")] if b]
    boxes += [c["bbox"] for c in graph.get("components", [])] + [p["bbox"] for p in graph.get("panels", [])]
    if not boxes or (lw == 0 and rw == 0):
        return graph
    obj = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    band = [MARGIN + (lw + 40 if lw else 0), 1000 - MARGIN - (rw + 40 if rw else 0)]
    if band[1] - band[0] < 300:  # very long labels: keep at least 30% of the width for the object
        middle = (band[0] + band[1]) / 2
        band = [middle - 150, middle + 150]
    # fill the band (up to 85% of the height), centred; plans often leave the lower half empty
    scale = min((band[1] - band[0]) / max(1, obj[2] - obj[0]), 850 / max(1, obj[3] - obj[1]), MAX_UPSCALE)
    new_x1 = band[0] + ((band[1] - band[0]) - (obj[2] - obj[0]) * scale) / 2
    new_y1 = 500 - (obj[3] - obj[1]) * scale / 2

    def tx(x: float) -> int:
        return int(round(new_x1 + (x - obj[0]) * scale))

    def ty(y: float) -> int:  # uniform scaling keeps the object's proportions
        return int(round(new_y1 + (y - obj[1]) * scale))

    def move(box):
        return [tx(box[0]), ty(box[1]), tx(box[2]), ty(box[3])]

    if graph.get("object", {}).get("bbox"):
        graph["object"]["bbox"] = move(graph["object"]["bbox"])
    for panel in graph.get("panels", []):
        panel["bbox"] = move(panel["bbox"])
    for comp in graph.get("components", []):
        comp["bbox"] = move(comp["bbox"])
    for cut in graph.get("cut_regions", []):
        cut["bbox"] = move(cut["bbox"])
    for label in graph.get("labels", []):
        if label.get("anchor"):
            label["anchor"] = [tx(label["anchor"][0]), ty(label["anchor"][1])]
    return graph


def postprocess_plan(graph: dict[str, Any]) -> dict[str, Any]:
    """Two passes: place labels to size the columns, fit the object between them, re-place."""
    first = place_labels(graph)
    fitted = fit_object_between_columns(first)
    return place_labels(fitted)


def requested_labels(prompt: str) -> list[str] | None:
    """The explicit label list of a request ('... exact ... labels ...: A; B; C.' or 'Text (verbatim): "A", "B".')."""
    for pattern in (r"(?:exact|these)[^.:\n]{0,60}labels?[^:\n]{0,60}:\s*([^\n]+)", r"Text \(verbatim\):\s*([^\n]+)",
                    r"labels?[^.:\n]{0,80}:\s*([^\n]+)"):
        match = re.search(pattern, prompt, re.I)
        if match:
            body = re.split(r"\.\s+(?=[A-Z][a-z])", match.group(1).strip())[0]  # next sentence ("... . Avoid ...")
            quoted = re.findall(r'"([^"]+)"', body)
            items = quoted or [item.strip().rstrip(".") for item in body.split(";")]
            items = [item for item in items if item]
            if items:
                return items
    return None


def strip_label_request(prompt: str) -> str:
    """The request without its callout instruction (the sentence or line carrying the label list)."""
    for pattern in (r"(?:exact|these)[^.:\n]{0,60}labels?[^:\n]{0,60}:\s*([^\n]+)", r"Text \(verbatim\):\s*([^\n]+)",
                    r"labels?[^.:\n]{0,80}:\s*([^\n]+)"):
        match = re.search(pattern, prompt, re.I)
        if not match:
            continue
        start = max(prompt.rfind(". ", 0, match.start()) + 2, prompt.rfind("\n", 0, match.start()) + 1, 0)
        rest = prompt[match.start():]
        end_match = re.search(r"\.\s+(?=[A-Z][a-z])|\n", rest)
        end = match.start() + (end_match.end() if end_match else len(rest))
        return (prompt[:start] + prompt[end:]).strip()
    return prompt


def _normalized(text: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z\u4e00-\u9fff]+", " ", text.lower()).split())


def filter_labels(graph: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Label only what the request asks for: the benchmark scores label precision against the requested
    list, and every unrequested callout is one more string that can be judged wrong or garbled."""
    graph = copy.deepcopy(graph)
    wanted = requested_labels(prompt)
    if wanted:
        keep = lambda text: any(same_text(text, item) for item in wanted)  # noqa: E731
    else:
        normalized_prompt = _normalized(prompt)
        keep = lambda text: bool(_normalized(text)) and _normalized(text) in normalized_prompt  # noqa: E731
    graph["labels"] = [label for label in graph.get("labels", []) if keep(label["text"])]
    return graph
