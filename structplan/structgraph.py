"""StructGraph: the explicit structure representation shared by annotator, planner,
sketch renderer and verifier.

Coordinates are integers in [0, 1000] relative to image width/height
(x1, y1, x2, y2), matching Qwen-VL grounding conventions.
"""

from __future__ import annotations

import json
import re
from typing import Any

LIST_KEYS = ("panels", "cut_regions", "components", "labels", "relations", "flows")
RELATIONS = (
    "inside", "surrounds", "mounted_on", "connected_to", "meshes_with",
    "coaxial_with", "supports", "drives", "adjacent_to", "above", "below",
    "left_of", "right_of", "passes_through",
)

SCHEMA_TEXT = """{
  "object": {"name": "<primary engineered object>", "bbox": [x1, y1, x2, y2]},
  "view": "cutaway | cross_section | exploded | orthographic | perspective | mixed",
  "style": {"medium": "line_art | shaded_drawing | color_render | photo | mixed",
            "background": "<white | paper | dark | scene>"},
  "panels": [{"role": "main | detail | section | exterior | table | legend | title",
              "bbox": [x1, y1, x2, y2]}],
  "cut_regions": [{"kind": "cutaway | section", "bbox": [x1, y1, x2, y2]}],
  "components": [{"id": "c1", "name": "<physical part name>", "bbox": [x1, y1, x2, y2]}],
  "labels": [{"text": "<verbatim text>", "bbox": [x1, y1, x2, y2],
              "target": "<component id or null>", "anchor": [x, y]}],
  "relations": [{"subject": "c1", "predicate": "<relation>", "object": "c2"}],
  "flows": [{"medium": "<air | fuel | water | power | paper | ...>",
             "path": ["c1", "c2", "c3"], "arrows_drawn": true}]
}"""

# annotation omits "relations": they are not rendered into sketches and cost ~30% of output tokens
ANNOTATE_SCHEMA_TEXT = "\n".join(line for line in SCHEMA_TEXT.splitlines() if '"relations"' not in line)

ANNOTATE_PROMPT = """You are annotating an engineering structure illustration for a dataset.
Return ONE JSON object (no markdown, no commentary) with exactly this schema:
{schema}

Rules:
- Coordinates are integers 0-1000 relative to the image (x1,y1 top-left; x2,y2 bottom-right).
- "components": every distinct physical part that is visible (up to 30, most important first), with a tight box. Use precise engineering names.
- "labels": every piece of text drawn in the image, including callout words, reference numerals (e.g. "24"), letters, titles and table text.
  For a callout with a leader line or arrow, "target" is the id of the component it points to and "anchor" is the point where the leader ends on that component. Otherwise target=null, anchor=null.
- If a numeral or letter label points at a part whose name you can infer, still keep text verbatim and give the component a descriptive name.
- "cut_regions": areas where the outer shell is removed or sectioned to expose the interior (hatching, cut edges).
- "flows": functional paths (fluid, gas, power, material) that are drawn or clearly implied by the structure; "arrows_drawn" says whether arrows are visible.
- Use [] for empty lists. Do not invent parts that are not visible.
{hint}"""


def build_prompt(hint_components: list[str] | None = None, object_name: str | None = None) -> str:
    hint = ""
    if hint_components or object_name:
        parts = ", ".join(hint_components or [])
        hint = (
            "\nA prior caption (may be incomplete or partly wrong) mentions"
            + (f" the object '{object_name}'" if object_name else "")
            + (f" and parts: {parts}" if parts else "")
            + ". Verify against the image; only keep what is visible."
        )
    return ANNOTATE_PROMPT.format(schema=ANNOTATE_SCHEMA_TEXT, hint=hint)


def _clip_box(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = (max(0, min(1000, int(round(float(v))))) for v in value)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _clip_point(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        return [max(0, min(1000, int(round(float(v))))) for v in value]
    except (TypeError, ValueError):
        return None


def extract_json(text: str, require: str | None = "components") -> dict[str, Any] | None:
    """Parse the last balanced JSON object in a model response (preferring one containing
    `require`), so draft fragments inside reasoning text are not mistaken for the answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    found: list[dict[str, Any]] = []
    start = text.find("{")
    while start != -1:
        depth, in_str, escape = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if in_str:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_str = False
            elif char == '"':
                in_str = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(value, dict):
                        found.append(value)
                    start = index  # continue scanning after this object
                    break
        start = text.find("{", start + 1)
    if not found:
        return None
    preferred = [value for value in found if require and require in value]
    return (preferred or found)[-1]


def normalize(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate/clip a raw StructGraph; drop malformed entries instead of failing."""
    raw = {k: (v if not k in LIST_KEYS or isinstance(v, list) else []) for k, v in raw.items()}
    out: dict[str, Any] = {}
    obj = raw.get("object")
    if not isinstance(obj, dict):
        obj = {"name": obj if isinstance(obj, str) else ""}
    out["object"] = {"name": str(obj.get("name") or "").strip()[:200], "bbox": _clip_box(obj.get("bbox"))}
    out["view"] = str(raw.get("view") or "").strip()[:40]
    style = raw.get("style") if isinstance(raw.get("style"), dict) else {}
    out["style"] = {"medium": str(style.get("medium") or "")[:40], "background": str(style.get("background") or "")[:40]}
    out["panels"] = [
        {"role": str(p.get("role") or "")[:20], "bbox": b}
        for p in raw.get("panels") or [] if isinstance(p, dict) and (b := _clip_box(p.get("bbox")))
    ]
    out["cut_regions"] = [
        {"kind": str(c.get("kind") or "")[:20], "bbox": b}
        for c in raw.get("cut_regions") or [] if isinstance(c, dict) and (b := _clip_box(c.get("bbox")))
    ]
    components, ids = [], set()
    for index, comp in enumerate(raw.get("components") or []):
        if not isinstance(comp, dict):
            continue
        box = _clip_box(comp.get("bbox"))
        name = str(comp.get("name") or "").strip()[:120]
        if not box or not name:
            continue
        cid = str(comp.get("id") or f"c{index + 1}")[:12]
        if cid in ids:
            cid = f"c{index + 1}_{len(ids)}"
        ids.add(cid)
        components.append({"id": cid, "name": name, "bbox": box})
    out["components"] = components[:60]
    labels = []
    for label in raw.get("labels") or []:
        if not isinstance(label, dict):
            continue
        text = str(label.get("text") or "").strip()[:200]
        box = _clip_box(label.get("bbox"))
        if not text or not box:
            continue
        target = label.get("target")
        target = str(target) if target is not None and str(target) in ids else None
        labels.append({"text": text, "bbox": box, "target": target,
                       "anchor": _clip_point(label.get("anchor")) if target else None})
    out["labels"] = labels[:120]
    out["relations"] = [
        {"subject": str(r["subject"]), "predicate": str(r.get("predicate") or "")[:30], "object": str(r["object"])}
        for r in raw.get("relations") or []
        if isinstance(r, dict) and str(r.get("subject")) in ids and str(r.get("object")) in ids
    ][:80]
    flows = []
    for flow in raw.get("flows") or []:
        if not isinstance(flow, dict):
            continue
        path = [str(p) for p in flow.get("path") or [] if str(p) in ids]
        if len(path) >= 2:
            flows.append({"medium": str(flow.get("medium") or "")[:30], "path": path,
                          "arrows_drawn": bool(flow.get("arrows_drawn"))})
    out["flows"] = flows[:10]
    return out


def stats(graph: dict[str, Any]) -> dict[str, int]:
    return {
        "components": len(graph.get("components", [])),
        "labels": len(graph.get("labels", [])),
        "grounded_labels": sum(1 for l in graph.get("labels", []) if l.get("target")),
        "relations": len(graph.get("relations", [])),
        "flows": len(graph.get("flows", [])),
        "cut_regions": len(graph.get("cut_regions", [])),
    }
