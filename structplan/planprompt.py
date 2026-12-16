"""Verbalize a laid-out StructGraph plan as a composition brief appended to the prompt.

Training-free StructPlan variant: strong T2I models already render clean text, but
they drop, duplicate or mis-point callouts and improvise part arrangement. The brief
spells out the planned arrangement, the functional flow and the exact callout list
(column, order, target part) so the model can follow it without any conditioning
image or fine-tuning.
"""

from __future__ import annotations


def _where(box) -> str:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    horizontal = "left" if cx < 400 else "right" if cx > 600 else "centre"
    vertical = "upper" if cy < 400 else "lower" if cy > 600 else "middle"
    return "centre" if (horizontal, vertical) == ("centre", "middle") else f"{vertical} {horizontal}"


def plan_brief(graph: dict, max_parts: int = 14, minimal: bool = True) -> str:
    """minimal=True lists only the view and the exact callout columns: with part lists, relations and
    "-> part" hints the model renders the hints as extra text and labels the listed parts again."""
    if minimal:
        return minimal_brief(graph)
    comps = {c["id"]: c for c in graph.get("components", [])}
    obj = (graph.get("object") or {}).get("name") or "object"
    view = graph.get("view") or "cutaway"
    lines = [f"Composition plan (follow it exactly):",
             f"- One {view.replace('_', ' ')} view of the {obj}, filling the central part of the canvas, "
             "with callout columns in the left and right margins."]
    if graph.get("cut_regions"):
        lines.append("- Part of the outer casing is cut away to expose the internal parts named below.")
    labelled = [l.get("target") for l in graph.get("labels", []) if l.get("target") in comps]
    ordered = list(dict.fromkeys(labelled)) + [cid for cid in comps if cid not in labelled]
    parts = sorted((comps[cid] for cid in ordered[:max_parts]), key=lambda c: (c["bbox"][0] + c["bbox"][2]))
    if parts:
        lines.append("- Parts, from left to right: " + "; ".join(f"{c['name']} ({_where(c['bbox'])})" for c in parts) + ".")
    relations = []
    for rel in graph.get("relations", [])[:8]:
        subject, target = comps.get(rel.get("subject")), comps.get(rel.get("object"))
        if subject and target and rel.get("predicate"):
            relations.append(f"{subject['name']} {rel['predicate'].replace('_', ' ')} {target['name']}")
    if relations:
        lines.append("- Physical relations: " + "; ".join(relations) + ".")
    for flow in graph.get("flows", [])[:3]:
        path = [comps[cid]["name"] for cid in flow.get("path", []) if cid in comps]
        if len(path) >= 2:
            lines.append(f"- {str(flow.get('medium') or 'flow').capitalize()} path: " + " -> ".join(path)
                         + (" (show with arrows)." if flow.get("arrows_drawn") else "."))
    left = [l for l in graph.get("labels", []) if l["bbox"][0] < 500]
    right = [l for l in graph.get("labels", []) if l["bbox"][0] >= 500]

    def column(labels) -> str:
        items = []
        for label in sorted(labels, key=lambda l: l["bbox"][1]):
            target = comps.get(label.get("target") or "")
            items.append(f'"{label["text"]}"' + (f" -> {target['name']}" if target else ""))
        return "; ".join(items)

    lines.append("- Callouts: each text below is written exactly once, verbatim, in small clean sans-serif type, "
                 "with a thin straight leader line ending on the named part:")
    if left:
        lines.append("  left margin, top to bottom: " + column(left) + ".")
    if right:
        lines.append("  right margin, top to bottom: " + column(right) + ".")
    lines.append("- No repeated labels and no extra text beyond these callouts and any title, table or legend the "
                 "request above explicitly asks for.")
    return "\n".join(lines)


def minimal_brief(graph: dict) -> str:
    obj = (graph.get("object") or {}).get("name") or "object"
    view = (graph.get("view") or "cutaway").replace("_", " ")
    labels = graph.get("labels", [])
    left = [l["text"] for l in sorted(labels, key=lambda l: l["bbox"][1]) if l["bbox"][0] < 500]
    right = [l["text"] for l in sorted(labels, key=lambda l: l["bbox"][1]) if l["bbox"][0] >= 500]
    lines = [f"Layout: one {view} view of the {obj} in the centre; the callouts sit in the left and right margins, "
             f"exactly {len(left) + len(right)} of them, each written once, verbatim, with its leader line ending on "
             "the part it names."]
    if left:
        lines.append("Left margin, top to bottom: " + "; ".join(left) + ".")
    if right:
        lines.append("Right margin, top to bottom: " + "; ".join(right) + ".")
    return "\n".join(lines)


def textfree_brief(graph: dict) -> str:
    obj = (graph.get("object") or {}).get("name") or "object"
    view = (graph.get("view") or "cutaway").replace("_", " ")
    return (f"Layout: one {view} view of the {obj} in the centre, with empty left and right margins (callouts are "
            "typeset afterwards). Draw no text, letters, numbers, labels or leader lines anywhere in the image.")
