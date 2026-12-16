#!/usr/bin/env python3
"""Typeset the requested callouts onto text-free plates (gen_structplan.py --textfree).

For every generated plate whose prompt requests labels, a VLM localizes the part each label names
(Qwen3-VL grounding), layout.place_labels puts the exact label texts into the side margins with leaders
ending on the localized parts, and sketch.draw_callouts typesets them. Labels whose part is not found are
still written (without a leader). Plates of prompts without requested labels are copied unchanged.

Input and output are generation shard tars (same layout and manifest as gen_structplan.py), so the output
directory can be collected and judged like any generation run.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import os
from pathlib import Path
import re
import sys
import tarfile

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from env_setup import fetch_model, store  # noqa: E402

os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
for _var in [v for v in os.environ if v.startswith(("TORCHELASTIC_", "MASTER_", "GROUP_", "ROLE_"))] + \
        ["RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"]:
    os.environ.pop(_var, None)

from annotate_struct import VLMS  # noqa: E402
import layout  # noqa: E402
from quality import same_text  # noqa: E402
import sketch  # noqa: E402
import typeset  # noqa: E402
from repair_labels import TRANSCRIBE, parse_items  # noqa: E402

LOCATE = """Locate parts in this engineering illustration. For each name in the list that refers to something visible, return its bounding box. Also return the bounding box of the whole illustrated object as "__object__".
Names: {names}
Answer with JSON only: [{{"label": "<name exactly as given>", "bbox_2d": [x1, y1, x2, y2]}}, ...] using coordinates normalized to 0-1000."""


# required "components" that are plate elements rather than parts
PLATE_ELEMENTS = re.compile(r"\b(cutaway|cut-away|legend|typography|callouts?|labels?|inset|view|panel|title|table|detail|"
                  r"section|diagram|plate|scale|dimensions?|arrows?|key|notes?|complete)\b", re.I)


def covers(label: str, component: str) -> bool:
    """Whether a requested label already names this required component (same text or word overlap)."""
    a = set(re.findall(r"[a-z0-9]+", label.lower()))
    b = set(re.findall(r"[a-z0-9]+", component.lower()))
    return same_text(label, component) or (bool(a & b) and len(a & b) / min(len(a), len(b)) >= 0.6)


def parse_boxes(text: str, names: list[str]) -> dict[str, list[int]]:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return {}
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    wanted = {name.upper(): name for name in names + ["__object__"]}
    boxes = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        name = wanted.get(str(item.get("label", "")).strip().upper())
        box = item.get("bbox_2d")
        if name and isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            x1, y1, x2, y2 = (int(max(0, min(1000, v))) for v in box)
            if x2 > x1 and y2 > y1:
                boxes[name] = [x1, y1, x2, y2]
    return boxes


def callout_graph(labels: list[str], boxes: dict[str, list[int]]) -> dict:
    parts, items = [], []
    for i, text in enumerate(labels):
        box = boxes.get(text)
        if box:
            parts.append({"id": f"p{i}", "name": text, "bbox": box})
        items.append({"text": text, "target": f"p{i}" if box else None, "bbox": [0, 500, 0, 500 + layout.LABEL_H]})
    graph = {"components": parts, "labels": items}
    if "__object__" in boxes:
        graph["object"] = {"bbox": boxes["__object__"]}
    elif not parts:
        graph["object"] = {"bbox": [250, 150, 750, 850]}
    return layout.place_labels(graph)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", required=True, help="directory with text-free generation shard tars")
    parser.add_argument("--prompts", default="data/prompts_official_312.jsonl")
    parser.add_argument("--output-dir", required=True, help="directory receiving the output shard tars")
    parser.add_argument("--vlm", choices=sorted(VLMS), default="qwen3-vl-8b")
    parser.add_argument("--extra-components", type=int, default=0,
                        help="also call out up to N required components the label list does not name (the judges "
                             "verify component presence and relations; a callout makes a part identifiable)")
    parser.add_argument("--unlabeled-components", type=int, default=0,
                        help="for requests without a label list, call out up to N required components (no label score "
                             "applies there; the callouts make the parts identifiable)")
    parser.add_argument("--extras-located-only", action="store_true",
                        help="drop extra component callouts whose part the grounding model does not find (never claim "
                             "a part that is not visibly drawn)")
    parser.add_argument("--control-random-boxes", action="store_true",
                        help="judge-sensitivity control: replace every localized part box by a random box of the same "
                             "size (leaders point at arbitrary places; label texts unchanged)")
    parser.add_argument("--style", choices=["v1", "v2"], default="v1",
                        help="v2: erase stray text, callouts in added side margins, view/title labels as captions "
                             "(typeset.py)")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--work-root", default="work/annotate_plate")
    args = parser.parse_args()
    from PIL import Image
    from vllm import LLM, SamplingParams

    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    tars = sorted(p.name for p in Path(args.gen).glob("*.tar"))
    mine = tars[args.shard_index :: args.shard_count]
    prompts_path = Path(args.prompts)
    prompts = {p["id"]: p for p in map(json.loads, prompts_path.read_text().splitlines()) if p}

    llm = LLM(model=fetch_model(*VLMS[args.vlm]), max_model_len=8192, gpu_memory_utilization=0.92,
              limit_mm_per_prompt={"image": 1}, mm_processor_kwargs={"max_pixels": 1280 * 1280},
              max_num_seqs=64)
    sampling = SamplingParams(temperature=0.0, max_tokens=1024)
    for name in mine:
        with tarfile.open(Path(args.gen) / name) as handle:
            members = {m.name: handle.extractfile(m).read() for m in handle if m.isfile()}
        manifest_name = next(n for n in members if n.endswith("run_manifest.jsonl"))
        base = Path(manifest_name).parent
        rows = [json.loads(line) for line in members[manifest_name].decode().splitlines() if line]
        todo = []
        for row in rows:
            prompt = prompts.get(row["prompt_id"], {})
            labels = list(prompt.get("required_labels") or [])
            if labels and args.extra_components:
                upper = all(label == label.upper() for label in labels)
                extra = [c for c in prompt.get("required_components") or []
                         if not PLATE_ELEMENTS.search(c) and not any(covers(label, c) for label in labels)]
                labels += [c.upper() if upper else c for c in extra[: args.extra_components]]
            elif not labels and args.unlabeled_components:
                labels = [c.upper() for c in prompt.get("required_components") or []
                          if not PLATE_ELEMENTS.search(c)][: args.unlabeled_components]
            if labels:
                todo.append((row, labels, (base / row["output_path"]).as_posix()))
        conversations = [[{"role": "user", "content": [
            {"type": "image_pil", "image_pil": Image.open(io.BytesIO(members[member])).convert("RGB")},
            {"type": "text", "text": LOCATE.format(names="; ".join(labels))}]}] for _, labels, member in todo]
        outputs = llm.chat(conversations, sampling, use_tqdm=False) if conversations else []
        stray = [None] * len(todo)
        if args.style == "v2" and todo:  # the generator's leftover pseudo-text, to be painted out
            # text-heavy plates need long answers: at 1024 tokens the JSON was cut off and nothing got erased
            transcripts = llm.chat([[{"role": "user", "content": [
                {"type": "image_pil", "image_pil": Image.open(io.BytesIO(members[member])).convert("RGB")},
                {"type": "text", "text": TRANSCRIBE}]}] for _, _, member in todo],
                SamplingParams(temperature=0.0, max_tokens=4096), use_tqdm=False)
            stray = [[item["bbox"] for item in parse_items(t.outputs[0].text)] for t in transcripts]
        located = 0
        for (row, labels, member), output, erase in zip(todo, outputs, stray):
            boxes = parse_boxes(output.outputs[0].text, labels)
            if args.control_random_boxes:
                rng = random.Random(row["run_id"])
                boxes = {name: (lambda w, h: (lambda x, y: [x, y, x + w, y + h])(rng.randint(0, 1000 - w),
                                                                                 rng.randint(0, 1000 - h)))(
                             b[2] - b[0], b[3] - b[1]) for name, b in boxes.items()}
            if args.extras_located_only:
                required = set(prompts.get(row["prompt_id"], {}).get("required_labels") or [])
                labels = [label for label in labels if label in required or label in boxes]
            located += sum(1 for label in labels if label in boxes)
            if args.style == "v2":
                raw = Image.open(io.BytesIO(members[member]))
                plate = typeset.erase(typeset.erase_leaders(raw, erase or []), erase or [])
                image = typeset.typeset(plate, labels, boxes)
            else:
                image = sketch.draw_callouts(Image.open(io.BytesIO(members[member])), callout_graph(labels, boxes))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            members[member] = buffer.getvalue()
            row["output_sha256"] = hashlib.sha256(members[member]).hexdigest()
            row["annotation"] = {"located": sorted(boxes), "labels": labels, "boxes": boxes, "stray": erase or []}
        members[manifest_name] = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                         for r in rows).encode()
        out = work / f"out-{name}"
        with tarfile.open(out, "w") as handle:
            for member, payload in members.items():
                info = tarfile.TarInfo(member)
                info.size = len(payload)
                handle.addfile(info, io.BytesIO(payload))
        store(out, Path(args.output_dir) / name)
        total = sum(len(labels) for _, labels, _ in todo)
        print(f"[annotate] {name}: {len(todo)} plates, located {located}/{total} parts", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
