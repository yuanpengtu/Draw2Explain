#!/usr/bin/env python3
"""Verify-and-repair pass for callout text on generated plates.

A VLM transcribes every visible string with its box, letter by letter. Against the prompt's requested labels:
  * a misspelled first copy of a requested label (best match above the similarity threshold, not exact) is
    covered with the local background colour and re-typeset exactly in its own box;
  * repeated copies of a requested label are covered (the first copy stays);
  * exact labels and unrelated text are left untouched.
Leaders, parts and layout come from the generator unchanged. Input/output are generation shard tars.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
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
from quality import best_match, norm  # noqa: E402
import sketch  # noqa: E402

TRANSCRIBE = """Transcribe every piece of text visible in this image exactly as it is written, letter by letter, keeping any misspellings, missing or extra letters. Give each separate text item (one callout label, title or note) with its bounding box.
Answer with JSON only: [{"text": "...", "bbox_2d": [x1, y1, x2, y2]}, ...] using coordinates normalized to 0-1000."""


ITEM = re.compile(r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"bbox_2d"\s*:\s*\[([^\]]*)\]\s*\}')


def parse_items(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        items = None
    if not isinstance(items, list):  # truncated or malformed answer: keep every complete item instead of none
        items = []
        for found in ITEM.finditer(text):
            try:
                items.append({"text": json.loads(f'"{found.group(1)}"'),
                              "bbox_2d": [float(v) for v in found.group(2).split(",")]})
            except ValueError:
                continue
    out = []
    for item in items if isinstance(items, list) else []:
        box = item.get("bbox_2d") if isinstance(item, dict) else None
        if isinstance(item, dict) and isinstance(item.get("text"), str) and isinstance(box, list) and len(box) == 4 \
                and all(isinstance(v, (int, float)) for v in box):
            x1, y1, x2, y2 = (int(max(0, min(1000, v))) for v in box)
            if x2 > x1 and y2 > y1:
                out.append({"text": item["text"].strip(), "bbox": [x1, y1, x2, y2]})
    return out


def repair(image, items: list[dict], requested: list[str]):
    """Returns the repaired image and counts of retyped and removed strings."""
    from PIL import ImageDraw
    image = image.convert("RGB").copy()
    width, height = image.size
    draw = ImageDraw.Draw(image)
    seen, retyped, removed = set(), 0, 0
    for item in sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0])):
        hit = best_match(item["text"], requested)
        if hit is None:
            continue
        exact = norm(item["text"]) == norm(hit)
        if exact and hit not in seen:
            seen.add(hit)
            continue
        x1, y1, x2, y2 = item["bbox"]
        box = (x1 * width // 1000 - 2, y1 * height // 1000 - 2, x2 * width // 1000 + 2, y2 * height // 1000 + 2)
        ring = [image.getpixel((min(max(x, 0), width - 1), min(max(y, 0), height - 1)))
                for x in (box[0] - 3, box[2] + 3) for y in range(box[1], box[3] + 1, 4)]
        background = tuple(sorted(c[k] for c in ring)[len(ring) // 2] for k in range(3))
        draw.rectangle(box, fill=background)
        if hit in seen:  # a repeated copy: the first one stays
            removed += 1
            continue
        seen.add(hit)
        font, x, y = sketch._fit_text(hit, box)
        draw.text((x, y), hit, fill=(0, 0, 0), font=font)
        retyped += 1
    return image, retyped, removed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", required=True, help="directory with generation shard tars")
    parser.add_argument("--prompts", default="data/prompts_official_312.jsonl")
    parser.add_argument("--output-dir", required=True, help="directory receiving the output shard tars")
    parser.add_argument("--vlm", choices=sorted(VLMS), default="qwen3-vl-32b-fp8")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--work-root", default="work/repair")
    args = parser.parse_args()
    from PIL import Image
    from vllm import LLM, SamplingParams

    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    tars = sorted(p.name for p in Path(args.gen).glob("*.tar"))
    mine = tars[args.shard_index :: args.shard_count]
    prompts = {p["id"]: p for p in map(json.loads, Path(args.prompts).read_text().splitlines()) if p}
    llm = LLM(model=fetch_model(*VLMS[args.vlm]), max_model_len=8192, gpu_memory_utilization=0.92,
              limit_mm_per_prompt={"image": 1}, mm_processor_kwargs={"max_pixels": 1600 * 1600},
              max_num_seqs=64)
    sampling = SamplingParams(temperature=0.0, max_tokens=4096)
    for name in mine:
        with tarfile.open(Path(args.gen) / name) as handle:
            members = {m.name: handle.extractfile(m).read() for m in handle if m.isfile()}
        manifest_name = next(n for n in members if n.endswith("run_manifest.jsonl"))
        base = Path(manifest_name).parent
        rows = [json.loads(line) for line in members[manifest_name].decode().splitlines() if line]
        todo = [(row, prompts[row["prompt_id"]]["required_labels"], (base / row["output_path"]).as_posix())
                for row in rows if prompts.get(row["prompt_id"], {}).get("required_labels")]
        conversations = [[{"role": "user", "content": [
            {"type": "image_pil", "image_pil": Image.open(io.BytesIO(members[member])).convert("RGB")},
            {"type": "text", "text": TRANSCRIBE}]}] for _, _, member in todo]
        outputs = llm.chat(conversations, sampling, use_tqdm=False) if conversations else []
        totals = [0, 0]
        for (row, requested, member), output in zip(todo, outputs):
            image, retyped, removed = repair(Image.open(io.BytesIO(members[member])),
                                             parse_items(output.outputs[0].text), requested)
            totals[0] += retyped
            totals[1] += removed
            if retyped or removed:
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                members[member] = buffer.getvalue()
                row["output_sha256"] = hashlib.sha256(members[member]).hexdigest()
            row["repair"] = {"retyped": retyped, "removed": removed}
        members[manifest_name] = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                         for r in rows).encode()
        out = work / f"out-{name}"
        with tarfile.open(out, "w") as handle:
            for member, payload in members.items():
                info = tarfile.TarInfo(member)
                info.size = len(payload)
                handle.addfile(info, io.BytesIO(payload))
        store(out, Path(args.output_dir) / name)
        print(f"[repair] {name}: {len(todo)} plates, retyped {totals[0]}, removed {totals[1]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
