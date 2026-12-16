#!/usr/bin/env python3
"""Caption-image faithfulness for self-generated adapter training plates.

The restyle captions list up to 16 part names taken from the source StructGraph, but the redrawn plate may not show
all of them clearly; training on such pairs teaches the generator that a listed part need not be drawn (component
recall drops for every corpus adapter). For each plate, Qwen3-VL-32B judges every listed part as clearly visible or
not (the judge's conservative standard), and writes <output-dir>/captions-<tar>.jsonl rows
{key, caption, visible, listed}: the caption keeps only the verified parts. train_lora.py --captions-only then
trains on plates whose verified fraction passes --min-visible.
"""

from __future__ import annotations

import argparse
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

VERIFY = """You are checking an engineering illustration against a list of part names.
Judge only clearly visible pixel evidence. A part counts as visible only if a viewer could point to it and recognize it as that part; do not mark a part visible merely because it would normally exist inside this object.
Parts:
{parts}
Answer with JSON only: {{"<part name exactly as given>": "yes" or "no", ...}} with every listed name."""
CAPTION = re.compile(r"of one complete (?P<obj>.+?) shown as a (?P<view>.+?), exposing its internal structure\. "
                     r"Include these visible physical elements: (?P<parts>.+)\.$")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="directory of training-plate webdataset tars")
    parser.add_argument("--num-tars", type=int, default=20)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vlm", choices=sorted(VLMS), default="qwen3-vl-32b-fp8")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--work-root", default="work/verify_parts")
    args = parser.parse_args()
    from PIL import Image
    from vllm import LLM, SamplingParams

    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    prefix = Path(args.output_dir)
    llm = LLM(model=fetch_model(*VLMS[args.vlm]), max_model_len=8192, gpu_memory_utilization=0.92,
              limit_mm_per_prompt={"image": 1}, mm_processor_kwargs={"max_pixels": 1280 * 1280}, max_num_seqs=64)
    sampling = SamplingParams(temperature=0.0, max_tokens=1024)
    for tid in range(args.shard_index, args.num_tars, args.shard_count):
        name = f"train-{tid:05d}-of-{args.num_tars:05d}"
        tar = Path(args.data) / f"{name}.tar"
        entries: dict[str, dict] = {}
        with tarfile.open(tar) as handle:
            for member in handle:
                if member.isfile():
                    key, _, ext = member.name.rpartition(".")
                    entries.setdefault(key, {})[ext] = handle.extractfile(member).read()
        todo = []
        for key, entry in entries.items():
            if {"image", "json"} <= entry.keys():
                match = CAPTION.search(json.loads(entry["json"]).get("caption_exact", ""))
                if match:
                    parts = [p.strip() for p in match.group("parts").split(",") if p.strip()]
                    todo.append((key, entry["image"], match, parts))
        outputs = llm.chat([[{"role": "user", "content": [
            {"type": "image_pil", "image_pil": Image.open(io.BytesIO(image)).convert("RGB")},
            {"type": "text", "text": VERIFY.format(parts="\n".join(parts))}]}] for _, image, _, parts in todo],
            sampling, use_tqdm=False) if todo else []
        rows = []
        for (key, _, match, parts), out in zip(todo, outputs):
            found = re.search(r"\{.*\}", out.outputs[0].text, re.S)
            try:
                answers = {k.strip().lower(): str(v).strip().lower() for k, v in json.loads(found.group(0)).items()} \
                    if found else {}
            except (json.JSONDecodeError, AttributeError):
                answers = {}
            visible = [p for p in parts if answers.get(p.lower()) == "yes"]
            caption = (f"Create a shaded colour technical cutaway illustration of one complete {match.group('obj')} "
                       f"shown as a {match.group('view')}, exposing its internal structure. Include these visible "
                       f"physical elements: {', '.join(visible)}.") if visible else ""
            rows.append({"key": key, "caption": caption, "visible": len(visible), "listed": len(parts)})
        result = work / f"captions-{name}.jsonl"
        result.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        store(result, prefix / result.name)
        print(f"[verify] {name}: {len(rows)} plates, mean visible "
              f"{sum(r['visible'] / max(1, r['listed']) for r in rows) / max(1, len(rows)):.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
