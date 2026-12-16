#!/usr/bin/env python3
"""Swap only the part grounder of a finished typeset run (grounder ablation, everything else fixed).

Reads the raw text-free plates (--gen) and an annotate_plate.py result (--annotated: labels and the 32B stray-text
boxes), asks a different model (--model-dir, a local VLM checkpoint) the same LOCATE question, and writes
annotate_plate-style tars with the new boxes, the old stray boxes and the re-typeset plate.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from env_setup import store  # noqa: E402

os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
for _var in [v for v in os.environ if v.startswith(("TORCHELASTIC_", "MASTER_", "GROUP_", "ROLE_"))] + \
        ["RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"]:
    os.environ.pop(_var, None)

from annotate_plate import LOCATE, parse_boxes  # noqa: E402
import typeset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", required=True, help="directory with the raw text-free shard tars")
    parser.add_argument("--annotated", required=True, help="directory with the annotate_plate.py shard tars")
    parser.add_argument("--model-dir", required=True, help="local directory of the replacement grounding VLM")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--work-root", default="work/relocate")
    args = parser.parse_args()
    from PIL import Image
    from vllm import LLM, SamplingParams

    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    tars = sorted(p.name for p in Path(args.gen).glob("*.tar"))
    mine = tars[args.shard_index :: args.shard_count]
    model = args.model_dir
    if (Path(model) / "merged").is_dir() and not (Path(model) / "config.json").exists():
        model = os.fspath(Path(model) / "merged")
    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"max_pixels": 1280 * 1280}, max_num_seqs=64)
    sampling = SamplingParams(temperature=0.0, max_tokens=1024)
    for name in mine:
        raw_local, ann_local = Path(args.gen) / name, Path(args.annotated) / name
        with tarfile.open(raw_local) as handle:
            members = {m.name: handle.extractfile(m).read() for m in handle if m.isfile()}
        with tarfile.open(ann_local) as handle:
            ann_members = {m.name: handle.extractfile(m).read() for m in handle if m.isfile()}
        manifest_name = next(n for n in ann_members if n.endswith("run_manifest.jsonl"))
        base = Path(manifest_name).parent
        rows = [json.loads(line) for line in ann_members[manifest_name].decode().splitlines() if line]
        todo = [(row, (base / row["output_path"]).as_posix()) for row in rows if (row.get("annotation") or {}).get("labels")]
        outputs = llm.chat([[{"role": "user", "content": [
            {"type": "image_pil", "image_pil": Image.open(io.BytesIO(members[member])).convert("RGB")},
            {"type": "text", "text": LOCATE.format(names="; ".join(row["annotation"]["labels"]))}]}]
            for row, member in todo], sampling, use_tqdm=False) if todo else []
        for (row, member), output in zip(todo, outputs):
            labels, erase = row["annotation"]["labels"], row["annotation"].get("stray") or []
            boxes = parse_boxes(output.outputs[0].text, labels)
            raw = Image.open(io.BytesIO(members[member]))
            image = typeset.typeset(typeset.erase(typeset.erase_leaders(raw, erase), erase), labels, boxes)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            members[member] = buffer.getvalue()
            row["output_sha256"] = hashlib.sha256(members[member]).hexdigest()
            row["annotation"] = {"located": sorted(boxes), "labels": labels, "boxes": boxes, "stray": erase}
        members[manifest_name] = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()
        out = work / f"out-{name}"
        with tarfile.open(out, "w") as handle:
            for member, payload in members.items():
                info = tarfile.TarInfo(member)
                info.size = len(payload)
                handle.addfile(info, io.BytesIO(payload))
        store(out, Path(args.output_dir) / name)
        print(f"[relocate] {name}: {len(todo)} plates", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
