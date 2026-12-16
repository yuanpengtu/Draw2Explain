#!/usr/bin/env python3
"""Transcribe the visible text of every plate in a generation run (input to verify-then-typeset routing).

For each image of the run's shard tars, a VLM (default Qwen3-VL-8B, disjoint from the Qwen3-VL-32B judge) lists every
text item with its box (repair_labels.TRANSCRIBE). Writes one jsonl per shard to <output-dir>/:
{"prompt_id", "seed", "items": [{"text", "bbox"}]}.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from env_setup import fetch_model, store  # noqa: E402

os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
for _var in [v for v in os.environ if v.startswith(("TORCHELASTIC_", "MASTER_", "GROUP_", "ROLE_"))] + \
        ["RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"]:
    os.environ.pop(_var, None)

from annotate_struct import VLMS  # noqa: E402
from repair_labels import TRANSCRIBE, parse_items  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", required=True, help="directory with generation shard tars")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vlm", choices=sorted(VLMS), default="qwen3-vl-8b")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--work-root", default="work/transcribe")
    args = parser.parse_args()
    from PIL import Image
    from vllm import LLM, SamplingParams

    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    tars = sorted(p.name for p in Path(args.gen).glob("*.tar"))
    mine = tars[args.shard_index :: args.shard_count]
    llm = LLM(model=fetch_model(*VLMS[args.vlm]), max_model_len=8192, gpu_memory_utilization=0.92,
              limit_mm_per_prompt={"image": 1}, mm_processor_kwargs={"max_pixels": 1280 * 1280}, max_num_seqs=64)
    sampling = SamplingParams(temperature=0.0, max_tokens=4096)
    for name in mine:
        with tarfile.open(Path(args.gen) / name) as handle:
            members = {m.name: handle.extractfile(m).read() for m in handle if m.isfile()}
        manifests = [n for n in members if n.endswith("run_manifest.jsonl")]
        todo = []
        for manifest in manifests:
            base = Path(manifest).parent
            for row in map(json.loads, members[manifest].decode().splitlines()):
                member = (base / row["output_path"]).as_posix()
                if member in members:
                    todo.append((row, member))
        outputs = llm.chat([[{"role": "user", "content": [
            {"type": "image_pil", "image_pil": Image.open(io.BytesIO(members[m])).convert("RGB")},
            {"type": "text", "text": TRANSCRIBE}]}] for _, m in todo], sampling, use_tqdm=False) if todo else []
        lines = [json.dumps({"prompt_id": row["prompt_id"], "seed": int(row["seed_requested"]),
                             "items": parse_items(out.outputs[0].text)}, ensure_ascii=False) + "\n"
                 for (row, _), out in zip(todo, outputs)]
        result = work / f"{Path(name).stem}.jsonl"
        result.write_text("".join(lines))
        store(result, Path(args.output_dir) / result.name)
        print(f"[transcribe] {name}: {len(lines)} plates", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
