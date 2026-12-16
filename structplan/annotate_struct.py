#!/usr/bin/env python3
"""Annotate Draw2Explain release shards with StructGraphs using a grounding VLM.

Each job owns a disjoint subset of the 151 release tars (webdataset shards under --data-dir).
For every tar it writes one JSONL (key, id, raw response, normalized StructGraph, stats) to
--output-dir and checkpoints partial progress, so a restarted job resumes mid-tar.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from env_setup import fetch_model, restore, store  # noqa: E402
import structgraph  # noqa: E402

DATA_ROOT = os.environ.get("D2E_CORPUS_DIR", "data/release_v1")  # corpus webdataset tars
VLMS = {
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
    "qwen3-vl-32b": ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb"),
    "qwen3-vl-8b": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
    # official pre-quantized checkpoint: language model in FP8, vision tower kept in bf16 (use quantization='')
    "qwen3-vl-32b-fp8": ("Qwen/Qwen3-VL-32B-Instruct-FP8", "4bf2c2f39c37c0fede78bede4056e1f18cdf8109"),
}
NUM_TARS = 151


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_ROOT, help="directory with train-*.tar corpus shards")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vlm", choices=sorted(VLMS), default="qwen3.8-27b")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--tars", help="comma-separated tar indices (overrides sharding)")
    parser.add_argument("--limit", type=int, help="max samples per tar (smoke)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-pixels", type=int, default=1280 * 1280)
    parser.add_argument("--checkpoint-every", type=int, default=128)
    parser.add_argument("--work-root", default="work/annotate")
    return parser.parse_args()


def cancelled(prefix: str) -> bool:
    """A `CANCEL` file in the output directory stops pending/restarted jobs cleanly."""
    return (Path(prefix) / "CANCEL").exists()


def read_samples(tar_path: Path):
    """Yield (key, info, image_bytes) from a webdataset tar."""
    pending: dict[str, dict] = {}
    with tarfile.open(tar_path) as handle:
        for member in handle:
            if not member.isfile():
                continue
            key, _, ext = member.name.rpartition(".")
            entry = pending.setdefault(key, {})
            entry[ext] = handle.extractfile(member).read()
            if "json" in entry and "image" in entry:
                yield key, json.loads(entry["json"]), entry["image"]
                del pending[key]


class Annotator:
    def __init__(self, model_path: str, max_pixels: int, max_new_tokens: int):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.processor.tokenizer.padding_side = "left"
        image_processor = self.processor.image_processor
        image_processor.max_pixels = max_pixels
        image_processor.min_pixels = 256 * 256
        if isinstance(getattr(image_processor, "size", None), dict):
            image_processor.size = {"shortest_edge": 256 * 256, "longest_edge": max_pixels}
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda").eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, images, prompts) -> list[str]:
        messages = [
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            for prompt in prompts
        ]
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
            for m in messages
        ]
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to("cuda")
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                         repetition_penalty=1.03)
        output = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(output, skip_special_tokens=True)


def main() -> int:
    args = parse_args()
    from PIL import Image

    if args.tars:
        tar_ids = [int(t) for t in args.tars.split(",")]
    else:
        tar_ids = [t for t in range(NUM_TARS) if t % args.shard_count == args.shard_index]
    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir.rstrip("/")

    todo = []
    for tid in tar_ids:
        name = f"train-{tid:05d}-of-{NUM_TARS:05d}"
        if (Path(prefix) / f"{name}.jsonl").exists():
            print(f"[skip] {name} already annotated", flush=True)
            continue
        todo.append(name)
    print(f"[plan] tars={len(tar_ids)} todo={len(todo)}", flush=True)
    if cancelled(prefix):
        print("[cancel] CANCEL marker present; exiting", flush=True)
        return 0
    (Path(prefix) / "partial").mkdir(parents=True, exist_ok=True)
    if not todo:
        return 0

    annotator = Annotator(fetch_model(*VLMS[args.vlm]), args.max_pixels, args.max_new_tokens)

    for name in todo:
        if cancelled(prefix):
            print("[cancel] CANCEL marker present; stopping before next tar", flush=True)
            break
        tar_local = Path(args.data_dir) / f"{name}.tar"
        if not tar_local.is_file():
            print(f"[error] cannot fetch {name}", flush=True)
            continue
        partial_out = f"{prefix}/partial/{name}.jsonl"
        partial_local = work / f"{name}.partial.jsonl"
        rows: dict[str, dict] = {}
        if restore(partial_out, partial_local):
            for line in partial_local.read_text().splitlines():
                row = json.loads(line)
                rows[row["key"]] = row
        print(f"[tar] {name} resume={len(rows)}", flush=True)

        def flush(final: bool) -> None:
            path = work / f"{name}.jsonl"
            with path.open("w") as handle:
                for row in rows.values():
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            store(path, f"{prefix}/{name}.jsonl" if final else partial_out)

        batch, since, seen = [], 0, 0
        start = time.time()
        samples = read_samples(tar_local)
        while True:
            sample = next(samples, None)
            if sample is not None:
                key, info, image_bytes = sample
                seen += 1
                if args.limit and seen > args.limit:
                    sample = None
                elif key in rows:
                    continue
                else:
                    try:
                        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    except Exception as error:  # corrupt payloads are recorded, not fatal
                        rows[key] = {"key": key, "id": info.get("id"), "error": f"decode: {error}"}
                        continue
                    hints = [c.get("element") for c in info.get("component_evidence") or [] if c.get("element")]
                    prompt = structgraph.build_prompt(hints[:20], info.get("primary_object_en"))
                    batch.append((key, info, image, prompt))
            if batch and (len(batch) >= args.batch_size or sample is None):
                try:
                    texts = annotator([b[2] for b in batch], [b[3] for b in batch])
                except Exception as error:  # OOM on a huge batch: fall back to one by one
                    print(f"[warn] batch failed ({error}); retrying singly", flush=True)
                    annotator.torch.cuda.empty_cache()
                    texts = []
                    for item in batch:
                        try:
                            texts.extend(annotator([item[2]], [item[3]]))
                        except Exception as inner:
                            texts.append(f"__error__ {inner}")
                            annotator.torch.cuda.empty_cache()
                for (key, info, image, _), text in zip(batch, texts):
                    raw = structgraph.extract_json(text)
                    graph = structgraph.normalize(raw) if raw else None
                    rows[key] = {
                        "key": key, "id": info.get("id"), "provider": info.get("provider"),
                        "width": image.width, "height": image.height,
                        "graph": graph, "stats": structgraph.stats(graph) if graph else None,
                        "parse_ok": graph is not None, "raw": text if graph is None else None,
                    }
                since += len(batch)
                rate = since / max(time.time() - start, 1e-6)
                print(f"[annot] {name} done={len(rows)} rate={rate:.2f}/s", flush=True)
                batch = []
                if since % args.checkpoint_every < args.batch_size:
                    flush(final=False)
            if sample is None:
                break
        flush(final=True)
        print(f"[tar-done] {name} rows={len(rows)} ok={sum(1 for r in rows.values() if r.get('parse_ok'))}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
