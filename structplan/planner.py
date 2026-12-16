#!/usr/bin/env python3
"""Plan a StructGraph for each benchmark prompt with a reasoning VLM (text-only).

Optionally conditions on retrieved exemplar StructGraphs from the annotated
training release (retrieval-augmented planning).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from env_setup import fetch_model, restore, store  # noqa: E402
import structgraph  # noqa: E402

VLMS = {
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
    "qwen3-vl-32b": ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb"),
    "qwen3-vl-8b": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
}

PLAN_PROMPT = """You are an expert technical illustrator and mechanical engineer. Before an image generator draws an engineering explanation plate, you design its exact 2D layout as a structure plan.

Illustration request:
<<<
{request}
>>>

Canvas aspect ratio: {aspect} (landscape). Coordinates are integers 0-1000 relative to canvas width and height (x to the right, y downward).

Work in this order:
1. Recall how this real machine is actually built: its main axis, the order of stages or parts along that axis, what encloses what, and which parts touch or mesh. Choose the viewpoint the request asks for (side section, three-quarter cutaway, ...).
2. Project that 3D arrangement onto the canvas faithfully. Use these conventions unless the request says otherwise:
   - rotating machines (turbofans, turbines, pumps, motors, compressors, gearboxes, transmissions) are drawn with their shaft horizontal; stages appear left-to-right in flow order along the shaft; shafts are long thin horizontal boxes that pass through every part they carry;
   - housings/casings are boxes that enclose their internals; nested parts get nested boxes; meshing gears sit side by side on parallel shafts;
   - vehicles and vertical structures keep their natural upright orientation.
3. The object silhouette ("object.bbox") should fill roughly the central 55-65% of the canvas width (labels go in the side margins later) and most of the height.
{steps45}6. "relations": key construction relationships. "flows": each functional path as component ids in physical order; set "arrows_drawn": true only when the request asks for flow arrows.

Return ONE JSON object with exactly this schema and nothing else:
{schema}
{exemplars}"""

# planning rules 4-5; "v1" scored higher on both judges than the stricter "v2"
STEPS45 = {
    "v1": '4. List every physical component that must be visible: all parts named in the request plus essential connecting parts. Give each a box at its true position. Mark "cut_regions" where the outer shell is removed (only over the object, not the whole canvas).\n5. Labels: one per required text item, verbatim (exact spelling/case), each text exactly once. Set "target" to the id of the component it names. Label boxes and anchors may be approximate; a layout engine will place them.\n',
    "v2": '4. List every physical component that must be visible. EVERY element the request names (each item of a "required visible components" list, each part in a label list, each part mentioned in the description) must be its own component, and its "name" must reuse the request\'s wording verbatim (you may append a short clarification in parentheses). Then add the essential connecting parts. Give each a box at its true position. Mark "cut_regions" where the outer shell is removed (only over the object, not the whole canvas).\n5. Labels: only the text the request asks to be written (an explicit label/callout list or quoted text), verbatim (exact spelling/case), each text exactly once; if the request asks for no labels, return no labels. Set "target" to the id of the component it names. Label boxes and anchors may be approximate; a layout engine will place them.\n',
}

EXEMPLAR_BLOCK = """
For reference, here are structure annotations of real published illustrations of similar objects (their layout conventions are trustworthy; adapt, do not copy blindly):
{items}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default="data/prompts_official_312.jsonl", help="benchmark prompts (jsonl)")
    parser.add_argument("--exemplars", help="jsonl: {prompt_id, exemplars:[graph,...]}")
    parser.add_argument("--output-dir", required=True, help="directory receiving plans-*.jsonl")
    parser.add_argument("--vlm", choices=sorted(VLMS), default="qwen3.8-27b")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=24576)
    parser.add_argument("--thinking", type=int, default=1)
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "xhigh"])
    parser.add_argument("--work-root", default="work/plan")
    parser.add_argument("--rules", choices=sorted(STEPS45), default="v1")
    return parser.parse_args()


def compact(graph: dict) -> str:
    keep = {k: graph.get(k) for k in ("object", "view", "panels", "cut_regions", "components", "labels", "flows")}
    return json.dumps(keep, ensure_ascii=False, separators=(",", ":"))


def build_prompt(prompt: dict, exemplars: list[dict] | None, rules: str = "v1") -> str:
    block = ""
    if exemplars:
        items = "\n".join(f"- {compact(g)}" for g in exemplars[:3])
        block = EXEMPLAR_BLOCK.format(items=items)
    return PLAN_PROMPT.format(request=prompt["generation_prompt"], aspect=prompt.get("aspect_ratio") or "3:2",
                              schema=structgraph.SCHEMA_TEXT, exemplars=block,
                              steps45=STEPS45[rules])


def main() -> int:
    args = parse_args()
    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    prompts_path = Path(args.prompts)
    prompts = [json.loads(l) for l in prompts_path.read_text().splitlines() if l.strip()]
    prompts = [p for i, p in enumerate(sorted(prompts, key=lambda p: p["id"])) if i % args.shard_count == args.shard_index]
    if args.limit:
        prompts = prompts[: args.limit]
    exemplars: dict[str, list] = {}
    if args.exemplars:
        path = Path(args.exemplars)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            exemplars[row["prompt_id"]] = row["exemplars"]

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_path = fetch_model(*VLMS[args.vlm])
    processor = AutoProcessor.from_pretrained(model_path)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").to("cuda").eval()
    out_path = work / f"plans-{args.shard_index:03d}-of-{args.shard_count:03d}.jsonl"
    rows = []
    restore(Path(args.output_dir) / out_path.name, out_path)  # resume a preempted shard
    if out_path.exists():
        rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
        done = {r["prompt_id"] for r in rows}
        prompts = [p for p in prompts if p["id"] not in done]
        print(f"[resume] {len(done)} planned, {len(prompts)} left", flush=True)
    for start in range(0, len(prompts), args.batch_size):
        batch = prompts[start : start + args.batch_size]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": build_prompt(p, exemplars.get(p["id"]), args.rules)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=bool(args.thinking),
                reasoning_effort=args.reasoning_effort)
            for p in batch
        ]
        t0 = time.time()
        sampling = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=20) if args.thinking else \
            dict(do_sample=False)

        def run(chunk: list[str]) -> list[str]:
            inputs = tokenizer(chunk, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, **sampling)
            return tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        try:
            decoded = run(texts)
        except torch.cuda.OutOfMemoryError:
            print("[warn] OOM on batch; retrying one prompt at a time", flush=True)
            torch.cuda.empty_cache()
            decoded = []
            for text in texts:
                decoded.extend(run([text]))
        for prompt, text in zip(batch, decoded):
            answer = text.split("</think>")[-1]
            raw = structgraph.extract_json(answer)
            try:
                graph = structgraph.normalize(raw) if raw else None
            except Exception as error:  # keep the batch going; the raw text is saved below
                print(f"[warn] normalize failed for {prompt['id']}: {error}", flush=True)
                graph = None
            rows.append({"prompt_id": prompt["id"], "graph": graph, "parse_ok": graph is not None,
                         "stats": structgraph.stats(graph) if graph else None,
                         "response_chars": len(text), "raw": answer[-12000:]})
            print(f"[plan] {prompt['id']} ok={graph is not None} {structgraph.stats(graph) if graph else ''}",
                  flush=True)
        print(f"[batch] {start + len(batch)}/{len(prompts)} {time.time() - t0:.0f}s", flush=True)
        with out_path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        store(out_path, Path(args.output_dir) / out_path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
