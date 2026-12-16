#!/usr/bin/env python3
"""StructPlan inference: plan -> structure sketch -> sketch-conditioned generation.

Runs the plug-in on a frozen Qwen-Image 2.1 (optionally with a StructPlan LoRA)
over the benchmark, writing the same run-manifest layout as gen_t2i.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from env_setup import fetch_model, restore, store  # noqa: E402
import layout  # noqa: E402
from fm import LORA_PREFIX, PREFIXES, ZERO_SHOT_PREFIX  # noqa: E402
from planprompt import plan_brief, textfree_brief  # noqa: E402
import sketch  # noqa: E402

BASES = {
    "qwen21": {"repo": ("Qwen/Qwen-Image-2.1", "d26bb61231c349cf6b7896fa83353113880e1ba3"),
               "sizes": {"3:2": (2528, 1696), "16:9": (2752, 1536), "1:1": (2048, 2048), "4:3": (2400, 1792),
                       "3:4": (1792, 2400), "2:3": (1696, 2528), "9:16": (1536, 2752)}},
    # MOSS-Image takes the plan natively as a JSON layout prompt (training-free plug-in)
    "moss": {"repo": ("OpenMOSS-Team/MOSS-Image-SFT", "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"),
             "sizes": {"3:2": (1536, 1024), "16:9": (1600, 896)}},
}

CANDIDATE_STRIDE = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-id", required=True, help="name for this method variant")
    parser.add_argument("--plans", required=True, help="directory with plans-*.jsonl (planner.py output)")
    parser.add_argument("--prompts", default="data/prompts_official_312.jsonl")
    parser.add_argument("--lora", help="path of LoRA safetensors")
    parser.add_argument("--textfree", action="store_true",
                        help="draw the object only (sketch without callouts, label request removed); callouts are "
                             "typeset afterwards by annotate_plate.py")
    parser.add_argument("--textfree-name-parts", action="store_true",
                        help="with --textfree, list the requested label names as parts to draw (weaker: -4 strong)")
    parser.add_argument("--prefix", choices=["auto", "lora", "zeroshot", "textfree"], default="auto",
                        help="auto: LoRA prefix with --lora, zero-shot instruction without")
    parser.add_argument("--base", choices=sorted(BASES), default="qwen21")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--mode", choices=["sketch", "planprompt", "sketch+planprompt", "none"], default="sketch",
                        help="sketch: condition image; planprompt: verbalized plan appended to the prompt")
    parser.add_argument("--label-scale", type=float, default=1.0,
                        help="scale sketch callout boxes (text size follows the sketch; 30/1000 is the training median)")
    parser.add_argument("--keep-all-labels", action="store_true",
                        help="keep planner labels the request did not ask for (ablation)")
    parser.add_argument("--candidates", type=int, default=1,
                        help="candidates per benchmark seed for verifier selection (seed s, s+1000, s+2000, ...)")
    parser.add_argument("--output-dir", required=True, help="directory receiving shard-*.tar checkpoints")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--negative-prompt", default="", help="mode none only: true-CFG negative prompt")
    parser.add_argument("--autoguide", type=float, default=0.0,
                        help="with --lora: autoguidance, v = v_lora + W (v_base - v_lora): the adapter is the 'bad' "
                             "guide the sample is pushed away from (Karras et al. 2024)")
    parser.add_argument("--true-cfg", type=float, default=1.0, help="mode none only: true_cfg_scale (> 1 enables)")
    parser.add_argument("--size-scale", type=float, default=1.0,
                        help="scale the base output size (the LoRA is trained at ~1MP; 0.625 gives ~1.7MP)")
    parser.add_argument("--condition-resolution", type=int, default=1024)
    parser.add_argument("--lora-start", type=float, default=0.0,
                        help="switch the LoRA on only after this fraction of the denoising steps: the zero-shot model "
                             "sets the layout (and its larger-than-planned drawing) in the early, high-noise steps")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--sketch-scale", type=float, default=0.5, help="sketch render size relative to the output")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--work-root", default="work/structplan")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def moss_layout(graph: dict, prompt: str, width: int, height: int) -> str:
    """StructGraph -> MOSS-Image summary/items layout (yxyx, zero-centred absolute pixels)."""

    def box(b):
        x1, y1, x2, y2 = b
        return [round(y1 * height / 1000 - height / 2), round(x1 * width / 1000 - width / 2),
                round(y2 * height / 1000 - height / 2), round(x2 * width / 1000 - width / 2)]

    names = {c["id"]: c["name"] for c in graph.get("components", [])}
    items = []
    obj = graph.get("object") or {}
    if obj.get("bbox"):
        items.append({"bbox": box(obj["bbox"]), "label": "object",
                      "caption": f"complete {obj.get('name') or 'object'} shown as an engineering cutaway",
                      "tags": ["primary object"]})
    for cut in graph.get("cut_regions", []):
        items.append({"bbox": box(cut["bbox"]), "label": "object",
                      "caption": "cut-away section of the outer casing exposing the internal parts", "tags": ["cutaway"]})
    for comp in graph.get("components", []):
        items.append({"bbox": box(comp["bbox"]), "label": "object", "caption": comp["name"], "tags": [comp["name"]]})
    for label in graph.get("labels", []):
        target = names.get(label.get("target") or "")
        caption = "thin black technical callout text" + (f" with a leader line pointing to the {target}" if target else "")
        items.append({"bbox": box(label["bbox"]), "label": "text", "text": label["text"], "caption": caption,
                      "tags": ["callout"]})
    layout = {"bbox_format": "yxyx", "bbox_coord_space": "abs_centralized",
              "summary": {"meta": ["technical illustration", "engineering cutaway"], "canvas": "single",
                          "caption": prompt},
              "items": items}
    return json.dumps(layout, ensure_ascii=False)


def load_plans(plan_dir: str, work: Path, prompts: dict[str, dict], label_filter: bool = True) -> dict[str, dict]:
    local = Path(plan_dir)
    if not local.is_dir():
        raise SystemExit(f"plan directory not found: {plan_dir}")
    plans = {}
    for path in sorted(local.rglob("plans-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("graph") and row["prompt_id"] in prompts:
                graph = row["graph"]
                if label_filter:
                    graph = layout.filter_labels(graph, prompts[row["prompt_id"]]["generation_prompt"])
                plans[row["prompt_id"]] = layout.postprocess_plan(graph)
    return plans


def main() -> int:
    args = parse_args()
    work = Path(args.work_root) / f"shard{args.shard_index:03d}"
    work.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard-{args.shard_index:03d}-of-{args.shard_count:03d}"
    out_root = work / shard_name
    out_tar = Path(args.output_dir) / f"{shard_name}.tar"
    if restore(out_tar, work / "resume.tar"):  # resume from a previous checkpoint of this shard
        with tarfile.open(work / "resume.tar") as handle:
            handle.extractall(work, filter="data")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "run_manifest.jsonl"
    done = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text().splitlines():
            row = json.loads(line)
            done[(row["prompt_id"], row["seed_requested"])] = row

    prompts_path = Path(args.prompts)
    prompts = {p["id"]: p for p in (json.loads(l) for l in prompts_path.read_text().splitlines() if l.strip())}
    layout.LABEL_H, layout.CHAR_W = round(layout.LABEL_H * args.label_scale), layout.CHAR_W * args.label_scale
    plans = load_plans(args.plans, work, prompts, label_filter=not args.keep_all_labels)
    seeds = [int(s) for s in args.seeds.split(",")]
    tasks = sorted((pid, s + CANDIDATE_STRIDE * k) for pid in prompts for s in seeds for k in range(args.candidates))
    tasks = [t for i, t in enumerate(tasks) if i % args.shard_count == args.shard_index]
    if args.limit:
        tasks = tasks[: args.limit]
    todo = [t for t in tasks if t not in done]
    print(f"[plan] plans={len(plans)} tasks={len(tasks)} todo={len(todo)}", flush=True)
    if not todo:
        return 0

    import torch

    base = BASES[args.base]
    base_path = fetch_model(*base["repo"])
    if args.base == "moss":
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(
            base_path, custom_pipeline=os.path.join(base_path, "pipeline_moss_image.py"), trust_remote_code=True,
            torch_dtype={"default": torch.bfloat16, "vae": torch.float32})
        pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
    else:
        from diffusers import QwenImage21Pipeline

        pipe = QwenImage21Pipeline.from_pretrained(base_path, torch_dtype=torch.bfloat16)
    prefix = ZERO_SHOT_PREFIX
    if args.lora:
        lora_local = Path(args.lora)
        pipe.load_lora_weights(os.fspath(lora_local), adapter_name="structplan")
        pipe.set_adapters(["structplan"], adapter_weights=[args.lora_scale])
        prefix = LORA_PREFIX
    if args.prefix != "auto":
        prefix = PREFIXES[args.prefix]
    if args.textfree:
        prefix = PREFIXES["textfree"]
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")

    def checkpoint() -> None:
        with manifest_path.open("w") as handle:
            for row in sorted(done.values(), key=lambda r: (r["prompt_id"], r["seed_requested"])):
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        tmp = work / "upload.tar"
        with tarfile.open(tmp, "w") as handle:
            handle.add(out_root, arcname=shard_name)
        store(tmp, out_tar)

    if args.lora and args.autoguide > 0:  # every transformer call runs base and adapter and extrapolates
        transformer = pipe.transformer
        forward = transformer.forward

        def guided(*f_args, **f_kwargs):
            f_kwargs = {**f_kwargs, "kv_cache": None, "kv_cache_mode": None}
            transformer.disable_adapters()
            good = forward(*f_args, **f_kwargs)
            transformer.enable_adapters()
            bad = forward(*f_args, **f_kwargs)
            out = bad[0] + args.autoguide * (good[0] - bad[0])
            return (out, *good[1:]) if isinstance(good, tuple) else type(good)(sample=out)

        transformer.forward = guided

    def late_lora() -> dict:
        """LoRA off for the first --lora-start fraction of the steps, then on at --lora-scale."""
        if not (args.lora and args.lora_start > 0):
            return {}
        pipe.set_adapters(["structplan"], adapter_weights=[0.0])
        switch = round(args.lora_start * args.steps)

        def callback(pipeline, step, timestep, kwargs):
            if step + 1 == switch:
                pipeline.set_adapters(["structplan"], adapter_weights=[args.lora_scale])
            return kwargs

        return {"callback_on_step_end": callback}

    since = 0
    for prompt_id, seed in todo:
        prompt = prompts[prompt_id]
        width, height = base["sizes"][prompt.get("aspect_ratio") or "3:2"]
        width, height = int(width * args.size_scale) // 16 * 16, int(height * args.size_scale) // 16 * 16
        graph = plans.get(prompt_id) if args.mode != "none" else None  # none: vanilla candidates
        start = time.time()
        generator = torch.Generator("cpu" if args.base == "moss" else "cuda").manual_seed(seed)
        if args.base == "moss":
            condition = None
            if graph and args.textfree:  # object only: no callout items, label request removed
                request = layout.strip_label_request(prompt["generation_prompt"]) + " Do not draw any text or labels."
                text = moss_layout({**graph, "labels": []}, request, width, height)
            else:
                text = moss_layout(graph, prompt["generation_prompt"], width, height) if graph else prompt["generation_prompt"]
            image = pipe(text, width=width, height=height, num_inference_steps=50, guidance_scale=3.0,
                         uncond_skip_layers=[22], generator=generator).images[0]
        elif graph is not None and args.mode == "planprompt":
            condition = None
            image = pipe(prompt=prompt["generation_prompt"] + "\n\n" + plan_brief(graph), width=width, height=height,
                         num_inference_steps=args.steps, generator=generator).images[0]
        elif graph is not None and args.textfree:
            condition = sketch.render({**graph, "labels": []}, round(width * args.sketch_scale),
                                      round(height * args.sketch_scale))
            text = layout.strip_label_request(prompt["generation_prompt"])
            named = layout.requested_labels(prompt["generation_prompt"])
            if named and args.textfree_name_parts:  # the label list also says which parts must be visible: keep that, without the text
                text += (" Draw each of these parts clearly and recognizably, without writing their names: "
                         + "; ".join(named) + ".")
            text += "\n\n" + textfree_brief(graph)
            image = pipe(prompt=prefix + text, image=[condition], width=width,
                         height=height, num_inference_steps=args.steps, generator=generator,
                         output_resolution=args.condition_resolution, **late_lora()).images[0]
        elif graph is not None:
            condition = sketch.render(graph, round(width * args.sketch_scale), round(height * args.sketch_scale))
            text = prompt["generation_prompt"] + ("\n\n" + plan_brief(graph) if args.mode == "sketch+planprompt" else "")
            image = pipe(prompt=prefix + text, image=[condition], width=width,
                         height=height, num_inference_steps=args.steps, generator=generator,
                         output_resolution=args.condition_resolution, **late_lora()).images[0]
        else:  # planner failed: fall back to the frozen base model
            condition = None
            cfg = {"negative_prompt": args.negative_prompt, "true_cfg_scale": args.true_cfg} \
                if args.negative_prompt and args.true_cfg > 1 else {}
            image = pipe(prompt=prompt["generation_prompt"], width=width, height=height,
                         num_inference_steps=args.steps, generator=generator, **late_lora(), **cfg).images[0]
        latency = time.time() - start
        relative = Path(args.benchmark_id) / prompt_id / f"seed_{seed}.png"
        target = out_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target)
        if condition is not None and seed == seeds[0]:  # one sketch per prompt
            condition.save(target.parent / "sketch.png")
        done[(prompt_id, seed)] = {
            "run_id": hashlib.sha256(f"{args.benchmark_id}|{prompt_id}|{seed}".encode()).hexdigest()[:24],
            "benchmark_id": args.benchmark_id,
            "model_id": f"structplan+{base['repo'][0]}",
            "model_revision": base["repo"][1],
            "prompt_id": prompt_id,
            "seed_requested": seed,
            "slot": seed % CANDIDATE_STRIDE,
            "candidate": seed // CANDIDATE_STRIDE,
            "mode": args.mode,
            "width": image.width,
            "height": image.height,
            "planned": graph is not None,
            "output_path": relative.as_posix(),
            "output_sha256": sha256_file(target),
            "latency_seconds": round(latency, 3),
            "status": "complete",
        }
        print(f"[gen] {prompt_id} seed={seed} planned={graph is not None} {latency:.1f}s", flush=True)
        since += 1
        if since >= args.checkpoint_every:
            checkpoint()
            since = 0
    checkpoint()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
