#!/usr/bin/env python3
"""Generate Draw2Explain-Bench images with a recent open-weight T2I model.

One process = one GPU = one shard of the (prompt, seed) task list.  Results are
written in the official run-manifest layout and checkpointed to --output-dir as a
single tar per shard, so an interrupted shard resumes where it stopped.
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

# benchmark_id -> (hf repo, revision, landscape resolutions, pipeline kwargs)
MODELS = {
    "qwen_image_2_1": {
        "repo": "Qwen/Qwen-Image-2.1",
        "revision": "d26bb61231c349cf6b7896fa83353113880e1ba3",
        "sizes": {"3:2": (2528, 1696), "16:9": (2752, 1536)},
        "kwargs": {"num_inference_steps": 40},
    },
    "moss_image_sft": {
        "repo": "OpenMOSS-Team/MOSS-Image-SFT",
        "revision": "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9",
        "sizes": {"3:2": (1536, 1024), "16:9": (1600, 896)},
        "kwargs": {"num_inference_steps": 50, "guidance_scale": 3.0, "uncond_skip_layers": [22]},
    },
    "sana_1600m": {
        "repo": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        "revision": "ac0da2ff55fbe434795be0dce883042e4d49e2fc",
        "sizes": {"3:2": (1248, 832), "16:9": (1344, 768)},
        "kwargs": {"num_inference_steps": 20, "guidance_scale": 4.5},
    },
    "lumina2": {
        "repo": "Alpha-VLLM/Lumina-Image-2.0",
        "revision": "53504abd8178b30685b6c4c7a4cd181ff78b73e9",
        "sizes": {"3:2": (1248, 832), "16:9": (1344, 768)},
        "kwargs": {"num_inference_steps": 50, "guidance_scale": 4.0, "cfg_trunc_ratio": 0.25, "cfg_normalization": True},
    },
    "pixart_sigma": {
        "repo": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "revision": "e102b3591cc82e97071b8b4cb90d834d0c487207",
        "sizes": {"3:2": (1248, 832), "16:9": (1344, 768)},
        "kwargs": {"num_inference_steps": 20, "guidance_scale": 4.5},
    },
    "ernie_image": {
        "repo": "baidu/ERNIE-Image",
        "revision": "5346b31d68c9c23758ba56ef8be5e9dc174c7f99",
        "sizes": {"3:2": (1264, 848), "16:9": (1376, 768)},
        "kwargs": {"num_inference_steps": 50, "guidance_scale": 4.0, "use_pe": False},
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--prompts", default="data/prompts_official_312.jsonl")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--output-dir", required=True, help="directory receiving shard-*.tar checkpoints")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--work-root", default="work/gen")
    parser.add_argument("--size-scale", type=float, default=1.0, help="scale the model's native size (multiple of 16)")
    parser.add_argument("--lora", default="", help="path of a peft LoRA adapter, e.g. from train_sana_lora.py")
    parser.add_argument("--benchmark-id", default="", help="benchmark_id recorded in the manifest (default: --model)")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pipeline(model: str, path: str):
    import torch

    if model == "qwen_image_2_1":
        from diffusers import QwenImage21Pipeline

        pipe = QwenImage21Pipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
    elif model == "sana_1600m":
        from diffusers import SanaPipeline
        pipe = SanaPipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
    elif model == "lumina2":
        from diffusers import Lumina2Pipeline
        pipe = Lumina2Pipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
    elif model == "pixart_sigma":
        from diffusers import PixArtSigmaPipeline
        pipe = PixArtSigmaPipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
    elif model == "ernie_image":
        from diffusers import ErnieImagePipeline

        pipe = ErnieImagePipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
    elif model == "moss_image_sft":
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(
            path,
            custom_pipeline=os.path.join(path, "pipeline_moss_image.py"),
            trust_remote_code=True,
            torch_dtype={"default": torch.bfloat16, "vae": torch.float32},
        )
        pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
    else:
        raise ValueError(model)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


def generate(model: str, pipe, prompt: str, width: int, height: int, seed: int):
    import torch

    spec = MODELS[model]
    device = "cpu" if model == "moss_image_sft" else "cuda"
    generator = torch.Generator(device).manual_seed(seed)
    return pipe(prompt=prompt, width=width, height=height, generator=generator, **spec["kwargs"]).images[0]


def main() -> int:
    args = parse_args()
    spec = MODELS[args.model]
    work = Path(args.work_root) / f"shard{args.shard_index:03d}"
    shard_name = f"shard-{args.shard_index:03d}-of-{args.shard_count:03d}"
    out_root = work / shard_name
    out_tar = Path(args.output_dir) / f"{shard_name}.tar"

    # resume from a previous checkpoint of this shard
    work.mkdir(parents=True, exist_ok=True)
    local_tar = work / "resume.tar"
    if restore(out_tar, local_tar):
        with tarfile.open(local_tar) as handle:
            handle.extractall(work, filter="data")
        print(f"[resume] restored {out_tar}", flush=True)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "run_manifest.jsonl"
    done = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text().splitlines():
            row = json.loads(line)
            if row.get("status") == "complete" and (out_root / row["output_path"]).is_file():
                done[(row["prompt_id"], row["seed_requested"])] = row

    prompts_path = Path(args.prompts)
    prompts = [json.loads(line) for line in prompts_path.read_text().splitlines() if line.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    tasks = sorted((p["id"], s) for p in prompts for s in seeds)
    tasks = [t for i, t in enumerate(tasks) if i % args.shard_count == args.shard_index]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    todo = [t for t in tasks if t not in done]
    print(f"[plan] model={args.model} shard={shard_name} tasks={len(tasks)} todo={len(todo)}", flush=True)
    if not todo:
        return 0
    by_id = {p["id"]: p for p in prompts}

    model_path = fetch_model(spec["repo"], spec["revision"])
    pipe = load_pipeline(args.model, model_path)
    if args.lora:  # peft adapter (rank/alpha/targets in the safetensors metadata)
        from peft import LoraConfig
        from peft.utils import set_peft_model_state_dict
        from safetensors import safe_open
        from safetensors.torch import load_file

        local = Path(args.lora)
        with safe_open(os.fspath(local), "pt") as handle:
            info = handle.metadata()
        config = LoraConfig(r=int(info["rank"]), lora_alpha=int(info["alpha"]), target_modules=info["target_modules"].split(","))
        if hasattr(pipe.transformer, "add_adapter"):
            pipe.transformer.add_adapter(config)
        else:  # PixArt has no PeftAdapterMixin
            from peft import inject_adapter_in_model
            inject_adapter_in_model(config, pipe.transformer)
        result = set_peft_model_state_dict(pipe.transformer, load_file(os.fspath(local)))
        print(f"[lora] loaded {args.lora}; unexpected keys: {len(getattr(result, 'unexpected_keys', []) or [])}",
              flush=True)

    def checkpoint() -> None:
        with manifest_path.open("w") as handle:
            for row in sorted(done.values(), key=lambda r: (r["prompt_id"], r["seed_requested"])):
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        tmp = work / "upload.tar"
        with tarfile.open(tmp, "w") as handle:
            handle.add(out_root, arcname=shard_name)
        store(tmp, out_tar)

    since = 0
    for prompt_id, seed in todo:
        prompt = by_id[prompt_id]
        width, height = spec["sizes"][prompt.get("aspect_ratio") or "3:2"]
        width, height = round(width * args.size_scale / 16) * 16, round(height * args.size_scale / 16) * 16
        start = time.time()
        image = generate(args.model, pipe, prompt["generation_prompt"], width, height, seed)
        latency = time.time() - start
        relative = Path(args.model) / prompt_id / f"seed_{seed}.png"
        target = out_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target)
        run_id = hashlib.sha256(f"{args.model}|{prompt_id}|{seed}".encode()).hexdigest()[:24]
        done[(prompt_id, seed)] = {
            "run_id": run_id,
            "benchmark_id": args.benchmark_id or args.model,
            "model_id": spec["repo"],
            "model_revision": spec["revision"],
            "prompt_id": prompt_id,
            "seed_requested": seed,
            "width": image.width,
            "height": image.height,
            "output_path": relative.as_posix(),
            "output_sha256": sha256_file(target),
            "latency_seconds": round(latency, 3),
            "status": "complete",
        }
        print(f"[gen] {prompt_id} seed={seed} {image.width}x{image.height} {latency:.1f}s", flush=True)
        since += 1
        if since >= args.checkpoint_every:
            checkpoint()
            since = 0
    checkpoint()
    print(f"[done] {len(done)} outputs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
