#!/usr/bin/env python3
"""Text-to-image LoRA for Sana-1.6B on Draw2Explain plates (weak-base experiment for the corpus adapter).

Sana lacks the strong technical-illustration prior of Qwen-Image 2.1 / ERNIE-Image. Data: webdataset tars of
training plates whose json carries "caption_exact" (+ optional captions-*.jsonl overrides). Flow matching as SanaPipeline samples: DC-AE latents
x scaling_factor, prompt encoded with the pipeline's default complex-human instruction, timestep = sigma * 1000 *
timestep_scale with the scheduler's flow shift, velocity target noise - x0; 10% empty captions keep CFG consistent.
Saves the peft LoRA state dict (safetensors) that gen_t2i.py --lora loads.

Launch with torchrun (one process per GPU).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tarfile
import time

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from env_setup import fetch_model, store  # noqa: E402
import torch  # noqa: E402

from train_lora import claim_output  # noqa: E402

BASE = ("Efficient-Large-Model/Sana_1600M_1024px_diffusers", "ac0da2ff55fbe434795be0dce883042e4d49e2fc")
TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="directory(ies) of training-plate webdataset tars (comma list)")
    parser.add_argument("--num-tars", type=int, default=0, help="data-scaling runs: only the first N tars")
    parser.add_argument("--captions", default="", help="directory of captions-*.jsonl overriding caption_exact")
    parser.add_argument("--output-dir", required=True, help="directory receiving LoRA checkpoints")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--target-area", type=int, default=1248 * 832)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nccl-net")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--work-root", default="work/train_sana")
    return parser.parse_args()


def load_samples(data: list[str], captions_dir: str, work: Path, rank: int, world: int,
                 num_tars: int = 0) -> list[tuple[bytes, str]]:
    captions = {}
    if captions_dir:
        local = Path(captions_dir)
        for path in local.rglob("captions-*.jsonl"):
            for row in map(json.loads, path.read_text().splitlines()):
                if row.get("caption"):
                    captions[row["key"]] = row["caption"]
    names = []
    for directory in data:
        names += [os.fspath(p) for p in Path(directory).glob("*.tar")]
    samples = []
    names = sorted(names)[:num_tars] if num_tars else sorted(names)
    few = len(names) < world  # fewer tars than ranks: every rank reads all, keeps every world-th plate
    for src in (names if few else names[rank::world]):
        local = Path(src)
        entries: dict[str, dict] = {}
        with tarfile.open(local) as handle:
            for member in handle:
                if member.isfile():
                    key, _, ext = member.name.rpartition(".")
                    entries.setdefault(key, {})[ext] = handle.extractfile(member).read()
        for key, entry in entries.items():
            if {"image", "json"} <= entry.keys():
                caption = captions.get(key) or json.loads(entry["json"]).get("caption_exact")
                if caption:
                    samples.append((entry["image"], caption))
    if few:
        samples = samples[rank::world]
    print(f"[data] rank {rank}: {len(samples)} plates ({len(captions)} recaptioned overall)", flush=True)
    return samples


def main() -> int:
    args = parse_args()
    import torch.distributed as dist
    from PIL import Image
    import inspect
    from diffusers import SanaPipeline
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > 1:
        if args.nccl_net:
            os.environ["NCCL_NET"] = args.nccl_net
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank)
    work = Path(args.work_root) / f"rank{rank}"
    work.mkdir(parents=True, exist_ok=True)
    out_prefix = args.output_dir.rstrip("/")
    if not claim_output(out_prefix, rank, world):
        return 0

    samples = load_samples(args.data.split(","), args.captions, work, rank, world, args.num_tars)
    pipe = SanaPipeline.from_pretrained(fetch_model(*BASE), torch_dtype=torch.bfloat16)
    chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
    pipe.to(device)
    for module in (pipe.text_encoder, pipe.vae, pipe.transformer):
        module.requires_grad_(False)
    pipe.text_encoder.eval()
    pipe.vae.eval()
    transformer = pipe.transformer
    transformer.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.alpha, init_lora_weights="gaussian",
                                       target_modules=TARGET_MODULES))
    try:
        transformer.enable_gradient_checkpointing()
    except ValueError as error:  # not every diffusers transformer implements it
        print(f"[lora] no gradient checkpointing: {error}", flush=True)
    transformer.train()
    params = [p for p in transformer.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    if rank == 0:
        print(f"[lora] trainable params {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    shift = float(pipe.scheduler.config.get("flow_shift", 3.0))
    scale = float(transformer.config.get("timestep_scale", 1.0))

    @torch.no_grad()
    def encode(payload: bytes, caption: str) -> dict:
        image = Image.open(io.BytesIO(payload)).convert("RGB")
        width, height, _ = calculate_dimensions(args.target_area, max(0.5, min(2.0, image.width / image.height)))
        width, height = width // 32 * 32, height // 32 * 32
        pixels = pipe.image_processor.preprocess(image.resize((width, height), Image.BICUBIC), height=height, width=width)
        x0 = pipe.vae.encode(pixels.to(device, torch.bfloat16)).latent.float() * pipe.vae.config.scaling_factor
        text, mask, _, _ = pipe.encode_prompt("" if rng.random() < 0.1 else caption, do_classifier_free_guidance=False,
                                              device=device, max_sequence_length=300, complex_human_instruction=chi)
        u = torch.sigmoid(torch.randn(1, device=device))  # logit-normal, then the scheduler's flow shift
        sigma = shift * u / (1 + (shift - 1) * u)
        noise = torch.randn_like(x0)
        xt = (1 - sigma) * x0 + sigma * noise
        return {"xt": xt.to(torch.bfloat16), "t": (sigma * 1000 * scale).expand(1).to(torch.bfloat16), "text": text,
                "mask": mask, "target": noise - x0}

    def save(step: int) -> None:
        if rank != 0:
            return
        state = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in get_peft_model_state_dict(transformer).items()}
        local = work / f"lora-{step:06d}.safetensors"
        save_file(state, os.fspath(local), metadata={"rank": str(args.rank), "alpha": str(args.alpha),
                                                      "target_modules": ",".join(TARGET_MODULES)})
        for dest in (f"{out_prefix}/lora-{step:06d}.safetensors", f"{out_prefix}/lora-latest.safetensors"):
            store(local, dest)
        print(f"[save] step {step}", flush=True)

    t0, running, order = time.time(), 0.0, []
    for step in range(args.steps):
        for _ in range(args.grad_accum):
            if not order:
                order = list(range(len(samples)))
                rng.shuffle(order)
            batch = encode(*samples[order.pop()])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = transformer(batch["xt"], encoder_hidden_states=batch["text"].to(torch.bfloat16),
                                   encoder_attention_mask=batch["mask"], timestep=batch["t"], return_dict=False)[0]
            loss = ((pred.float() - batch["target"]) ** 2).mean() / args.grad_accum
            loss.backward()
            running += loss.item()
        if world > 1:
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
            flat = torch.cat([g.flatten() for g in grads]).to(torch.bfloat16)
            dist.all_reduce(flat)
            flat = flat.float() / world
            offset = 0
            for p in params:
                p.grad = flat[offset : offset + p.numel()].view_as(p).clone()
                offset += p.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        if rank == 0 and (step + 1) % args.log_every == 0:
            print(f"[train] step {step + 1}/{args.steps} loss {running / args.log_every:.4f} "
                  f"lr {schedule.get_last_lr()[0]:.2e} {(time.time() - t0) / args.log_every:.1f}s/step", flush=True)
            running, t0 = 0.0, time.time()
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save(step + 1)
    if world > 1:
        dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
