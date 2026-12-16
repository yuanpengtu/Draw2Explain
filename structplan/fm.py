"""Flow-matching inputs for (sketch, caption) -> image on Qwen-Image 2.1 (used by train_lora.py).

The sketch enters through the model's native condition-image path: vision context for the text encoder
plus clean VAE latents prepended to the noisy image latents.
"""

from __future__ import annotations

import math

import torch

LORA_PREFIX = "[StructPlan sketch-conditioned plate]\n"
# instruction for the frozen base model (zero-shot sketch conditioning)
ZERO_SHOT_PREFIX = (
    "The input image is a structure layout sketch for the requested plate: pastel boxes mark where each "
    "physical part is placed, hatched areas are cut away to expose the interior, blue arrows show the functional "
    "flow, and black text with leader lines are the callouts. Render the finished engineering explanation plate "
    "following this layout: draw real, physically correct parts in place of the boxes, keep every callout text "
    "verbatim with its leader ending on the same part, and do not draw the pastel boxes, hatching guides, dashed "
    "frame or dots themselves.\n\n"
)
# text-free variant: the generator draws only the object; callouts are typeset afterwards (annotate_plate.py)
TEXTFREE_PREFIX = (
    "The input image is a structure layout sketch for the requested plate: pastel boxes mark where each "
    "physical part is placed, hatched areas are cut away to expose the interior, and blue arrows show the "
    "functional flow. Render the finished engineering illustration following this layout: draw real, physically "
    "correct parts in place of the boxes, keep the left and right margins empty, draw no text, letters, numbers, "
    "labels or leader lines anywhere, and do not draw the pastel boxes, hatching guides, dashed frame itself.\n\n"
)
PREFIXES = {"lora": LORA_PREFIX, "zeroshot": ZERO_SHOT_PREFIX, "textfree": TEXTFREE_PREFIX}


def token_weights(graph: dict, lat_h: int, lat_w: int, label_w: float, small_w: float) -> torch.Tensor:
    """Per-token loss weights: callout boxes and small parts count more (they are what the plate explains)."""
    weights = torch.ones(lat_h, lat_w)
    for comp in graph.get("components", []):
        x1, y1, x2, y2 = comp["bbox"]
        if (x2 - x1) * (y2 - y1) < 20000:  # < 2% of the canvas
            weights[y1 * lat_h // 1000 : max(y1 * lat_h // 1000 + 1, y2 * lat_h // 1000),
                    x1 * lat_w // 1000 : max(x1 * lat_w // 1000 + 1, x2 * lat_w // 1000)].clamp_(min=small_w)
    for label in graph.get("labels", []):
        x1, y1, x2, y2 = label["bbox"]
        weights[y1 * lat_h // 1000 : max(y1 * lat_h // 1000 + 1, y2 * lat_h // 1000),
                x1 * lat_w // 1000 : max(x1 * lat_w // 1000 + 1, x2 * lat_w // 1000)] = label_w
    return (weights / weights.mean()).flatten()


@torch.no_grad()
def build_inputs(pipe, image, graph: dict, caption: str, *, device, target_area: int, condition_resolution: int,
                 sketch_scale: float, use_sketch: bool, label_weight: float, small_part_weight: float,
                 prefix: str = LORA_PREFIX, sketch_graph: dict | None = None, max_sigma: float = 1.0) -> dict:
    """Encode one (image, sketch-of-graph, caption) triple and draw a flow-matching (sigma, noise) pair.

    Returns the transformer kwargs plus the regression target; the same dict can be fed to several
    adapters (e.g. old and current policy) so they see identical noise.
    """
    from PIL import Image
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions, calculate_shift
    import sketch

    image = image.convert("RGBA")  # the Qwen-Image 2.1 VAE is RGBA-native (transparency support)
    ratio = max(0.5, min(2.0, image.width / image.height))
    width, height, _ = calculate_dimensions(target_area, ratio)
    image = image.resize((width, height), Image.BICUBIC)
    target = pipe.image_processor.preprocess(image, width=width, height=height).unsqueeze(2)
    x0 = pipe._encode_vae_image(target.to(device, torch.bfloat16), None)
    lat_h, lat_w = x0.shape[3:]
    x0 = pipe._pack_latents(x0, 1, x0.shape[1], lat_h, lat_w)
    if use_sketch:
        cond = sketch.render(sketch_graph or graph, round(width * sketch_scale),
                             round(height * sketch_scale)).convert("RGBA")
        cw, ch, _ = calculate_dimensions(condition_resolution ** 2, cond.width / cond.height)
        cond_input = pipe.image_processor.resize(cond, width=cw, height=ch)
        cond_vae = pipe.image_processor.preprocess(cond, width=cw, height=ch).unsqueeze(2)
        embeds, embeds_mask, pad_mask = pipe.encode_prompt(
            image=[cond_input], prompt=prefix + caption, device=device, num_images_per_prompt=1)
        cond_lat = pipe._encode_vae_image(cond_vae.to(device, torch.bfloat16), None)
        cl_h, cl_w = cond_lat.shape[3:]
        cond_lat = pipe._pack_latents(cond_lat, 1, cond_lat.shape[1], cl_h, cl_w)
        img_shapes = [[(1, cl_h, cl_w), (1, lat_h, lat_w)]]
    else:
        embeds, embeds_mask, pad_mask = pipe.encode_prompt(prompt=caption, device=device, num_images_per_prompt=1)
        cond_lat = None
        img_shapes = [[(1, lat_h, lat_w)]]
    pad_mask = torch.cat([pad_mask, pad_mask.new_ones(1, x0.shape[1] // 4)], dim=1)
    cfg = pipe.scheduler.config
    mu = calculate_shift(x0.shape[1], cfg.get("base_image_seq_len", 256), cfg.get("max_image_seq_len", 4096),
                         cfg.get("base_shift", 0.5), cfg.get("max_shift", 1.15))
    sigma = torch.sigmoid(torch.randn(1, device=device))  # logit-normal, then resolution time shift
    sigma = math.exp(mu) / (math.exp(mu) + (1 / sigma - 1))
    if max_sigma < 1.0:  # low-noise-only training: texture and lettering, not composition
        sigma = sigma * max_sigma
    noise = torch.randn_like(x0)
    xt = (1 - sigma) * x0 + sigma * noise
    return {
        "kwargs": {"hidden_states": xt if cond_lat is None else torch.cat([cond_lat, xt], dim=1),
                   "timestep": sigma.to(torch.bfloat16), "encoder_hidden_states": embeds,
                   "encoder_hidden_states_mask": embeds_mask, "img_shapes": img_shapes, "img_mask": pad_mask,
                   "return_dict": False},
        "target": (noise - x0).float(),
        "num_image_tokens": x0.shape[1],
        "latent_hw": (lat_h, lat_w),
        "weights": token_weights(graph, lat_h, lat_w, label_weight, small_part_weight).to(device),
    }


def predict(transformer, inputs: dict) -> torch.Tensor:
    """Velocity prediction for the image tokens (condition tokens are dropped)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):  # fp32 LoRA params, bf16 frozen base
        out = transformer(**inputs["kwargs"])[0]
    return out[:, -inputs["num_image_tokens"]:].float()


def weighted_mse(pred: torch.Tensor, inputs: dict) -> torch.Tensor:
    return (((pred - inputs["target"]) ** 2).mean(-1) * inputs["weights"]).mean()
