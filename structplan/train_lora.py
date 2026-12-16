#!/usr/bin/env python3
"""Train the StructPlan LoRA on a frozen Qwen-Image 2.1.

Each sample is (structure sketch rendered from the image's StructGraph annotation,
caption) -> real Draw2Explain image.  The sketch enters through the model's native
condition-image path (vision context for the text encoder + clean VAE latents
prepended to the noise), so the plug-in is just a LoRA on the transformer.

Launch with torchrun (one process per GPU).  LoRA gradients are all-reduced
manually; the frozen base is replicated on every rank.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tarfile
import time

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from env_setup import fetch_model, restore, store  # noqa: E402
import torch  # noqa: E402

from fm import TEXTFREE_PREFIX, build_inputs, predict, weighted_mse  # noqa: E402
from planprompt import textfree_brief  # noqa: E402
from quality import label_quality  # noqa: E402
import typeset  # noqa: E402

BASE = ("Qwen/Qwen-Image-2.1", "d26bb61231c349cf6b7896fa83353113880e1ba3")
DATA_ROOT = os.environ.get("D2E_CORPUS_DIR", "data/release_v1")  # corpus webdataset tars
NUM_TARS = 151
TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0", "img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out"]


def claim_output(out_prefix: str, rank: int, world: int) -> bool:
    """Create the output directory (rank 0) and synchronise ranks; returns True when training may proceed."""
    if rank == 0:
        Path(out_prefix).mkdir(parents=True, exist_ok=True)
    if world > 1:
        import torch.distributed as dist

        dist.barrier()
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True,
                        help="directory with train-*.jsonl StructGraphs (annotate_struct.py output; comma list)")
    parser.add_argument("--output-dir", required=True, help="directory receiving LoRA checkpoints")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--steps", type=int, default=6000, help="optimizer steps")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--target-area", type=int, default=1024 * 1024)
    parser.add_argument("--data-root", default=DATA_ROOT, help="directory(ies) of the webdataset tars (comma list)")
    parser.add_argument("--num-tars", default=str(NUM_TARS), help="tars per data root (comma list)")
    parser.add_argument("--nccl-net", help="force NCCL_NET (e.g. Socket on hosts whose nccl.conf names a missing transport)")
    parser.add_argument("--condition-resolution", type=int, default=1024,
                        help="side of the (square-area) condition image; = output side gives 1:1 glyphs to copy")
    parser.add_argument("--sketch-scale", type=float, default=0.5, help="sketch render size relative to the target")
    parser.add_argument("--cond-drop", type=float, default=0.1)
    parser.add_argument("--label-weight", type=float, default=3.0)
    parser.add_argument("--source-limit", default="", help="per source: use only the first N tars (e.g. 151,12)")
    parser.add_argument("--textfree-sketch", action="store_true",
                        help="match text-free inference: sketch without labels, TEXTFREE_PREFIX, caption + textfree_brief")
    parser.add_argument("--erase-text", action="store_true",
                        help="paint annotated label boxes and their orphaned leaders out of corpus images (typeset.py)")
    parser.add_argument("--small-part-weight", type=float, default=2.0)
    parser.add_argument("--min-components", type=int, default=3)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--work-root", default="work/train_lora")
    parser.add_argument("--no-verbatim", action="store_true",
                        help="never append the observed label texts to the caption (text-free corpus adapter)")
    parser.add_argument("--min-side", type=int, default=0, help="skip corpus images whose shorter side is smaller")
    parser.add_argument("--providers", default="", help="comma list: keep only corpus images from these providers")
    parser.add_argument("--captions", default="",
                        help="directory of captions-*.jsonl rows {key, caption} (e.g. verify_parts.py): train only on "
                             "these keys, with these captions")
    parser.add_argument("--clean-text", action="store_true",
                        help="text-consistent targets: erase annotated labels and their leaders from every image "
                             "(corpus and self-generated), drop label/callout instructions from the caption and ask "
                             "for no text; the erased regions are then supervised (use --label-weight 1)")
    parser.add_argument("--media", default="", help="comma list: keep only corpus images whose StructGraph style "
                                                     "medium is one of these (e.g. line_art,shaded_drawing,color_render)")
    parser.add_argument("--legible-labels", type=int, default=0,
                        help="keep only corpus images with at least this many grounded labels made of real words "
                             "(lettering supervision; patent reference numerals do not count)")
    parser.add_argument("--graph-captions", action="store_true",
                        help="corpus captions built from the image's own StructGraph (object, view, visible components, "
                             "relations), so every listed part is actually drawn, as in benchmark requests")
    parser.add_argument("--fit-canvas", action="store_true",
                        help="move each target's object into the inference plate geometry (centred, plan-sized, empty "
                             "callout margins; graph moved with it), see fit_canvas")
    parser.add_argument("--text-boxes", default="",
                        help="directory of train-*.jsonl rows {key, text_boxes} (VLM transcription of corpus images): "
                             "with --clean-text also erase every transcribed text item (numerals, titles, ungrounded "
                             "callouts) of corpus images; untranscribed corpus images are skipped")
    parser.add_argument("--textfree-only", action="store_true",
                        help="corpus images only if they carry no text at all: no annotated label and no transcribed text "
                             "item (needs --text-boxes); nothing is erased, so no orphaned leaders or smudges")
    parser.add_argument("--crop-object", action="store_true",
                        help="crop corpus images to their illustration (object and component boxes, 3%% pad), dropping "
                             "page furniture of scanned books: headers, body text, page numbers, digitisation marks")
    parser.add_argument("--overdraw", action="store_true",
                        help="with --fit-canvas: large drawn object, plan-sized sketch layout (see fit_canvas)")
    parser.add_argument("--guided-target", type=float, default=0.0,
                        help="guidance-consistent target for text-to-image samples: u + W (y - u), u = frozen base on "
                             "an empty prompt. Plain flow matching (W=1) pulls a guidance-distilled model back towards "
                             "its unguided field")
    parser.add_argument("--distill-cfg", type=float, default=0.0,
                        help="guidance distillation for text-to-image samples: target = n + W (c - n), c / n = frozen "
                             "base on the caption / --distill-negative at the same noisy latent; the data only sets "
                             "the noisy-latent distribution and the prompts, no pixels are imitated")
    parser.add_argument("--distill-negative", default=" ")
    parser.add_argument("--max-sigma", type=float, default=1.0,
                        help="train only at (shifted) noise levels below this; pair with gen_structplan --lora-start")
    parser.add_argument("--captions-only", action="store_true",
                        help="also drop self-generated (caption_exact) plates that have no --captions entry")
    parser.add_argument("--min-visible", type=float, default=0.0,
                        help="with verify_parts.py captions: minimum fraction of listed parts verified visible")
    parser.add_argument("--medium-tags", action="store_true",
                        help="append the corpus image's drawing medium to its caption (untagged = the base model's style)")
    parser.add_argument("--style-tags", action="store_true",
                        help="append the source's drawing style to the caption, so that style stays prompt-controlled")
    return parser.parse_args()


# ----------------------------------------------------------------------------- data
class StructDataset(torch.utils.data.IterableDataset):
    """Streams (image, graph, caption) from webdataset tars joined with their StructGraph annotations.

    Several sources may be mixed; each is (annotations dir, data root, number of tars). Only tars whose
    annotation file exists are used (annotation may still be running); the list is refreshed every epoch.
    """

    def __init__(self, sources: list[tuple[str, str, int]], work: Path, rank: int, world: int, seed: int,
                 min_components: int, limits: list[int] | None = None):
        super().__init__()
        self.limits = limits  # use only the first N tars of each source
        self.sources = [(ann.rstrip("/"), root.rstrip("/"), count) for ann, root, count in sources]
        self.work = work
        self.rank, self.world, self.seed = rank, world, seed
        self.min_components = min_components

    def _available(self) -> list[tuple[int, int]]:
        units = []
        for index, (annotations, _, count) in enumerate(self.sources):
            names = set(os.listdir(annotations)) if os.path.isdir(annotations) else set()
            limit = self.limits[index] if self.limits else count
            units += [(index, t) for t in range(min(count, limit)) if f"train-{t:05d}-of-{count:05d}.jsonl" in names]
        return units

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        epoch = 0
        while True:
            order = self._available() or [(0, t) for t in range(self.sources[0][2])]
            random.Random(self.seed + epoch).shuffle(order)
            slot, stride = self.rank * workers + worker, self.world * workers
            # with fewer tars than loader slots, slots reuse tars instead of starving the round-robin
            mine = order[slot % len(order) :: stride] if len(order) >= stride else \
                [order[(slot + k * stride) % len(order)] for k in range(max(1, len(order)))]
            for index, tid in mine:
                annotations, root, count = self.sources[index]
                name = f"train-{tid:05d}-of-{count:05d}"
                ann_local = Path(annotations) / f"{name}.jsonl"
                tar_local = Path(root) / f"{name}.tar"
                if not ann_local.is_file():
                    continue
                graphs = {}
                for line in ann_local.read_text().splitlines():
                    row = json.loads(line)
                    graph = row.get("graph")
                    if graph and len(graph.get("components", [])) >= self.min_components:
                        graphs[row["key"]] = graph
                if not graphs or not tar_local.is_file():
                    continue
                samples = []
                with tarfile.open(tar_local) as handle:
                    pending: dict[str, dict] = {}
                    for member in handle:
                        key, _, ext = member.name.rpartition(".")
                        if key not in graphs or not member.isfile():
                            continue
                        pending.setdefault(key, {})[ext] = handle.extractfile(member).read()
                        if {"json", "image"} <= pending[key].keys():
                            samples.append((key, pending.pop(key)))
                random.Random(self.seed + epoch + tid).shuffle(samples)
                for key, entry in samples:
                    record = json.loads(entry["json"])
                    if record.get("requested_labels") and not faithful(graphs[key], record["requested_labels"]):
                        continue
                    yield {"key": key, "image": entry["image"], "graph": graphs[key], "record": record}
            epoch += 1


def faithful(graph: dict, requested: list[str]) -> bool:
    """Self-generated plates are kept only if the observed callouts realise the requested labels:
    most labels present, none repeated, little stray text, leaders grounded on parts."""
    q = label_quality(graph, requested)
    return q["recall"] >= 0.75 and q["duplicates"] == 0 and q["extra"] <= 0.3 and q["grounded"] >= 0.75


STYLE_TAGS = {  # dominant drawing convention per provider of the release
    "uspto_patents": "Style: black-and-white patent line drawing.",
    "google_patents_us": "Style: black-and-white patent line drawing.",
    "internet_archive": "Style: historical printed book illustration.",
}


def usable(record: dict, min_side: int, providers: set[str]) -> bool:
    if providers and record.get("provider") not in providers:
        return False
    try:
        return min(int(record.get("width", 0)), int(record.get("height", 0))) >= min_side
    except (TypeError, ValueError):
        return min_side <= 0


def load_captions(directory: str, work: Path, min_visible: float = 0.0) -> dict[str, str]:
    local = Path(directory)
    out = {}
    for path in local.rglob("captions-*.jsonl"):
        for row in map(json.loads, path.read_text().splitlines()):
            # verify_parts.py rows: keep plates showing at least min_visible of their listed parts (and >= 4)
            if row.get("listed") and (row["visible"] < 4 or row["visible"] < min_visible * row["listed"]):
                continue
            if row.get("caption"):
                out[row["key"]] = row["caption"]
    print(f"[data] {len(out)} recaptioned images", flush=True)
    return out


def crop_object(image, graph: dict):
    """The illustration region: union of the object and component boxes, padded by 3% of the image."""
    iw, ih = image.size
    boxes = [c["bbox"] for c in graph.get("components", [])] + [(graph.get("object") or {}).get("bbox")]
    boxes = [b for b in boxes if b]
    pad = 0.03 * max(iw, ih)
    x0 = max(0, min(b[0] for b in boxes) * iw / 1000 - pad)
    y0 = max(0, min(b[1] for b in boxes) * ih / 1000 - pad)
    x1 = min(iw, max(b[2] for b in boxes) * iw / 1000 + pad)
    y1 = min(ih, max(b[3] for b in boxes) * ih / 1000 + pad)
    return image.crop((round(x0), round(y0), round(x1), round(y1))) if x1 - x0 > 64 and y1 - y0 > 64 else image


def load_text_boxes(directory: str, work: Path) -> dict[str, list]:
    local = Path(directory)
    out = {}
    for path in local.rglob("train-*.jsonl"):
        for row in map(json.loads, path.read_text().splitlines()):
            out[row["key"]] = row["text_boxes"]
    print(f"[data] {len(out)} transcribed corpus images", flush=True)
    return out


LABEL_SENTENCE = re.compile(r"[^.]*\b(labels?|callouts?|leaders?|lettering|verbatim|annotat\w*)\b[^.]*\.?", re.I)
NO_TEXT = " Draw no text, letters, numbers, labels or leader lines."
MEDIUM_TAGS = {"line_art": "Style: black-and-white line drawing.", "shaded_drawing": "Style: shaded technical drawing.",
               "color_render": "Style: color technical rendering."}


WORD_LABEL = re.compile(r"^[A-Za-z][A-Za-z\- ]{2,39}$")


def legible_labels(graph: dict) -> int:
    return sum(1 for l in graph.get("labels", []) if l.get("target") and WORD_LABEL.match(l.get("text", "").strip()))


MEDIUM_NOUN = {"line_art": "black-and-white technical line drawing", "shaded_drawing": "shaded technical drawing",
               "color_render": "color technical illustration"}


def graph_caption(graph: dict, rng: random.Random) -> str:
    """Benchmark-style request whose listed parts and relations are exactly the annotated, visible ones."""
    obj = (graph.get("object") or {}).get("name") or "engineered device"
    view = (graph.get("view") or "cutaway").replace("_", " ")
    medium = MEDIUM_NOUN.get((graph.get("style") or {}).get("medium"), "technical illustration")
    names = {c["id"]: c["name"] for c in graph.get("components", []) if c.get("name")}
    parts = list(dict.fromkeys(names.values()))
    rels = [f"the {names[r['subject']].lower()} is {r['predicate'].replace('_', ' ')} the {names[r['object']].lower()}"
            for r in graph.get("relations", []) if r.get("subject") in names and r.get("object") in names]
    rng.shuffle(rels)
    text = f"Create a {medium} of one complete {obj} shown as a {view}, exposing its internal structure. "
    text += "Include these visible physical elements: " + ", ".join(parts[:16]) + "."
    if rels:
        text += " Required physical relationships: " + "; ".join(rels[:4]) + "."
    return text


PLATE = (1584, 1056)  # typeset-route output size


def fit_canvas(image, graph: dict, rng: random.Random, overdraw: bool = False):
    """Move the drawn object into the inference plate geometry: planned objects sit centred between the empty
    callout columns at ~38% x 31% of the canvas (plans, 10-90%: w 30-48%, h 21-48%), while corpus and
    self-generated objects fill the frame (63-79% x 45-82%). Crop the object, rescale it into a plan-sized box on
    a plain plate and move the graph with it (labels are dropped; a main panel frames the object as in plans).

    overdraw: the zero-shot route draws the object 1.1-2.3x larger than its planned box (median 1.4), and drawing
    size drives part recall and relation accuracy. The plate then shows the object large (55-75% x 60-80% of the
    canvas) while the sketch graph keeps a plan-sized layout 1.2-1.8x smaller around the same centre, so the
    adapter learns the sketch as a relative layout rather than as an absolute scale.
    Returns (plate, graph of the plate, graph for the sketch), or Nones for dark backgrounds."""
    from PIL import Image, ImageDraw, ImageFilter, ImageStat

    image = image.convert("RGB")
    iw, ih = image.size
    boxes = [c["bbox"] for c in graph.get("components", [])] + [(graph.get("object") or {}).get("bbox")]
    boxes = [b for b in boxes if b]
    x0, y0 = min(b[0] for b in boxes) * iw / 1000, min(b[1] for b in boxes) * ih / 1000
    x1, y1 = max(b[2] for b in boxes) * iw / 1000, max(b[3] for b in boxes) * ih / 1000
    pad = 0.02 * max(iw, ih)
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(iw, x1 + pad), min(ih, y1 + pad)
    crop = image.crop((round(x0), round(y0), round(x1), round(y1)))
    cw, ch = crop.size
    W, H = PLATE
    if overdraw:
        s = min(rng.uniform(0.55, 0.75) * W / cw, rng.uniform(0.60, 0.80) * H / ch, 2.0)
        s_sketch = s / rng.uniform(1.2, 1.8)
    else:
        s = s_sketch = min(rng.uniform(0.30, 0.48) * W / cw, rng.uniform(0.25, 0.48) * H / ch, 2.0)
    nw, nh = max(1, round(cw * s)), max(1, round(ch * s))
    cx, cy = W * rng.uniform(0.47, 0.53), H * rng.uniform(0.47, 0.53)
    ox, oy = round(cx - nw / 2), round(cy - nh / 2)
    ring = Image.new("L", crop.size, 255)
    ImageDraw.Draw(ring).rectangle((2, 2, cw - 3, ch - 3), fill=0)
    bg = tuple(round(v) for v in ImageStat.Stat(crop, mask=ring).median)
    if sum(bg) < 3 * 170:  # dark or scene background: unlike any plate the typeset route asks for
        return None, None, None
    bg = (255, 255, 255) if sum(bg) >= 3 * 235 else bg
    plate = Image.new("RGB", PLATE, bg)
    feather = max(2, round(0.03 * min(nw, nh)))
    mask = Image.new("L", (nw, nh), 0)
    ImageDraw.Draw(mask).rectangle((feather, feather, nw - 1 - feather, nh - 1 - feather), fill=255)
    plate.paste(crop.resize((nw, nh), Image.BICUBIC), (ox, oy), mask.filter(ImageFilter.GaussianBlur(feather / 2)))

    def moved(scale: float) -> dict:
        def move(b):
            return [round((cx + (b[0] * iw / 1000 - x0 - cw / 2) * scale) * 1000 / W),
                    round((cy + (b[1] * ih / 1000 - y0 - ch / 2) * scale) * 1000 / H),
                    round((cx + (b[2] * iw / 1000 - x0 - cw / 2) * scale) * 1000 / W),
                    round((cy + (b[3] * ih / 1000 - y0 - ch / 2) * scale) * 1000 / H)]

        out = {**graph, "labels": []}
        out["components"] = [{**c, "bbox": move(c["bbox"])} for c in graph.get("components", [])]
        out["cut_regions"] = [{**c, "bbox": move(c["bbox"])} for c in graph.get("cut_regions", []) if c.get("bbox")]
        region = [x0 * 1000 / iw, y0 * 1000 / ih, x1 * 1000 / iw, y1 * 1000 / ih]
        obj = move((graph.get("object") or {}).get("bbox") or region)
        out["object"] = {**(graph.get("object") or {}), "bbox": obj}
        panels = [{**p, "bbox": move(p["bbox"])} for p in graph.get("panels", []) if p.get("bbox")]
        out["panels"] = panels or [{"role": "main", "bbox": [max(0, obj[0] - 96), max(0, obj[1] - 46),
                                                              min(1000, obj[2] + 106), min(1000, obj[3] + 50)]}]
        return out

    plate_graph = moved(s)
    return plate, plate_graph, (moved(s_sketch) if overdraw else plate_graph)


def scrub_caption(caption: str) -> str:
    """Remove every sentence that asks for labels, callouts or leaders, then ask for a text-free drawing."""
    return re.sub(r"\s+", " ", LABEL_SENTENCE.sub("", caption)).strip() + NO_TEXT


def caption_for(record: dict, rng: random.Random) -> str:
    if record.get("caption_exact"):  # self-generated plate: the prompt that produced it
        return record["caption_exact"]
    options = [record.get("prompt_t2i_en"), record.get("caption_detailed_en"), record.get("caption_short_en")]
    weights = [0.6, 0.35, 0.05]
    choices = [(o, w) for o, w in zip(options, weights) if o]
    if not choices:
        return "An engineering structure illustration."
    return rng.choices([c[0] for c in choices], weights=[c[1] for c in choices])[0]


# ----------------------------------------------------------------------------- main
def main() -> int:
    args = parse_args()
    import torch.distributed as dist
    from PIL import Image
    from diffusers import QwenImage21Pipeline
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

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

    pipe = QwenImage21Pipeline.from_pretrained(fetch_model(*BASE), torch_dtype=torch.bfloat16)
    pipe.to(device)
    for module in (pipe.text_encoder, pipe.vae, pipe.transformer):
        module.requires_grad_(False)
    pipe.text_encoder.eval()
    pipe.vae.eval()
    transformer = pipe.transformer
    transformer.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.alpha, init_lora_weights="gaussian",
                                       target_modules=TARGET_MODULES))
    transformer.enable_gradient_checkpointing()
    transformer.train()
    params = [p for p in transformer.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    if rank == 0:
        print(f"[lora] trainable params {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))

    # resume
    start_step = 0
    state_local = work / "state.pt"
    if restore(f"{out_prefix}/state_latest.pt", state_local):
        state = torch.load(state_local, map_location="cpu", weights_only=False)
        for p, saved in zip(params, state["params"]):
            p.data.copy_(saved.to(device))
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        start_step = state["step"]
        print(f"[resume] step {start_step}", flush=True)

    annotations, roots = args.annotations.split(","), args.data_root.split(",")
    counts = [int(c) for c in str(args.num_tars).split(",")]
    if not len(annotations) == len(roots) == len(counts):
        raise SystemExit("--annotations, --data-root and --num-tars need the same number of entries")
    limits = [int(c) for c in args.source_limit.split(",")] if args.source_limit else None
    if limits and len(limits) != len(counts):
        raise SystemExit("--source-limit needs one entry per source")
    dataset = StructDataset(list(zip(annotations, roots, counts)), work / "data", rank, world,
                            args.seed + start_step, args.min_components, limits)
    loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=4, prefetch_factor=4,
                                         persistent_workers=True)
    stream = iter(loader)

    def save(step: int) -> None:
        if rank != 0:
            return
        directory = work / f"lora-{step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        lora_state = {k: v.to(torch.bfloat16) for k, v in get_peft_model_state_dict(transformer).items()}
        QwenImage21Pipeline.save_lora_weights(os.fspath(directory), transformer_lora_layers=lora_state)
        weights = directory / "pytorch_lora_weights.safetensors"
        for dest in (f"{out_prefix}/lora-{step:06d}.safetensors", f"{out_prefix}/lora-latest.safetensors"):
            store(weights, dest)
        torch.save({"params": [p.detach().cpu() for p in params], "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "step": step}, state_local)
        store(state_local, f"{out_prefix}/state_latest.pt")
        print(f"[save] step {step}", flush=True)

    providers = {p for p in args.providers.split(",") if p}
    media = {m for m in args.media.split(",") if m}
    captions = load_captions(args.captions, work, args.min_visible) if args.captions else {}
    text_boxes = load_text_boxes(args.text_boxes, work) if args.text_boxes else None
    t0, running = time.time(), 0.0
    for step in range(start_step, args.steps):
        for _ in range(args.grad_accum):
            sample = next(stream)
            # corpus filters; self-generated prior-preservation plates (caption_exact) always pass
            while (args.captions_only and sample["key"] not in captions) or not sample["record"].get("caption_exact") and (
                    ((args.min_side or providers) and not usable(sample["record"], args.min_side, providers)) or
                    (captions and sample["key"] not in captions) or
                    (media and (sample["graph"].get("style") or {}).get("medium") not in media) or
                    (args.legible_labels and legible_labels(sample["graph"]) < args.legible_labels) or
                    (text_boxes is not None and sample["key"] not in text_boxes) or
                    (args.textfree_only and (sample["graph"].get("labels") or text_boxes.get(sample["key"])))):
                sample = next(stream)
            try:
                image = Image.open(io.BytesIO(sample["image"]))
                if image.mode in ("RGBA", "LA", "P"):  # transparent SVG renders: white paper, not black
                    rgba = image.convert("RGBA")
                    image = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
            except Exception:
                continue
            graph = sample["graph"]
            if args.clean_text or (args.erase_text and not sample["record"].get("caption_exact")):
                boxes = [l["bbox"] for l in graph.get("labels", []) if l.get("bbox")]
                if text_boxes is not None and not sample["record"].get("caption_exact"):
                    boxes += text_boxes.get(sample["key"], [])
                if boxes:
                    image = typeset.erase(typeset.erase_leaders(image.convert("RGB"), boxes), boxes)
            if args.crop_object and not sample["record"].get("caption_exact") and graph.get("components"):
                image = crop_object(image, graph)
            sketch_graph = None
            if args.fit_canvas and graph.get("components"):
                image, graph, sketch_graph = fit_canvas(image, graph, rng, overdraw=args.overdraw)
                if image is None:
                    continue
            caption = captions.get(sample["key"]) or caption_for(sample["record"], rng)
            if args.graph_captions and not sample["record"].get("caption_exact"):
                caption = graph_caption(graph, rng)
            if args.medium_tags and not sample["record"].get("caption_exact"):
                caption += " " + MEDIUM_TAGS.get((graph.get("style") or {}).get("medium"), "")
            if args.clean_text:
                caption = scrub_caption(caption)
            if args.style_tags and sample["record"].get("provider") in STYLE_TAGS:
                caption += " " + STYLE_TAGS[sample["record"]["provider"]]
            texts = [l["text"] for l in graph.get("labels", []) if l.get("target") and len(l["text"]) <= 40]
            if texts and not args.no_verbatim and rng.random() < 0.7 and not sample["record"].get("caption_exact"):  # mimic benchmark prompts that list verbatim callouts
                caption += " Text (verbatim): " + ", ".join(f'"{t}"' for t in dict.fromkeys(texts)) + \
                    ". Every label appears once with a leader pointing to its part."
            use_sketch = rng.random() >= args.cond_drop
            extra = {}
            if args.textfree_sketch and use_sketch:
                caption += "\n\n" + textfree_brief(graph)
                extra = {"prefix": TEXTFREE_PREFIX, "sketch_graph": {**(sketch_graph or graph), "labels": []}}
            seed = rng.randrange(1 << 30)
            torch.manual_seed(seed)
            inputs = build_inputs(pipe, image, graph, caption, device=device, target_area=args.target_area,
                                  condition_resolution=args.condition_resolution, sketch_scale=args.sketch_scale,
                                  use_sketch=use_sketch, label_weight=args.label_weight,
                                  small_part_weight=args.small_part_weight, max_sigma=args.max_sigma, **extra)
            if args.distill_cfg > 1 and not use_sketch:
                torch.manual_seed(seed)  # same timestep and noise, negative prompt
                negative = build_inputs(pipe, image, graph, args.distill_negative, device=device,
                                        target_area=args.target_area, condition_resolution=args.condition_resolution,
                                        sketch_scale=args.sketch_scale, use_sketch=False, label_weight=args.label_weight,
                                        small_part_weight=args.small_part_weight, max_sigma=args.max_sigma)
                with torch.no_grad():
                    transformer.disable_adapters()
                    cond, uncond = predict(transformer, inputs), predict(transformer, negative)
                    transformer.enable_adapters()
                inputs["target"] = uncond + args.distill_cfg * (cond - uncond)
            elif args.guided_target > 1 and not use_sketch:
                torch.manual_seed(seed)  # same timestep and noise, empty prompt
                empty = build_inputs(pipe, image, graph, " ", device=device, target_area=args.target_area,
                                     condition_resolution=args.condition_resolution, sketch_scale=args.sketch_scale,
                                     use_sketch=False, label_weight=args.label_weight,
                                     small_part_weight=args.small_part_weight, max_sigma=args.max_sigma)
                with torch.no_grad():
                    transformer.disable_adapters()
                    uncond = predict(transformer, empty)
                    transformer.enable_adapters()
                inputs["target"] = uncond + args.guided_target * (inputs["target"] - uncond)
            loss = weighted_mse(predict(transformer, inputs), inputs) / args.grad_accum
            loss.backward()
            running += loss.item()
        if world > 1:  # one bf16 bucket: per-tensor all-reduces are slow across single-GPU hosts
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
            elapsed = time.time() - t0
            print(f"[train] step {step + 1}/{args.steps} loss {running / args.log_every:.4f} "
                  f"lr {schedule.get_last_lr()[0]:.2e} {elapsed / args.log_every:.1f}s/step", flush=True)
            running, t0 = 0.0, time.time()
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save(step + 1)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
