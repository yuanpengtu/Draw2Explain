#!/usr/bin/env python3
"""StructPlan verifier: parse generated images back into StructGraphs and score them
against the plan and the prompt's required labels (used for best-of-N selection).

Score components (all in [0, 1]):
  label_recall     required labels found verbatim (fuzzy) in the image
  label_unique     1 - fraction of required labels drawn more than once
  label_clean      1 - fraction of observed text items that match nothing requested
  grounding        matched labels whose leader target name agrees with the planned part
  component_recall planned component names found among observed components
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

from quality import norm, same_text  # noqa: E402
import structgraph  # noqa: E402
from annotate_struct import VLMS  # noqa: E402

WEIGHTS = {"label_recall": 0.35, "label_unique": 0.15, "label_clean": 0.15, "grounding": 0.2, "component_recall": 0.15}


def name_overlap(a: str, b: str) -> float:
    wa = {w for w in a.lower().replace("-", " ").split() if len(w) > 2}
    wb = {w for w in b.lower().replace("-", " ").split() if len(w) > 2}
    return len(wa & wb) / max(1, len(wa | wb))


def score(observed: dict | None, plan: dict | None, required: list[str]) -> dict[str, float]:
    if not observed:
        return {**{k: 0.0 for k in WEIGHTS}, "total": 0.0}
    obs_labels = observed.get("labels", [])
    obs_comps = {c["id"]: c["name"] for c in observed.get("components", [])}
    required = required or [l["text"] for l in (plan or {}).get("labels", [])]
    hits = {r: [l for l in obs_labels if same_text(l["text"], r)] for r in required}
    found = [r for r in required if hits[r]]
    out = {
        "label_recall": len(found) / max(1, len(required)),
        "label_unique": 1 - sum(1 for r in found if len(hits[r]) > 1) / max(1, len(found)),
        "label_clean": 1 - sum(1 for l in obs_labels if not any(same_text(l["text"], r) for r in required))
        / max(1, len(obs_labels)),
    }
    plan_target = {}
    if plan:
        plan_names = {c["id"]: c["name"] for c in plan.get("components", [])}
        for label in plan.get("labels", []):
            if label.get("target") in plan_names:
                plan_target[norm(label["text"])] = plan_names[label["target"]]
    grounded = 0
    for r in found:
        observed_targets = [obs_comps.get(l.get("target") or "", "") for l in hits[r]]
        expected = plan_target.get(norm(r), r)  # fall back to the label text itself as the part name
        if any(name_overlap(t, expected) >= 0.3 or name_overlap(t, r) >= 0.3 for t in observed_targets if t):
            grounded += 1
    out["grounding"] = grounded / max(1, len(found))
    planned_names = [c["name"] for c in (plan or {}).get("components", [])]
    out["component_recall"] = (
        sum(1 for n in planned_names if any(name_overlap(n, o) >= 0.3 for o in obs_comps.values()))
        / max(1, len(planned_names)) if planned_names else 0.0
    )
    out["total"] = sum(WEIGHTS[k] * out[k] for k in WEIGHTS)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", required=True, help="directory with generation shard tars")
    parser.add_argument("--plans", help="directory with plans-*.jsonl")
    parser.add_argument("--prompts", default="data/prompts_official_312.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vlm", choices=sorted(VLMS), default="qwen3-vl-32b")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--work-root", default="work/verify")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from PIL import Image
    from vllm import LLM, SamplingParams

    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    # shard by generation tar so each verifier job reads only its own tars
    tars = sorted(p.name for p in Path(args.gen).glob("*.tar"))
    mine = [Path(args.gen) / name for name in tars[args.shard_index :: args.shard_count]]
    plans = {}
    if args.plans:
        for path in Path(args.plans).rglob("plans-*.jsonl"):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                plans[row["prompt_id"]] = row.get("graph")
    prompts_path = Path(args.prompts)
    prompts = {p["id"]: p for p in (json.loads(l) for l in prompts_path.read_text().splitlines() if l.strip())}

    items = []
    for tar_path in sorted(p for p in mine if p.name.startswith("shard-")):
        with tarfile.open(tar_path) as handle:
            manifest = next((m for m in handle if m.name.endswith("run_manifest.jsonl")), None)
            if manifest is None:
                continue
            base = Path(manifest.name).parent
            for line in handle.extractfile(manifest).read().decode().splitlines():
                row = json.loads(line)
                items.append((tar_path, (base / row["output_path"]).as_posix(), row))
    items.sort(key=lambda x: (x[2]["prompt_id"], x[2]["seed_requested"]))
    print(f"[plan] images={len(items)}", flush=True)

    llm = LLM(model=fetch_model(*VLMS[args.vlm]), max_model_len=8192,  # bf16: online fp8 breaks the vision tower
              gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"max_pixels": 1280 * 1280, "min_pixels": 256 * 256},
              enable_prefix_caching=True, max_num_seqs=128)
    sampling = SamplingParams(temperature=0.0, max_tokens=2048, repetition_penalty=1.03)
    rows = []
    for start in range(0, len(items), 256):
        chunk = items[start : start + 256]
        conversations = []
        for tar_path, member, row in chunk:
            with tarfile.open(tar_path) as handle:
                image = Image.open(io.BytesIO(handle.extractfile(member).read())).convert("RGB")
            conversations.append([{"role": "user", "content": [
                {"type": "image_pil", "image_pil": image}, {"type": "text", "text": structgraph.build_prompt()}]}])
        outputs = llm.chat(conversations, sampling, use_tqdm=False)
        for (tar_path, member, row), output in zip(chunk, outputs):
            raw = structgraph.extract_json(output.outputs[0].text)
            try:
                observed = structgraph.normalize(raw) if raw else None
            except Exception:
                observed = None
            prompt = prompts.get(row["prompt_id"], {})
            result = score(observed, plans.get(row["prompt_id"]), prompt.get("required_labels") or [])
            rows.append({"benchmark_id": row["benchmark_id"], "prompt_id": row["prompt_id"],
                         "seed": row["seed_requested"], "output_sha256": row["output_sha256"], **result,
                         "observed": observed})
        print(f"[verify] {len(rows)}/{len(items)}", flush=True)
    out = work / f"verify-{args.shard_index:03d}-of-{args.shard_count:03d}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    store(out, Path(args.output_dir) / out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
