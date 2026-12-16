#!/usr/bin/env python3
"""Collect generated benchmark outputs, run a StructScore VLM judge, and score (all local).

  evaluate.py collect --run gen/qwen_image_2_1
      -> reads the run's shard tars, verifies output hashes, builds the validated root
         <eval-root>/<tag>/ and the judge input bundle <eval-root>/<tag>/judge_inputs.tar.
  evaluate.py judge --run gen/qwen_image_2_1 --judge strongfix --shards 4
      -> runs the chosen judge entry point (sequentially, one process per shard; or launch
         the printed commands on separate GPUs yourself).
  evaluate.py score --run gen/qwen_image_2_1 --model-id Qwen/Qwen-Image-2.1 --judge strongfix
      -> merges judge shards, binds annotations to the local images, runs score_benchmark.py.

<tag> is the run path with "/" replaced by "__"; <eval-root> defaults to work/eval ($D2E_EVAL_ROOT).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

CODE = Path(__file__).resolve().parents[1]
BENCH_SCRIPTS = CODE / "benchmark"
JUDGE_SCRIPTS = CODE / "judge"
PROMPTS = Path(os.environ.get("D2E_PROMPTS", "data/prompts_official_312.jsonl"))
LOCAL_ROOT = Path(os.environ.get("D2E_EVAL_ROOT", "work/eval"))
JUDGES = {  # name -> (entry point, result subdir)
    "base": ("run_vlm_judge.py", "qwen2_5_vl_7b"),  # reference protocol, Qwen2.5-VL-7B
    "strong": ("run_vlm_judge_strong.py", "qwen3_vl_32b"),  # reference protocol, Qwen3-VL-32B
    "q38": ("run_vlm_judge_q38.py", "qwen3_8_27b"),  # reference protocol, Qwen3.8-27B (thinking off)
    # repair-before-fallback fix of the protocol (judge_fix.py)
    "basefix": ("run_vlm_judge_basefix.py", "fix_qwen2_5_vl_7b"),
    "strongfix": ("run_vlm_judge_strongfix.py", "fix_qwen3_vl_32b"),  # primary judge
    "q38fix": ("run_vlm_judge_q38fix.py", "fix_qwen3_8_27b"),
    # protocol v2b: text-masked structure audit + leader-endpoint grounding probe (run_vlm_judge_v2.py)
    "v2b": ("run_vlm_judge_v2.py", "v2b_qwen3_vl_32b"),
}


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kwargs)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tag_for(run_path: str) -> str:
    return run_path.strip("/").replace("/", "__")


def collect(args: argparse.Namespace) -> None:
    tag = tag_for(args.run)
    root = LOCAL_ROOT / tag
    source = Path(args.source or args.run)
    extracted = root / "extracted"
    if extracted.exists():
        shutil.rmtree(extracted)
    extracted.mkdir(parents=True)
    for tar_path in sorted(source.rglob("shard-*.tar")):
        with tarfile.open(tar_path) as handle:
            handle.extractall(extracted, filter="data")
    rows, benchmark_ids = [], set()
    for manifest in sorted(extracted.rglob("run_manifest.jsonl")):
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            image = manifest.parent / row["output_path"]
            if not image.is_file() or sha256_file(image) != row["output_sha256"]:
                raise SystemExit(f"bad output {image}")
            rows.append(row)
            benchmark_ids.add(row["benchmark_id"])
    keys = {(r["prompt_id"], r["seed_requested"]) for r in rows}
    print(f"[collect] {tag}: {len(rows)} outputs, {len(keys)} unique, benchmark_ids={benchmark_ids}")
    if len(keys) != len(rows) or len(benchmark_ids) != 1:
        raise SystemExit("duplicate outputs or mixed benchmark ids")
    if len(rows) != args.expected:
        raise SystemExit(f"expected {args.expected} outputs, found {len(rows)} (use --expected to override)")
    (root / "VALIDATION.json").write_text(json.dumps(
        {"validation_passed": True, "benchmark_id": benchmark_ids.pop(), "outputs": len(rows)}, indent=2))
    bundle = root / "judge_inputs"
    if bundle.exists():
        shutil.rmtree(bundle)
    run([sys.executable, os.fspath(BENCH_SCRIPTS / "prepare_vlm_judge_inputs.py"), "--validated-root",
         os.fspath(root), "--prompts", os.fspath(PROMPTS), "--output-dir", os.fspath(bundle),
         "--expected-per-model", str(args.expected)], capture_output=True)
    archive = root / "judge_inputs.tar"
    with tarfile.open(archive, "w") as handle:
        handle.add(bundle, arcname=".")
    print(f"[collect] judge bundle -> {archive}")


def judge(args: argparse.Namespace) -> None:
    tag = tag_for(args.run)
    entry, subdir = JUDGES[args.judge]
    result_dir = LOCAL_ROOT / tag / f"judge_{subdir}"
    result_dir.mkdir(parents=True, exist_ok=True)
    for shard in range(args.shards):
        cmd = [sys.executable, os.fspath(JUDGE_SCRIPTS / entry), "--input-archive",
               os.fspath(LOCAL_ROOT / tag / "judge_inputs.tar"), "--result-path",
               os.fspath(result_dir / "shard-{shard_index:03d}-of-{shard_count:03d}.tar"),
               "--shard-index", str(shard), "--shard-count", str(args.shards),
               "--work-root", os.fspath(LOCAL_ROOT / tag / f"judge_work_{subdir}"),
               "--checkpoint-every", "20", "--max-new-tokens", "1024"]
        if args.model_dir:
            cmd += ["--model-dir", args.model_dir]
        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            run(cmd)


def score(args: argparse.Namespace) -> None:
    tag = tag_for(args.run)
    root = LOCAL_ROOT / tag
    subdir = JUDGES[args.judge][1]
    judged = root / f"judge_raw_{subdir}"
    if judged.exists():
        shutil.rmtree(judged)
    judged.mkdir(parents=True)
    annotations = []
    for tar_path in sorted((root / f"judge_{subdir}").rglob("shard-*.tar")):
        with tarfile.open(tar_path) as handle:
            handle.extractall(judged / "x", filter="data")
    for path in sorted((judged / "x").rglob("*.jsonl")):
        if "annotation" in path.name:
            annotations.append(path)
    merged = root / f"judge_annotations_{subdir}.jsonl"
    seen = set()
    with merged.open("w") as out:
        for path in annotations:
            for line in path.read_text().splitlines():
                row = json.loads(line)
                key = (row["model"], row["prompt_id"], row["seed"])
                if key not in seen:
                    seen.add(key)
                    out.write(line + "\n")
    print(f"[score] {len(seen)} judge annotations from {len(annotations)} files")
    scored = root / f"scored_{subdir}"
    scored.mkdir(exist_ok=True)
    run([sys.executable, os.fspath(BENCH_SCRIPTS / "prepare_vlm_diagnostic_scoring.py"), "--annotation",
         os.fspath(merged), "--validated-root", os.fspath(root), "--annotations-out",
         os.fspath(scored / "bound_annotations.jsonl"), "--run-manifest-out", os.fspath(scored / "run_manifest.jsonl"),
         "--report", os.fspath(scored / "BINDING.json")])
    seeds = {int(v) for v in args.seeds.split(",")}
    if seeds != {0, 1, 2}:  # seed subset of a full run, e.g. to compare with single-seed ablations
        scored = root / f"scored_{subdir}_seeds{'-'.join(map(str, sorted(seeds)))}"
        scored.mkdir(exist_ok=True)
        for name in ("bound_annotations.jsonl", "run_manifest.jsonl"):
            rows = [json.loads(line) for line in (root / f"scored_{subdir}" / name).read_text().splitlines() if line]
            key = "seed" if name.startswith("bound") else "seed_requested"
            (scored / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows
                                               if int(r[key]) in seeds))
    # the scorer checks each row against the benchmark prompt text (our generators record ids only)
    texts = {p["id"]: p["generation_prompt"] for p in map(json.loads, PROMPTS.read_text().splitlines()) if p}
    manifest = scored / "run_manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    for row in rows:
        row["original_prompt"] = texts[row["prompt_id"]]
        row["prompt_sha256"] = hashlib.sha256(row["original_prompt"].encode("utf-8")).hexdigest()
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    run([sys.executable, os.fspath(BENCH_SCRIPTS / "score_benchmark.py"), "--prompts", os.fspath(PROMPTS),
         "--annotations", os.fspath(scored / "bound_annotations.jsonl"), "--run-manifest",
         os.fspath(scored / "run_manifest.jsonl"), "--expected-model", args.model_id, "--expected-seeds",
         *args.seeds.split(","), "--score-missing-as-zero", "--bootstrap-iterations", "2000", "--json-out",
         os.fspath(scored / "summary.json"), "--markdown-out", os.fspath(scored / "summary.md"), "--scored-out",
         os.fspath(scored / "scored_rows.jsonl")])
    print((scored / "summary.md").read_text()[:3000])


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--run", required=True, help="directory with the run's shard-*.tar files")
    p.add_argument("--expected", type=int, default=936)
    p.add_argument("--source", help="directory of the shard tars if it differs from --run")
    p = sub.add_parser("judge")
    p.add_argument("--run", required=True)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--judge", choices=sorted(JUDGES), default="strongfix")
    p.add_argument("--model-dir", help="local judge checkpoint (default: pinned Hugging Face snapshot)")
    p.add_argument("--dry-run", action="store_true", help="only print the per-shard commands")
    p = sub.add_parser("score")
    p.add_argument("--run", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--judge", choices=sorted(JUDGES), default="strongfix")
    p.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    {"collect": collect, "judge": judge, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
