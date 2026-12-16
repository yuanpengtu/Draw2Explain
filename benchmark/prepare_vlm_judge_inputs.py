#!/usr/bin/env python3
"""Assemble hash-verified generated images into a portable VLM-judge bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterable


DEFAULT_PROMPTS = Path("data/prompts_official_312.jsonl")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def linked_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validated-root", type=Path, action="append", required=True)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-per-model", type=int, default=936)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompts = read_jsonl(args.prompts)
    prompt_by_id = {str(row["id"]): row for row in prompts}
    if len(prompt_by_id) != len(prompts):
        raise ValueError("prompt IDs are not unique")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    bundled: list[dict[str, Any]] = []
    sample_keys: set[tuple[str, str, int]] = set()
    model_counts: dict[str, int] = {}
    for root_value in args.validated_root:
        root = root_value.resolve()
        validation_path = root / "VALIDATION.json"
        validation = read_json(validation_path)
        if validation.get("validation_passed") is not True:
            raise ValueError(f"strict validation did not pass: {validation_path}")
        model = str(validation["benchmark_id"])
        if model in model_counts:
            raise ValueError(f"duplicate model root: {model}")
        rows = []
        for manifest in sorted((root / "extracted").rglob("run_manifest.jsonl")):
            for run in read_jsonl(manifest):
                if run.get("status") != "complete":
                    continue
                prompt_id = str(run["prompt_id"])
                prompt = prompt_by_id.get(prompt_id)
                if prompt is None:
                    raise ValueError(f"unknown prompt ID: {prompt_id}")
                seed = int(run["seed_requested"])
                key = (model, prompt_id, seed)
                if key in sample_keys:
                    raise ValueError(f"duplicate sample: {key}")
                sample_keys.add(key)
                source = Path(str(run["output_path"]))
                source = source if source.is_absolute() else manifest.parent / source
                if not source.is_file():
                    raise ValueError(f"missing generated image: {source}")
                observed = sha256_file(source)
                if observed != run.get("output_sha256"):
                    raise ValueError(f"generated image hash mismatch: {source}")
                relative = Path("images") / model / prompt_id / f"seed_{seed}.png"
                destination = output / relative
                linked_copy(source, destination)
                record = {
                    "run_id": str(run["run_id"]),
                    "benchmark_id": model,
                    "model_id": str(run["model_id"]),
                    "model_revision": str(run["model_revision"]),
                    "prompt_id": prompt_id,
                    "seed": seed,
                    "image_path": relative.as_posix(),
                    "image_sha256": observed,
                    "latency_seconds": run.get("latency_seconds"),
                    "cost_usd": run.get("cost_usd"),
                    "prompt": prompt,
                    "prompt_record_sha256": canonical_sha256(prompt),
                }
                rows.append(record)
        if len(rows) != args.expected_per_model:
            raise ValueError(
                f"{model}: expected {args.expected_per_model} rows, found {len(rows)}"
            )
        model_counts[model] = len(rows)
        bundled.extend(rows)

    bundled.sort(key=lambda row: str(row["run_id"]))
    manifest_path = output / "JUDGE_INPUTS.jsonl"
    atomic_jsonl(manifest_path, bundled)
    summary = {
        "schema_version": "draw2explain_vlm_judge_inputs_v1",
        "outputs": len(bundled),
        "models": model_counts,
        "unique_sample_keys": len(sample_keys),
        "unique_image_hashes": len({row["image_sha256"] for row in bundled}),
        "prompt_manifest": {
            "path": str(args.prompts.resolve()),
            "sha256": sha256_file(args.prompts),
        },
        "judge_inputs": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
        },
    }
    atomic_json(output / "SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
