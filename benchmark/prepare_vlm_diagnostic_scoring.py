#!/usr/bin/env python3
"""Bind validated VLM diagnostics back to canonical local generation artifacts.

The judge sees a portable copy of each image, so its annotation path is
not the same path recorded by the canonical generation manifest.  This tool
verifies the shared sample identity and SHA-256, then rewrites only the local
image path so ``score_benchmark.py`` can independently re-check the original
generation manifests.  The output remains explicitly non-official.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any, Iterable


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            rows.append(value)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, action="append", required=True)
    parser.add_argument("--validated-root", type=Path, action="append", required=True)
    parser.add_argument("--annotations-out", type=Path, required=True)
    parser.add_argument("--run-manifest-out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs: dict[tuple[str, str, str], dict[str, Any]] = {}
    benchmark_ids: dict[str, str] = {}
    for root_value in args.validated_root:
        root = root_value.resolve()
        validation = read_json(root / "VALIDATION.json")
        if validation.get("validation_passed") is not True:
            raise ValueError(f"strict generation validation did not pass: {root}")
        benchmark_id = str(validation.get("benchmark_id") or "")
        for manifest_path in sorted((root / "extracted").rglob("run_manifest.jsonl")):
            for row in read_jsonl(manifest_path):
                if row.get("status") != "complete":
                    continue
                model = str(row.get("model_id") or "")
                prompt_id = str(row.get("prompt_id") or "")
                seed = str(row.get("seed_requested"))
                key = (model, prompt_id, seed)
                if not model or not prompt_id or seed == "None":
                    raise ValueError(f"incomplete generation key: {key}")
                if key in runs:
                    raise ValueError(f"duplicate generation key: {key}")
                output = Path(str(row.get("output_path") or ""))
                output = output if output.is_absolute() else manifest_path.parent / output
                output = output.resolve()
                if not output.is_file():
                    raise ValueError(f"missing generated image: {output}")
                observed = sha256_file(output)
                if observed != row.get("output_sha256"):
                    raise ValueError(f"generated image hash mismatch: {output}")
                copied = dict(row)
                copied["output_path"] = str(output)
                runs[key] = copied
                previous = benchmark_ids.setdefault(model, benchmark_id)
                if previous != benchmark_id:
                    raise ValueError(f"model maps to multiple benchmark IDs: {model}")

    annotations: dict[tuple[str, str, str], dict[str, Any]] = {}
    repair_count = 0
    for annotation_path in args.annotation:
        for row in read_jsonl(annotation_path.resolve()):
            if row.get("annotator_type") != "automated_vlm_diagnostic":
                raise ValueError("only automated VLM diagnostics are accepted")
            if row.get("blinding_confirmed") is not False:
                raise ValueError("diagnostic annotation must not claim human blinding")
            key = (str(row.get("model") or ""), str(row.get("prompt_id") or ""), str(row.get("seed")))
            if key in annotations:
                raise ValueError(f"duplicate annotation key: {key}")
            run = runs.get(key)
            if run is None:
                raise ValueError(f"annotation has no validated generation: {key}")
            if str(row.get("source_run_id") or "") != str(run.get("run_id") or ""):
                raise ValueError(f"source run ID mismatch: {key}")
            if str(row.get("image_sha256") or "") != str(run.get("output_sha256") or ""):
                raise ValueError(f"annotation image hash mismatch: {key}")
            copied = dict(row)
            copied["image_path"] = str(run["output_path"])
            copied["latency_seconds"] = run.get("latency_seconds")
            copied["cost_usd"] = run.get("cost_usd")
            repair_count += len(copied.get("parser_repairs") or [])
            annotations[key] = copied

    if set(annotations) != set(runs):
        missing = sorted(set(runs) - set(annotations))
        extra = sorted(set(annotations) - set(runs))
        raise ValueError(
            f"diagnostic completeness mismatch: missing={len(missing)} extra={len(extra)}"
        )
    ordered_keys = sorted(runs)
    bound_annotations = [annotations[key] for key in ordered_keys]
    bound_runs = [runs[key] for key in ordered_keys]
    write_jsonl_atomic(args.annotations_out, bound_annotations)
    write_jsonl_atomic(args.run_manifest_out, bound_runs)
    report = {
        "schema_version": "draw2explain_vlm_diagnostic_scoring_bundle_v1",
        "diagnostic_only": True,
        "official_structscore": False,
        "models": {
            model: {
                "benchmark_id": benchmark_ids[model],
                "outputs": sum(key[0] == model for key in ordered_keys),
            }
            for model in sorted(benchmark_ids)
        },
        "outputs": len(ordered_keys),
        "unique_image_hashes": len({str(row["output_sha256"]) for row in bound_runs}),
        "parser_repairs": repair_count,
        "annotations": file_record(args.annotations_out),
        "run_manifest": file_record(args.run_manifest_out),
    }
    write_json_atomic(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
