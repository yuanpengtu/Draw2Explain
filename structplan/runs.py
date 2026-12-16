"""Helpers for locally collected generation runs (shared by the routing scripts).

A *run* is a directory of ``shard-*.tar`` files in the run-manifest layout written by gen_t2i.py /
gen_structplan.py / annotate_plate.py. ``benchmark/evaluate.py collect`` extracts it to
``<eval-root>/<tag>/extracted``, where ``tag = run.strip("/").replace("/", "__")``.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tarfile

PROMPTS = Path(os.environ.get("D2E_PROMPTS", "data/prompts_official_312.jsonl"))
EVAL = Path(os.environ.get("D2E_EVAL_ROOT", "work/eval"))


def tag_for(run: str) -> str:
    return run.strip("/").replace("/", "__")


def manifest(run: str, eval_root: Path = EVAL) -> dict:
    """(prompt_id, seed) -> (manifest row, image path) of a collected run."""
    root = eval_root / tag_for(run) / "extracted"
    rows = {}
    for path in root.rglob("run_manifest.jsonl"):
        for row in map(json.loads, path.read_text().splitlines()):
            rows[(row["prompt_id"], int(row["seed_requested"]))] = (row, path.parent / row["output_path"])
    return rows


class RunWriter:
    """Writes a single-shard run (``<run>/shard-000-of-001.tar``) that evaluate.py can collect."""

    def __init__(self, run: str, work: Path):
        self.run, self.benchmark_id = run, run.rstrip("/").rsplit("/", 1)[-1]
        work.mkdir(parents=True, exist_ok=True)
        self.path = work / f"{self.benchmark_id}.tar"
        self.handle = tarfile.open(self.path, "w")
        self.rows: list[dict] = []

    def add(self, row: dict, payload: bytes, slot: int, extra: dict) -> None:
        relative = f"{self.benchmark_id}/{row['prompt_id']}/seed_{slot}.png"
        info = tarfile.TarInfo(f"shard-000-of-001/{relative}")
        info.size = len(payload)
        self.handle.addfile(info, io.BytesIO(payload))
        self.rows.append({**row, **extra, "benchmark_id": self.benchmark_id, "seed_requested": slot,
                          "output_path": relative})

    def close(self) -> None:
        body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                       for r in sorted(self.rows, key=lambda r: (r["prompt_id"], r["seed_requested"]))).encode()
        info = tarfile.TarInfo("shard-000-of-001/run_manifest.jsonl")
        info.size = len(body)
        self.handle.addfile(info, io.BytesIO(body))
        self.handle.close()
        target = Path(self.run) / "shard-000-of-001.tar"
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(self.path, target)
        self.path = target
        print(f"[select] {self.run}: {len(self.rows)} outputs")
