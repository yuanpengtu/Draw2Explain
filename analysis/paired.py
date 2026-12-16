#!/usr/bin/env python3
"""Paired per-prompt comparison of scored runs against a reference run (same prompts and seeds).

Usage: paired.py <reference run> <run> [<run> ...] [--judge strongfix]
Runs are tags of runs collected by benchmark/evaluate.py under gen/, without the gen__ prefix,
e.g. native__qwen_image_2_1 structplan__qwen_image_2_1 (directory <eval-root>/gen__<tag>).
Prints mean score / critical errors / label F1 differences with their standard errors.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics

EVAL = Path(os.environ.get("D2E_EVAL_ROOT", "work/eval"))  # benchmark/evaluate.py local root
JUDGES = {"base": "qwen2_5_vl_7b", "strong": "qwen3_vl_32b", "q38": "qwen3_8_27b", "basefix": "fix_qwen2_5_vl_7b",
          "strongfix": "fix_qwen3_vl_32b", "q38fix": "fix_qwen3_8_27b", "v2b": "v2b_qwen3_vl_32b"}


def load(run: str, judge: str) -> dict:
    root = EVAL / f"gen__{run}"
    scored = sorted(root.glob(f"scored_{JUDGES[judge]}*/scored_rows.jsonl"))
    if not scored:
        return {}
    rows = {}
    for line in scored[0].read_text().splitlines():
        row = json.loads(line)
        rows[(row["prompt_id"], row.get("seed", row.get("seed_requested", 0)))] = row
    return rows


def metrics(row: dict) -> dict:
    return {"score": row["score"], "crit": row["critical_error_count"],
            "raw": row["raw_score_before_penalty_and_caps"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--judge", choices=sorted(JUDGES), default="strong")
    args = parser.parse_args()
    ref = load(args.reference, args.judge)
    if not ref:
        raise SystemExit(f"{args.reference}: not scored with {args.judge}")
    print(f"reference {args.reference} ({args.judge}): score {statistics.mean(r['score'] for r in ref.values()):.2f}")
    for run in args.runs:
        rows = load(run, args.judge)
        keys = sorted(set(ref) & set(rows))
        if not keys:
            print(f"{run:32s} not scored")
            continue
        parts = []
        for name in ("score", "raw", "crit"):
            diffs = [metrics(rows[k])[name] - metrics(ref[k])[name] for k in keys]
            se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
            parts.append(f"{name} {statistics.mean(diffs):+.2f}±{se:.2f}")
        mean = statistics.mean(rows[k]["score"] for k in keys)
        print(f"{run:32s} n={len(keys):3d} score {mean:.2f} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
