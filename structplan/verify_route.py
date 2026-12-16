#!/usr/bin/env python3
"""Verify-then-typeset routing: keep the generator's own plate when it already letters the requested labels.

For each label-specified prompt, the native plate's transcribed text (transcribe_run.py, Qwen3-VL-8B, disjoint
from the judge) is checked against the requested labels; if at least --min-recall (tau) of them appear exactly once
(case/punctuation-normalized) the native plate is kept, otherwise the typeset plate is used. Prompts without requested
labels always keep the native plate. Both runs must be collected locally (benchmark/evaluate.py collect).

  verify_route.py --native gen/gemini --typeset gen/gemini_typeset \
      --transcripts transcripts/gemini --out gen/gemini_verified --seeds 0,1,2 --min-recall 0.75
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs import EVAL, PROMPTS, RunWriter, manifest  # noqa: E402


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^0-9A-Z一-鿿]+", " ", text.upper()).split())


def load_transcripts(directory: str) -> dict[tuple[str, int], list[str]]:
    out = {}
    for path in Path(directory).rglob("*.jsonl"):
        for row in map(json.loads, path.read_text().splitlines()):
            out[(row["prompt_id"], int(row["seed"]))] = [item["text"] for item in row["items"]]
    return out


def lettered(texts: list[str], labels: list[str]) -> float:
    """Fraction of requested labels that appear exactly once among the transcribed text items."""
    counts = collections.Counter(norm(t) for t in texts)
    return sum(counts[norm(label)] == 1 for label in labels) / len(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", required=True)
    parser.add_argument("--typeset", required=True, help="run whose label-specified plates are typeset")
    parser.add_argument("--transcripts", required=True, help="directory written by transcribe_run.py")
    parser.add_argument("--out", help="write the routed run here (omit to only print pass rates)")
    parser.add_argument("--min-recall", type=float, default=1.0)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--prompts", default=str(PROMPTS))
    parser.add_argument("--eval-root", default=str(EVAL), help="evaluate.py local root of collected runs")
    parser.add_argument("--work", default=str(EVAL / "_select"))
    args = parser.parse_args()
    seeds = {int(s) for s in args.seeds.split(",")}
    prompts = {p["id"]: p for p in map(json.loads, Path(args.prompts).read_text().splitlines()) if p}
    native = manifest(args.native, Path(args.eval_root))
    typeset = manifest(args.typeset, Path(args.eval_root))
    transcripts = load_transcripts(args.transcripts)
    writer = RunWriter(args.out, Path(args.work)) if args.out else None
    counts = collections.Counter()
    for key in sorted(native):
        if key[1] not in seeds:
            continue
        labels = prompts[key[0]].get("required_labels") or []
        keep = not labels or lettered(transcripts.get(key, []), labels) >= args.min_recall
        source = "native" if keep or key not in typeset else "typeset"
        counts[(source, "labelled" if labels else "free")] += 1
        if writer:
            row, image = (native if source == "native" else typeset)[key]
            writer.add(row, image.read_bytes(), key[1], {"route": source})
    if writer:
        writer.close()
    print(dict(counts))


if __name__ == "__main__":
    main()
