#!/usr/bin/env python3
"""Choose the verify-then-typeset threshold tau from existing per-image scores (the repaired judge is deterministic,
so combining per-image scores of the native and typeset runs equals judging the routed run).

The threshold is chosen on the train split only and reported on all prompts and the held-out track.

  sim_verify_route.py --native gen/gemini --typeset gen/gemini_typeset --transcripts transcripts/gemini
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs import EVAL, PROMPTS, tag_for  # noqa: E402
from verify_route import lettered, load_transcripts  # noqa: E402

THRESHOLDS = [0.0, 0.5, 0.75, 0.9, 1.0, 1.01]  # 0.0: always native; 1.01: always typeset


def scores(run: str, judge: str, eval_root: Path) -> dict:
    path = eval_root / tag_for(run) / f"scored_{judge}" / "scored_rows.jsonl"
    return {(r["prompt_id"], int(r["seed"])): r["score"] for r in map(json.loads, path.read_text().splitlines()) if r}


def macro(values: dict, keep: set[str]) -> float:
    by_prompt: dict[str, list[float]] = {}
    for (pid, _), v in values.items():
        if pid in keep:
            by_prompt.setdefault(pid, []).append(v)
    return statistics.mean(statistics.mean(v) for v in by_prompt.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", required=True)
    parser.add_argument("--typeset", required=True)
    parser.add_argument("--transcripts", required=True)
    parser.add_argument("--judge", default="fix_qwen3_vl_32b", help="scored_<judge> subdirectory of evaluate.py score")
    parser.add_argument("--prompts", default=str(PROMPTS))
    parser.add_argument("--heldout", default="data/prompts_heldout_96.jsonl")
    parser.add_argument("--eval-root", default=str(EVAL))
    args = parser.parse_args()
    eval_root = Path(args.eval_root)
    prompts = {p["id"]: p for p in map(json.loads, Path(args.prompts).read_text().splitlines())}
    heldout = {json.loads(l)["id"] for l in Path(args.heldout).read_text().splitlines()}
    train = {p for p, r in prompts.items() if r.get("split") == "train"}
    native, typeset = scores(args.native, args.judge, eval_root), scores(args.typeset, args.judge, eval_root)
    transcripts = load_transcripts(args.transcripts)
    print(f"native {args.native}: all {macro(native, set(prompts)):.2f}  train {macro(native, train):.2f}  "
          f"held-out {macro(native, heldout):.2f}")
    best = None
    for t in THRESHOLDS:
        routed, typeset_share = {}, []
        for key, value in native.items():
            labels = prompts[key[0]].get("required_labels") or []
            use_typeset = bool(labels) and key in typeset and lettered(transcripts.get(key, []), labels) < t
            routed[key] = typeset[key] if use_typeset else value
            if labels:
                typeset_share.append(use_typeset)
        row = (macro(routed, train), macro(routed, set(prompts)), macro(routed, heldout))
        print(f"threshold {t:4.2f}: typeset {statistics.mean(typeset_share):5.1%}  train {row[0]:.2f}  "
              f"all {row[1]:.2f}  held-out {row[2]:.2f}")
        if best is None or row[0] > best[1][0]:
            best = (t, row)
    print(f"chosen on train: threshold {best[0]} -> all {best[1][1]:.2f}, held-out {best[1][2]:.2f}")


if __name__ == "__main__":
    main()
