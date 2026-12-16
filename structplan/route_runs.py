#!/usr/bin/env python3
"""Label-routed StructPlan: plates whose request specifies exact label texts come from the typeset run (text-free
generation + localized, exactly typeset callouts, annotate_plate.py); all other plates come from the
plan-conditioned run, where the generator draws its own callouts. Both inputs must be collected locally.

  route_runs.py --typeset gen/typeset --drawn gen/planned --out gen/routed --seeds 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runs import EVAL, PROMPTS, RunWriter, manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--typeset", required=True)
    parser.add_argument("--drawn", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--prompts", default=str(PROMPTS))
    parser.add_argument("--eval-root", default=str(EVAL), help="evaluate.py local root of collected runs")
    parser.add_argument("--work", default=str(EVAL / "_select"))
    args = parser.parse_args()
    seeds = {int(s) for s in args.seeds.split(",")}
    labelled = {p["id"] for p in map(json.loads, Path(args.prompts).read_text().splitlines())
                if p and p.get("required_labels")}
    typeset = manifest(args.typeset, Path(args.eval_root))
    drawn = manifest(args.drawn, Path(args.eval_root))
    writer = RunWriter(args.out, Path(args.work))
    counts = {"typeset": 0, "drawn": 0}
    for key in sorted(drawn):
        if key[1] not in seeds:
            continue
        source = "typeset" if key[0] in labelled else "drawn"
        row, image = (typeset if source == "typeset" else drawn)[key]
        writer.add(row, image.read_bytes(), key[1], {"route": source})
        counts[source] += 1
    writer.close()
    print(counts)


if __name__ == "__main__":
    main()
