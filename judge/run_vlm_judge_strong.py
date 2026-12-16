#!/usr/bin/env python3
"""Second, stronger diagnostic judge: the reference StructScore VLM-judge protocol
(identical prompts, parsing, compact fallback and scoring inputs) with the judge
model swapped from Qwen2.5-VL-7B to Qwen3-VL-32B-Instruct.

Takes the same arguments as run_vlm_judge.py; the judge weights default to the pinned
Qwen3-VL-32B-Instruct snapshot (override with --model-dir).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

import run_vlm_judge as judge_module  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402

STRONG = ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb")
judge_module.JUDGE_ID, judge_module.JUDGE_REVISION = STRONG  # read by run_vlm_judge.prepare at run time
judge_module.Qwen2_5_VLForConditionalGeneration = AutoModelForImageTextToText

if __name__ == "__main__":
    raise SystemExit(judge_module.main())
