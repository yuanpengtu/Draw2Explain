#!/usr/bin/env python3
"""Repaired third judge: Qwen3.8-27B (run_vlm_judge_q38.py) with the repair-before-fallback fix (judge_fix.py)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

import judge_fix  # noqa: E402
import run_vlm_judge_q38 as q38  # noqa: E402

judge_fix.patch(q38.judge_module)

if __name__ == "__main__":
    raise SystemExit(q38.judge_module.main())
