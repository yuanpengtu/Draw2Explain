#!/usr/bin/env python3
"""Repaired judge protocol: strong judge (Qwen3-VL-32B, run_vlm_judge_strong.py) with the repair-before-fallback
fix (judge_fix.py)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

import judge_fix  # noqa: E402
import run_vlm_judge_strong as strong  # noqa: E402

judge_fix.patch(strong.judge_module)

if __name__ == "__main__":
    raise SystemExit(strong.judge_module.main())
