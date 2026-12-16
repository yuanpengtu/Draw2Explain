#!/usr/bin/env python3
"""Repaired reference judge: the Qwen2.5-VL-7B protocol (unchanged otherwise) with the repair-before-fallback fix
(judge_fix.py). Takes the same arguments as run_vlm_judge.py."""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

import run_vlm_judge as judge_module  # noqa: E402
import judge_fix  # noqa: E402

judge_fix.patch(judge_module)

if __name__ == "__main__":
    raise SystemExit(judge_module.main())
