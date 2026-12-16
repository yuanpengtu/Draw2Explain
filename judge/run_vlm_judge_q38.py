#!/usr/bin/env python3
"""Third diagnostic judge: the reference StructScore VLM-judge protocol (identical prompts, parsing and
scoring inputs) with the judge model swapped to Qwen3.8-27B, thinking disabled.

Disjoint from both other judges (Qwen2.5-VL-7B, Qwen3-VL-32B); used as a robustness check.
Takes the same arguments as run_vlm_judge.py. Qwen3.8 models benefit from the flash-linear-attention kernels
(Gated DeltaNet); see requirements.txt.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

import torch  # noqa: E402
import run_vlm_judge as judge_module  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402

Q38 = ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
judge_module.JUDGE_ID, judge_module.JUDGE_REVISION = Q38  # read by run_vlm_judge.prepare at run time
judge_module.Qwen2_5_VLForConditionalGeneration = AutoModelForImageTextToText


@torch.inference_mode()
def respond(self, image, instruction: str, max_new_tokens: int | None = None) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
    text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
    inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt").to("cuda")
    generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens or self.max_new_tokens,
                                    do_sample=False, use_cache=True)
    trimmed = generated[:, inputs.input_ids.shape[1]:]
    return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


judge_module.Judge.respond = respond

if __name__ == "__main__":
    raise SystemExit(judge_module.main())
