"""Repair-before-fallback fix for the StructScore VLM-judge protocol (run_vlm_judge.py).

The protocol validates every judge response strictly and, after five rejected attempts, falls back to a compact
prompt that records only the four gates and scores everything else as zero/absent. The rejections are mostly
cosmetic (e.g. the one-sentence summary v longer than 240 characters, repeated on every retry), so ~30-45% of
images end with a zero score unrelated to the image. The validator already implements conservative repairs
(truncate v, cap/deduplicate t, e and x, drop invalid categories), but the protocol never enables them.

patch(judge_module): attempts 1-4 stay strict (identical annotations whenever the original protocol succeeded
without the fallback); the fifth full attempt accepts the validator's own repairs; the compact fallback only runs if
even the repaired response is invalid.
"""

from __future__ import annotations

REPAIR_ATTEMPT = 4  # zero-based index of the last full-contract attempt before the compact fallback


def patch(judge_module) -> None:
    state = {"attempts": 0}  # full or compact judge calls since the last blind observation
    observe, evaluate, validate = judge_module.Judge.observe, judge_module.Judge.evaluate, judge_module.validate_response

    def observe_and_reset(self, image):
        state["attempts"] = 0
        return observe(self, image)

    def evaluate_and_count(self, image, contract):
        state["attempts"] += 1
        return evaluate(self, image, contract)

    def validate_response(value, prompt, *, allow_repairs=False):
        return validate(value, prompt, allow_repairs=allow_repairs or state["attempts"] > REPAIR_ATTEMPT)

    judge_module.Judge.observe = observe_and_reset
    judge_module.Judge.evaluate = evaluate_and_count
    judge_module.validate_response = validate_response
