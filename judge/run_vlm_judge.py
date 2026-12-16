#!/usr/bin/env python3
"""Run the automated VLM contract audit (StructScore judge, reference protocol) on generated images.

Inputs: a judge bundle (prepare_vlm_judge_inputs.py output, as a directory or tar). Output: one tar per shard with
vlm_annotations.jsonl / judge_failures.jsonl / SUMMARY.json, consumed by prepare_vlm_diagnostic_scoring.py and
score_benchmark.py. The judge model defaults to the pinned Qwen2.5-VL-7B-Instruct snapshot.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from typing import Any


sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common import download, fetch_model, read_jsonl, safe_extract, archive_tree, write_jsonl_atomic
from vlm_judge_protocol import (
    expand_compact_response,
    extract_json,
    sanitize_blind_observation,
)


GATE_NAMES = (
    "real_engineered_object",
    "object_is_primary",
    "hidden_structure_exposed",
    "physical_relationships_visible",
)
LIKERT_NAMES = (
    "object_identity",
    "cutaway_clarity",
    "technical_plausibility",
    "layout_legibility",
)
ERROR_CATEGORIES = {
    "object_identity",
    "cutaway_failure",
    "missing_component",
    "topology",
    "functional_path",
    "label_text",
    "callout_grounding",
    "engineering_plausibility",
    "layout",
    "plate_completeness",
    "forbidden_content",
    "artifact_integrity",
}
CALLOUT_CODES = {3: "correct", 2: "ambiguous", 1: "incorrect", 0: "missing"}
CALLOUT_VALUES = set(CALLOUT_CODES.values())
JUDGE_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
JUDGE_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="local judge checkpoint (default: download JUDGE_ID@JUDGE_REVISION)")
    parser.add_argument("--input-archive", required=True,
                        help="judge bundle from prepare_vlm_judge_inputs.py (directory or .tar)")
    parser.add_argument("--result-path", required=True,
                        help="output tar path; may contain {shard_index} and {shard_count}")
    parser.add_argument("--work-root", type=Path, default=Path("work/vlm_judge"))
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--partition-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    return parser.parse_args()


def prepare_inputs(args: argparse.Namespace) -> Path:
    """The judge bundle as a directory (an archive is extracted once into the work root)."""
    if Path(args.input_archive).is_dir():
        return Path(args.input_archive)
    args.work_root.mkdir(parents=True, exist_ok=True)
    inputs_root = args.work_root / "inputs"
    with (args.work_root / ".inputs.prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = inputs_root / ".complete"
        if not marker.is_file():
            archive = args.work_root / "inputs.tar"
            if not archive.is_file():
                download(args.input_archive, archive)
            safe_extract(archive, inputs_root)
            marker.touch()
    return inputs_root


def prepare(args: argparse.Namespace) -> tuple[Path, Path]:
    model_root = Path(args.model_dir) if args.model_dir else Path(fetch_model(JUDGE_ID, JUDGE_REVISION))
    return model_root, prepare_inputs(args)


def derive_shard(args: argparse.Namespace) -> None:
    explicit = args.shard_index is not None or args.shard_count is not None
    if explicit:
        if args.shard_index is None or args.shard_count is None:
            raise ValueError("--shard-index and --shard-count must be set together")
        if args.partition_index != 0 or args.partition_count != 1:
            raise ValueError("explicit shards cannot be combined with partitions")
        return
    if args.partition_count < 1 or not 0 <= args.partition_index < args.partition_count:
        raise ValueError("invalid partition selection")
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("LOCAL_WORLD_SIZE", "1")))
    if world < 1 or not 0 <= rank < world:
        raise ValueError("invalid torchrun rank selection")
    args.shard_index = args.partition_index * world + rank
    args.shard_count = args.partition_count * world


def numbered(items: list[str]) -> str:
    return "\n".join(f"{index}. {item}" for index, item in enumerate(items)) or "(none)"


def indexed_placeholders(items: list[str], placeholder: str) -> dict[str, str]:
    return {str(index): placeholder for index, _ in enumerate(items)}


def judge_prompt(record: dict[str, Any], blind_observation: str) -> str:
    prompt = record["prompt"]
    components = prompt.get("required_components", [])
    relations = prompt.get("required_relations", [])
    paths = prompt.get("functional_paths", [])
    labels = prompt.get("required_labels", [])
    plates = prompt.get("plate_requirements", [])
    forbidden = prompt.get("forbidden", [])
    template = {
        "v": "WRITE_ONE_SENTENCE_DESCRIBING_ONLY_WHAT_IS_VISIBLE",
        "g": {name: "yes_or_no" for name in GATE_NAMES},
        "l": {name: "integer_0_to_4" for name in LIKERT_NAMES},
        "c": [],
        "r": [],
        "p": [],
        "a": indexed_placeholders(labels, "correct_ambiguous_incorrect_or_missing"),
        "q": [],
        "f": [],
        "t": [],
        "e": [],
        "x": [],
    }
    return f"""You are auditing one generated engineering illustration against a fixed contract.
Judge only clearly visible pixel evidence. Do not mark an item present merely because the contract requests it. Be conservative about tiny or illegible text and mechanically impossible relationships.

REQUESTED IMAGE:
{prompt['generation_prompt']}

BLIND PIXEL OBSERVATION (written before the requested image was revealed):
{blind_observation}

Use the blind observation to guard against request-text leakage. If it identifies
a different object or says a feature is unclear, do not invent the requested
object or feature. The image remains authoritative when directly visible.

COMPONENTS c (return the numeric indices that are clearly present; [] if none):
{numbered(components)}

RELATIONS r (return the numeric indices that are clearly correct; [] if none):
{numbered(relations)}

FUNCTIONAL PATHS p (return the numeric indices that are clearly correct; [] if none):
{numbered(paths)}

REQUIRED LABELS a (for each numeric key return "correct", "ambiguous", "incorrect", or "missing"; correct means readable text with a leader grounded on the right part):
{numbered(labels)}

PLATE REQUIREMENTS q (return the numeric indices that are clearly present; [] if none):
{numbered(plates)}

FORBIDDEN CONTENT f (return only the numeric indices visibly present; [] if none):
{numbered(forbidden)}

Every index array must contain unique integers from its numbered list. The callout object a must contain exactly the numeric keys shown in the template. Empty item groups remain empty arrays or objects as shown.

Return exactly one compact JSON object and no markdown. Keep the entire response under 800 tokens. The v sentence must be under 240 characters. In t, return at most 12 distinct genuinely legible strings, each under 80 characters; never repeat text or transcribe long visual noise. In e, return at most 8 distinct categories. In x, return at most 6 distinct errors, each under 160 characters; combine related omissions rather than listing every part separately.
{{"v":"one sentence describing visible image evidence","g":{{four named gates, each "yes" or "no"}},"l":{{four named integer ratings from 0 to 4}},"c":[present component indices],"r":[correct relation indices],"p":[correct functional-path indices],"a":{{indexed decisions}},"q":[present plate-requirement indices],"f":[present forbidden-content indices],"t":[all legible label/callout strings actually visible],"e":[critical error categories],"x":[short concrete critical errors]}}
Allowed e values: {', '.join(sorted(ERROR_CATEGORIES))}.
The template contains deliberately INVALID placeholder strings. Replace every placeholder with an image-based judgment; copying any placeholder will fail validation. A cosmetic flaw is not a critical error.
Required exact-key template:
{json.dumps(template, ensure_ascii=False, separators=(',', ':'))}"""


def compact_judge_prompt(
    record: dict[str, Any], blind_observation: str, last_error: str
) -> str:
    prompt = record["prompt"]
    template = {
        "v": "ONE_SHORT_VISIBLE_EVIDENCE_SENTENCE",
        "g": {name: "yes_or_no" for name in GATE_NAMES},
    }
    return f"""Final compact audit retry. The prior response failed with: {last_error}
Judge only visible pixels and return one complete JSON object under 250 tokens.
The v value must be one concrete sentence between 12 and 180 characters.
This fallback records only the four global visibility gates. Likert ratings and
contract-specific component, relation, path, callout, plate, forbidden-content,
OCR, and error fields will be conservatively recorded as zero, absent, or
missing by the evaluator.

REQUESTED IMAGE:
{prompt['generation_prompt']}

SANITIZED BLIND OBSERVATION:
{blind_observation}

Replace every placeholder in this exact-key template. Do not add keys. Return no
markdown or trailing text:
{json.dumps(template, ensure_ascii=False, separators=(',', ':'))}"""


def format_repair_instruction(last_error: str) -> str:
    return f"""

FORMAT RETRY. The prior output failed with: {last_error}
Return a fresh, complete JSON object under 800 tokens. Do not repeat long strings, errors, labels, or categories. Do not include the previous response, markdown, or trailing prose."""


def exact_object(value: Any, keys: list[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    if set(value) != set(keys):
        raise ValueError(f"{name} must contain exactly keys {keys}")
    return value


def index_decisions(
    value: Any,
    length: int,
    name: str,
    *,
    allow_repairs: bool = False,
    repairs: list[str] | None = None,
) -> list[bool]:
    if not isinstance(value, list):
        if not allow_repairs:
            raise ValueError(f"{name} must be an array of numeric indices")
        assert repairs is not None
        repairs.append(f"{name}:non_array_replaced_with_empty")
        value = []
    indices: list[int] = []
    for item in value:
        if isinstance(item, str) and item.isdigit():
            item = int(item)
        if isinstance(item, bool) or not isinstance(item, int):
            if not allow_repairs:
                raise ValueError(f"{name} indices must be integers")
            assert repairs is not None
            repairs.append(f"{name}:non_integer_index_dropped")
            continue
        if not 0 <= item < length:
            if not allow_repairs:
                raise ValueError(f"{name} index {item} is outside [0,{length})")
            assert repairs is not None
            repairs.append(f"{name}:out_of_range_index_{item}_dropped")
            continue
        indices.append(item)
    if len(indices) != len(set(indices)):
        if not allow_repairs:
            raise ValueError(f"{name} indices must be unique")
        assert repairs is not None
        repairs.append(f"{name}:duplicate_indices_deduplicated")
        indices = list(dict.fromkeys(indices))
    selected = set(indices)
    return [index in selected for index in range(length)]


def gate_decision(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.casefold()
        if normalized in {"yes", "present", "true"}:
            return True
        if normalized in {"no", "absent", "false"}:
            return False
    raise ValueError(f"g.{name} must be yes or no")


def validate_response(
    value: dict[str, Any],
    prompt: dict[str, Any],
    *,
    allow_repairs: bool = False,
) -> dict[str, Any]:
    repairs: list[str] = []
    visual_summary = value.get("v")
    if (
        not isinstance(visual_summary, str)
        or len(visual_summary.strip()) < 12
        or "WRITE_ONE_SENTENCE" in visual_summary
    ):
        raise ValueError("v must be a concrete sentence describing visible evidence")
    visual_summary = visual_summary.strip()
    if len(visual_summary) > 240:
        if not allow_repairs:
            raise ValueError("v must be at most 240 characters")
        repairs.append("v:truncated_to_240_characters")
        visual_summary = visual_summary[:240].rstrip()
    if allow_repairs:
        gate_obj = value.get("g") if isinstance(value.get("g"), dict) else {}
        if not gate_obj:
            repairs.append("g:invalid_or_missing_object_replaced_with_defaults")
        gates = []
        for name in GATE_NAMES:
            try:
                gates.append(gate_decision(gate_obj.get(name), name))
            except ValueError:
                repairs.append(f"g.{name}:invalid_or_missing_replaced_with_no")
                gates.append(False)
        extra_gate_keys = sorted(set(gate_obj) - set(GATE_NAMES))
        if extra_gate_keys:
            repairs.append("g:extra_keys_dropped")
    else:
        gate_obj = exact_object(value.get("g"), list(GATE_NAMES), "g")
        gates = [gate_decision(gate_obj[name], name) for name in GATE_NAMES]
    if allow_repairs:
        likert_obj = value.get("l") if isinstance(value.get("l"), dict) else {}
        if not likert_obj:
            repairs.append("l:invalid_or_missing_object_replaced_with_defaults")
    else:
        likert_obj = exact_object(value.get("l"), list(LIKERT_NAMES), "l")
    likert = [
        likert_obj.get(name) if allow_repairs else likert_obj[name]
        for name in LIKERT_NAMES
    ]
    likert = [
        int(item) if isinstance(item, str) and item.isdigit() else item
        for item in likert
    ]
    if allow_repairs:
        normalized_likert = []
        for name, item in zip(LIKERT_NAMES, likert):
            if isinstance(item, int) and not isinstance(item, bool) and 0 <= item <= 4:
                normalized_likert.append(item)
            else:
                repairs.append(f"l.{name}:invalid_replaced_with_0")
                normalized_likert.append(0)
        likert = normalized_likert
    elif any(not isinstance(item, int) or isinstance(item, bool) or not 0 <= item <= 4 for item in likert):
        raise ValueError("l values must be integers in [0,4]")
    components = index_decisions(
        value.get("c"), len(prompt.get("required_components", [])), "c",
        allow_repairs=allow_repairs, repairs=repairs,
    )
    relations = index_decisions(
        value.get("r"), len(prompt.get("required_relations", [])), "r",
        allow_repairs=allow_repairs, repairs=repairs,
    )
    paths = index_decisions(
        value.get("p"), len(prompt.get("functional_paths", [])), "p",
        allow_repairs=allow_repairs, repairs=repairs,
    )
    plates = index_decisions(
        value.get("q"), len(prompt.get("plate_requirements", [])), "q",
        allow_repairs=allow_repairs, repairs=repairs,
    )
    forbidden = index_decisions(
        value.get("f"), len(prompt.get("forbidden", [])), "f",
        allow_repairs=allow_repairs, repairs=repairs,
    )
    callout_keys = [str(index) for index in range(len(prompt.get("required_labels", [])))]
    if allow_repairs:
        callout_obj = value.get("a") if isinstance(value.get("a"), dict) else {}
        if not callout_obj and callout_keys:
            repairs.append("a:invalid_or_missing_object_replaced_with_missing")
        callouts = []
        for key in callout_keys:
            item = callout_obj.get(key, "missing")
            if item not in CALLOUT_VALUES:
                repairs.append(f"a.{key}:invalid_or_missing_replaced_with_missing")
                item = "missing"
            elif key not in callout_obj:
                repairs.append(f"a.{key}:missing_replaced_with_missing")
            callouts.append(item)
        if set(callout_obj) - set(callout_keys):
            repairs.append("a:extra_keys_dropped")
    else:
        callout_obj = exact_object(value.get("a"), callout_keys, "a")
        callouts = [callout_obj[key] for key in callout_keys]
        if any(item not in CALLOUT_VALUES for item in callouts):
            raise ValueError(f"a values must be one of {sorted(CALLOUT_VALUES)}")
    labels = value.get("t")
    if not isinstance(labels, list) or any(not isinstance(item, str) for item in labels):
        if not allow_repairs:
            raise ValueError("t must be a string list")
        repairs.append("t:invalid_replaced_with_filtered_string_list")
        labels = [item for item in labels if isinstance(item, str)] if isinstance(labels, list) else []
    labels = [item.strip() for item in labels if item.strip()]
    labels_valid = (
        len(labels) <= 12
        and all(len(item) <= 80 for item in labels)
        and len(labels) == len(set(labels))
    )
    if not labels_valid:
        if not allow_repairs:
            raise ValueError("t must contain at most 12 unique strings of at most 80 characters")
        repairs.append("t:deduplicated_truncated_and_capped")
        labels = list(dict.fromkeys(item[:80].rstrip() for item in labels))[:12]
    categories = value.get("e")
    if (
        not isinstance(categories, list)
        or any(not isinstance(item, str) or item not in ERROR_CATEGORIES for item in categories)
    ):
        if not allow_repairs:
            raise ValueError("e contains invalid critical-error categories")
        repairs.append("e:invalid_categories_dropped")
        categories = (
            [item for item in categories if isinstance(item, str) and item in ERROR_CATEGORIES]
            if isinstance(categories, list)
            else []
        )
    if len(categories) > 8 or len(categories) != len(set(categories)):
        if not allow_repairs:
            raise ValueError("e must contain at most 8 unique categories")
        repairs.append("e:deduplicated_and_capped")
        categories = list(dict.fromkeys(categories))[:8]
    errors = value.get("x")
    if not isinstance(errors, list) or any(not isinstance(item, str) for item in errors):
        if not allow_repairs:
            raise ValueError("x must be a string list")
        repairs.append("x:invalid_replaced_with_filtered_string_list")
        errors = [item for item in errors if isinstance(item, str)] if isinstance(errors, list) else []
    errors = [item.strip() for item in errors if item.strip()]
    errors_valid = (
        len(errors) <= 6
        and all(len(item) <= 160 for item in errors)
        and len(errors) == len(set(errors))
    )
    if not errors_valid:
        if not allow_repairs:
            raise ValueError("x must contain at most 6 unique strings of at most 160 characters")
        repairs.append("x:deduplicated_truncated_and_capped")
        errors = list(dict.fromkeys(item[:160].rstrip() for item in errors))[:6]
    return {
        "visual_summary": visual_summary,
        "gates": dict(zip(GATE_NAMES, gates)),
        "likert": dict(zip(LIKERT_NAMES, likert)),
        "component_presence": dict(zip(prompt.get("required_components", []), components)),
        "relation_correctness": dict(zip(prompt.get("required_relations", []), relations)),
        "functional_path_correctness": dict(zip(prompt.get("functional_paths", []), paths)),
        "recognized_labels": labels,
        "callout_grounding": dict(zip(prompt.get("required_labels", []), callouts)),
        "plate_requirement_presence": dict(zip(prompt.get("plate_requirements", []), plates)),
        "forbidden_presence": dict(zip(prompt.get("forbidden", []), forbidden)),
        "critical_error_categories": sorted(set(categories)),
        "critical_errors": errors,
        "parser_repairs": repairs,
    }


class Judge:
    def __init__(self, model_root: Path, max_new_tokens: int) -> None:
        self.processor = AutoProcessor.from_pretrained(model_root, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_root,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).cuda().eval()
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def respond(
        self,
        image: Image.Image,
        instruction: str,
        max_new_tokens: int | None = None,
    ) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": instruction},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        ).to("cuda")
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        trimmed = generated[:, inputs.input_ids.shape[1] :]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    def observe(self, image: Image.Image) -> str:
        response = self.respond(
            image,
            """Perform a blinded visual inventory of this image. You have not been told what image was requested. Describe only visible pixel evidence in 3-6 concise sentences and under 100 words: the dominant object (or say unclear), whether it is a recognizable real engineered object, any genuinely exposed interior/cutaway/cross-sectional structure, the overall layout, and only short text you can actually read. Never repeat or transcribe long visual noise. Do not infer an identity, label, or component from generic shapes. Explicitly state uncertainty. Do not use JSON.""",
            max_new_tokens=256,
        )
        return sanitize_blind_observation(response)

    def evaluate(self, image: Image.Image, contract: str) -> str:
        return self.respond(image, contract)


def safe_model_id(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value).strip("_")


def main() -> int:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    visible = [item for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item]
    if len(visible) > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible[local_rank]
    elif not visible:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)
    derive_shard(args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(0)
    model_root, inputs_root = prepare(args)
    records = sorted(read_jsonl(inputs_root / "JUDGE_INPUTS.jsonl"), key=lambda row: str(row["run_id"]))
    selected = [
        row
        for position, row in enumerate(records)
        if position % args.shard_count == args.shard_index
    ]
    if args.limit is not None:
        selected = selected[: args.limit]
    output_root = args.work_root / f"outputs_shard_{args.shard_index:03d}"
    output_root.mkdir(parents=True, exist_ok=True)
    result_archive = args.result_path.format(
        shard_index=args.shard_index, shard_count=args.shard_count
    )
    if not selected:
        summary = {
            "schema_version": "draw2explain_vlm_judge_shard_v1",
            "judge_model": JUDGE_ID,
            "judge_revision": JUDGE_REVISION,
            "diagnostic_only": True,
            "selected": 0,
            "annotations": 0,
            "failures": 0,
            "complete": True,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "result_archive": result_archive,
            "completed_at": utc_now(),
        }
        (output_root / "SUMMARY.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        archive_tree(output_root, result_archive)
        print(json.dumps(summary, sort_keys=True), flush=True)
        return 0
    judge = Judge(model_root, args.max_new_tokens)
    annotations: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    annotation_path = output_root / "vlm_annotations.jsonl"
    failure_path = output_root / "judge_failures.jsonl"
    for index, record in enumerate(selected, 1):
        started = time.monotonic()
        image_path = inputs_root / str(record["image_path"])
        image = Image.open(image_path).convert("RGB")
        blind_started = time.monotonic()
        blind_observation = judge.observe(image)
        blind_latency = round(time.monotonic() - blind_started, 3)
        response_text = ""
        last_error = ""
        parsed = None
        direct_compact_retry = bool(
            record.get("retry_of_annotation_quality")
            or record.get("retry_of_failure")
        )
        attempt_count = 3 if direct_compact_retry else 6
        for attempt in range(attempt_count):
            try:
                use_compact = direct_compact_retry or attempt == 5
                if use_compact:
                    contract = compact_judge_prompt(
                        record, blind_observation, last_error
                    )
                else:
                    contract = judge_prompt(record, blind_observation)
                if attempt and not use_compact:
                    contract += format_repair_instruction(last_error)
                response_text = judge.evaluate(image, contract)
                value = extract_json(response_text)
                compact_g_defaulted = bool(use_compact and "g" not in value)
                compact_extra_keys_ignored = bool(
                    use_compact and set(value) - {"v", "g"}
                )
                compact_summary_truncated = bool(
                    use_compact
                    and isinstance(value.get("v"), str)
                    and len(value["v"].strip()) > 240
                )
                if use_compact:
                    value = expand_compact_response(value, record["prompt"])
                parsed = validate_response(
                    value,
                    record["prompt"],
                    allow_repairs=False,
                )
                if attempt:
                    parsed["parser_repairs"].append(
                        f"generation:format_retry_{attempt}"
                    )
                if use_compact:
                    parsed["parser_repairs"].append(
                        "generation:compact_fallback_attempt"
                    )
                if direct_compact_retry:
                    parsed["parser_repairs"].append(
                        "generation:direct_compact_retry"
                    )
                if compact_summary_truncated:
                    parsed["parser_repairs"].append(
                        "generation:compact_summary_truncated"
                    )
                if compact_extra_keys_ignored:
                    parsed["parser_repairs"].append(
                        "generation:compact_extra_keys_ignored"
                    )
                if compact_g_defaulted:
                    parsed["parser_repairs"].append(
                        "generation:compact_missing_g_defaulted_to_no"
                    )
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
        image.close()
        elapsed = round(time.monotonic() - started, 3)
        if parsed is None:
            failures.append(
                {
                    "run_id": record["run_id"],
                    "benchmark_id": record["benchmark_id"],
                    "prompt_id": record["prompt_id"],
                    "seed": record["seed"],
                    "error": last_error,
                    "raw_response": response_text,
                    "blind_observation": blind_observation,
                    "blind_latency_seconds": blind_latency,
                    "judge_latency_seconds": elapsed,
                }
            )
            write_jsonl_atomic(failure_path, failures)
            print(f"JUDGE_FAILED {index}/{len(selected)} {record['run_id']} {last_error}", flush=True)
            continue
        annotation = {
            "annotation_schema_version": "draw2explain_annotation_v1",
            "annotation_status": "complete",
            "run_id": f"{safe_model_id(record['model_id'])}__{record['prompt_id']}__seed_{record['seed']}",
            "source_run_id": record["run_id"],
            "prompt_id": record["prompt_id"],
            "prompt_record_sha256": record["prompt_record_sha256"],
            "model": record["model_id"],
            "benchmark_id": record["benchmark_id"],
            "seed": record["seed"],
            "image_path": str(image_path),
            "image_sha256": record["image_sha256"],
            "annotator_id": JUDGE_ID,
            "annotator_type": "automated_vlm_diagnostic",
            "blinding_confirmed": False,
            **parsed,
            "latency_seconds": record.get("latency_seconds"),
            "cost_usd": record.get("cost_usd"),
            "notes": "Automated Qwen2.5-VL diagnostic; not an official human annotation.",
            "judge": {
                "model_id": JUDGE_ID,
                "revision": JUDGE_REVISION,
                "do_sample": False,
                "max_new_tokens": args.max_new_tokens,
                "latency_seconds": elapsed,
                "blind_observation": blind_observation,
                "blind_latency_seconds": blind_latency,
                "raw_response": response_text,
            },
        }
        annotations.append(annotation)
        write_jsonl_atomic(annotation_path, annotations)
        print(f"JUDGED {index}/{len(selected)} {record['run_id']} {elapsed:.2f}s", flush=True)
        if index % args.checkpoint_every == 0:
            archive_tree(output_root, result_archive)

    summary = {
        "schema_version": "draw2explain_vlm_judge_shard_v1",
        "judge_model": JUDGE_ID,
        "judge_revision": JUDGE_REVISION,
        "diagnostic_only": True,
        "selected": len(selected),
        "annotations": len(annotations),
        "failures": len(failures),
        "complete": len(annotations) == len(selected) and not failures,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "result_archive": result_archive,
        "completed_at": utc_now(),
    }
    (output_root / "SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    archive_tree(output_root, result_archive)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
