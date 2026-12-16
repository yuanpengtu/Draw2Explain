#!/usr/bin/env python3
"""StructScore: score (VLM-judge or human consensus) annotations for the Draw2Explain generation benchmark.

Ten contract dimensions (WEIGHTS, sum 100) with semantic gates, dimension floors and engineering-error caps
(score_annotation), prompt-macro means with prompt-bootstrap intervals (summarize_model) and paired comparisons
(paired_bootstrap). Image checks use ffprobe/ffmpeg (pass --skip-image-check to disable).

The optional human-protocol checks (--agreement-report, --blinding-binding, --official) additionally need the
annotation-agreement / blinding tools of the human study, which are not part of this code release.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import json
import math
import random
import re
import statistics
import subprocess
import tempfile
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


ROOT = Path.cwd()  # relative artifact and image paths are resolved against the working directory


def _optional_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


SCORER_IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
AGREEMENT_IMPLEMENTATION_PATH = Path(__file__).resolve().with_name(
    "measure_annotation_agreement.py"
)
AGREEMENT_IMPLEMENTATION_SHA256 = _optional_sha256(AGREEMENT_IMPLEMENTATION_PATH)
BLINDING_IMPLEMENTATION_PATH = Path(__file__).resolve().with_name(
    "make_blinded_review_package.py"
)
BLINDING_IMPLEMENTATION_SHA256 = _optional_sha256(BLINDING_IMPLEMENTATION_PATH)
UNBLINDING_IMPLEMENTATION_PATH = Path(__file__).resolve().with_name(
    "unblind_annotations.py"
)
UNBLINDING_IMPLEMENTATION_SHA256 = _optional_sha256(UNBLINDING_IMPLEMENTATION_PATH)
DEFAULT_PROMPTS = ROOT / "data" / "prompts_official_312.jsonl"
DEFAULT_ANNOTATIONS = ROOT / "annotations" / "annotations.jsonl"
DEFAULT_JSON = ROOT / "results" / "summary.json"
DEFAULT_MARKDOWN = ROOT / "results" / "summary.md"
DEFAULT_SCORED = ROOT / "results" / "scored_samples.jsonl"
OFFICIAL_SEEDS = {"0", "1", "2"}

WEIGHTS = {
    "object_identity": 8,
    "cutaway_clarity": 14,
    "component_recall": 15,
    "relation_accuracy": 18,
    "functional_path_accuracy": 10,
    "label_fidelity": 8,
    "callout_grounding": 8,
    "technical_plausibility": 10,
    "layout_legibility": 4,
    "plate_completeness": 5,
}

# A weighted arithmetic mean alone can overrate a polished plate whose core
# mechanism is wrong.  These floors turn the two semantic quality boundaries
# into conjunctive requirements: an output cannot compensate for missing
# components or incorrect topology with typography and layout points.
LEVEL3_DIMENSION_FLOORS = {
    "object_identity": 0.50,
    "cutaway_clarity": 0.50,
    "component_recall": 0.50,
    "relation_accuracy": 0.50,
    "technical_plausibility": 0.50,
}
LEVEL4_DIMENSION_FLOORS = {
    "object_identity": 0.75,
    "cutaway_clarity": 0.75,
    "component_recall": 0.75,
    "relation_accuracy": 0.67,
    "functional_path_accuracy": 0.50,
    "label_fidelity": 0.50,
    "callout_grounding": 0.50,
    "technical_plausibility": 0.75,
    "layout_legibility": 0.50,
}
LEVEL5_DIMENSION_FLOORS = {
    "object_identity": 0.75,
    "cutaway_clarity": 0.75,
    "component_recall": 0.90,
    "relation_accuracy": 0.85,
    "functional_path_accuracy": 0.80,
    "label_fidelity": 0.75,
    "callout_grounding": 0.75,
    "technical_plausibility": 0.75,
    "layout_legibility": 0.75,
    "plate_completeness": 0.80,
}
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
CRITICAL_ERROR_CATEGORIES = {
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

# Fingerprints are over parsed rows serialized with sorted JSON keys. This
# freezes the actual generation text and contracts while allowing the official
# manifest to be copied to a different path without invalidating it.
OFFICIAL_SUITE_FINGERPRINTS = {
    "a5fa774bfc3270bcc6d75ca14c98a8fe58a3d074bb4b86441435d33d68d75030": {
        "name": "draw2explain_bench_v2_full_312",
        "benchmark_version": "v2",
        "cases": 312,
        "reference_cases": 300,
        "canonical_stress_cases": 12,
    },
    "cd2e4436c3ee9a374e548b556876a8f83b57e66e5f48b63284e4b417fb6376f4": {
        "name": "draw2explain_bench_v2_heldout_96",
        "benchmark_version": "v2",
        "cases": 96,
        "reference_cases": 84,
        "canonical_stress_cases": 12,
    },
}

OFFICIAL_MIN_GATE_EXACT_AGREEMENT = 0.80
OFFICIAL_MIN_ATOMIC_EXACT_AGREEMENT = 0.75
OFFICIAL_MIN_LIKERT_QWK = 0.60
ALLOWED_OUTPUT_IMAGE_CODECS = {"mjpeg", "png", "webp"}

# The 300 reference cases and the 12 canonical stress cases were authored with
# two closely related taxonomies.  Reporting them as twenty separate domains
# would give one-case aliases the same macro weight as broad domains with many
# cases.  Keep the source labels in scored rows for traceability, but use these
# common reporting groups for domain- and difficulty-macro statistics.
DOMAIN_REPORTING_ALIASES = {
    "aerospace_propulsion": "aerospace",
    "electrical_machines": "electrical_and_electronic",
    "fluid_machinery": "fluid_and_process_machinery",
    "office_and_consumer_devices": "office_and_consumer",
    # The sole legacy ``other_engineering`` case is a lighthouse section. Do
    # not let that one case receive the same domain-macro weight as a sampled
    # engineering domain.
    "other_engineering": "buildings_and_infrastructure",
    "power_generation": "power_and_energy",
    "scientific_and_medical_instruments": "scientific_and_medical",
    "transmissions_and_drivetrain": "industrial_mechanical",
    "transportation": "rail",
}

# Canonical task families are non-exclusive for the frozen legacy prompts: a
# geared wind-turbine cutaway can exercise both the wind and gearbox slices.
# Newer prompt suites may provide one explicit primary ``canonical_slice``;
# that declaration takes precedence and prevents incidental component words
# from changing the assigned family.
CANONICAL_SLICE_PATTERNS = {
    "aero_propulsion": re.compile(
        r"\b(turbofan|turbojet|turboprop|turboshaft|auxiliary power unit|"
        r"jet engine|gas turbine)\b",
        flags=re.IGNORECASE,
    ),
    "gearbox_or_transmission": re.compile(
        r"\b(gearbox|transmission|gear train|differential)\b",
        flags=re.IGNORECASE,
    ),
    "pump_or_fluid_machine": re.compile(
        r"\b(centrifugal pump|pump|impeller|compressor|valve)\b",
        flags=re.IGNORECASE,
    ),
    "printer_or_imaging_machine": re.compile(
        r"\b(printer|xerograph|toner|fuser)\b",
        flags=re.IGNORECASE,
    ),
    "wind_energy": re.compile(
        r"\b(wind turbine|windmill|nacelle)\b",
        flags=re.IGNORECASE,
    ),
}
CANONICAL_SLICE_MIN_FULL_PROMPTS = 10
CANONICAL_SLICE_MIN_HELDOUT_PROMPTS = 5
DIFFICULTY_REPORTING_ALIASES = {
    "simple": "brief",
    "strong": "standard",
    "ideal": "expert",
}


def first_present(*values: Any) -> Any:
    """Return the first value that is neither None nor an empty string."""
    for value in values:
        if value is not None and value != "":
            return value
    return None


def reporting_domain(value: Any) -> str:
    raw = str(value or "unspecified")
    return DOMAIN_REPORTING_ALIASES.get(raw, raw)


def reporting_difficulty(value: Any) -> str:
    raw = str(value or "unspecified")
    return DIFFICULTY_REPORTING_ALIASES.get(raw, raw)


def canonical_slices(prompt: dict[str, Any]) -> list[str]:
    """Return deterministic canonical task-family memberships for one prompt."""

    explicit = str(prompt.get("canonical_slice") or "").strip()
    if explicit:
        return [explicit]
    declared = prompt.get("canonical_slices")
    if isinstance(declared, list):
        values = sorted(
            {str(value).strip() for value in declared if str(value).strip()}
        )
        if values:
            return values
    text = " ".join(
        str(prompt.get(field) or "")
        for field in ("title", "generation_prompt")
    )
    return sorted(
        name
        for name, pattern in CANONICAL_SLICE_PATTERNS.items()
        if pattern.search(text)
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


def suite_fingerprint(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prompt_record_sha256(prompt: dict[str, Any]) -> str:
    """Bind a scored row to the exact prompt and scoring contract used.

    A prompt ID alone is not sufficient provenance: required components,
    relations, labels, forbidden conditions, or the generation text can change
    while retaining the same ID.  Persisting the canonical row digest lets
    downstream human-validation tooling reject scores produced against a
    different contract.
    """

    payload = json.dumps(
        prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=None)
def verified_image_metadata(path_value: str, minimum_side: int = 1) -> dict[str, Any]:
    path = Path(path_value)
    if not path.is_file():
        raise ValueError(f"output image does not exist: {path}")
    try:
        probe_command = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height",
            "-of",
            "json",
            str(path),
        ]
        for attempt in range(3):
            try:
                probe = subprocess.run(
                    probe_command,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                break
            except subprocess.CalledProcessError as exc:
                # A heavily parallel evaluation can transiently fail to launch
                # an installed ffprobe and surface shell-style status 127.
                # Retry only that launch failure; malformed media and every
                # other probe error remain fail-closed on the first attempt.
                if exc.returncode != 127 or attempt == 2:
                    raise
        streams = json.loads(probe.stdout).get("streams") or []
        if not streams:
            raise ValueError("no image stream")
        stream = streams[0]
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        image_format = str(stream.get("codec_name") or "").casefold()
        decode_command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ]
        for attempt in range(3):
            decode = subprocess.run(
                decode_command,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if decode.returncode != 127 or attempt == 2:
                break
        if decode.returncode != 0 or decode.stderr.strip():
            message = (
                decode.stderr.strip().splitlines()[-1]
                if decode.stderr.strip()
                else "nonzero exit"
            )
            raise ValueError(f"strict frame decode failed: {message}")
    except Exception as exc:
        raise ValueError(f"output is not a decodable image: {path}: {exc}") from exc
    if image_format not in ALLOWED_OUTPUT_IMAGE_CODECS:
        raise ValueError(
            f"unsupported output image format {image_format!r}: {path}"
        )
    if width <= 0 or height <= 0:
        raise ValueError(
            f"output is not a decodable image: {path}: invalid dimensions {width}x{height}"
        )
    if width < minimum_side or height < minimum_side:
        raise ValueError(
            f"output image is below the minimum {minimum_side}px side: "
            f"{path} ({width}x{height})"
        )
    return {"width": width, "height": height, "format": image_format}


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def normalize_label(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join("".join(character if character.isalnum() else " " for character in value).split())


def label_similarity(expected: str, recognized: str) -> float:
    """Score OCR-tolerant text while penalizing omitted component modifiers."""
    if expected == recognized:
        return 1.0
    character_similarity = difflib.SequenceMatcher(None, expected, recognized).ratio()
    expected_tokens = expected.split()
    recognized_tokens = recognized.split()
    token_pairs = []
    for expected_index, expected_token in enumerate(expected_tokens):
        for recognized_index, recognized_token in enumerate(recognized_tokens):
            similarity = difflib.SequenceMatcher(
                None, expected_token, recognized_token
            ).ratio()
            if similarity >= 0.6:
                token_pairs.append((similarity, expected_index, recognized_index))
    used_expected: set[int] = set()
    used_recognized: set[int] = set()
    token_quality = 0.0
    for similarity, expected_index, recognized_index in sorted(
        token_pairs, reverse=True
    ):
        if expected_index in used_expected or recognized_index in used_recognized:
            continue
        used_expected.add(expected_index)
        used_recognized.add(recognized_index)
        token_quality += similarity
    token_recall = token_quality / len(expected_tokens) if expected_tokens else 0.0
    token_precision = (
        token_quality / len(recognized_tokens) if recognized_tokens else 0.0
    )
    token_f1 = (
        2 * token_precision * token_recall / (token_precision + token_recall)
        if token_precision + token_recall
        else 0.0
    )
    return character_similarity * token_f1


def maximum_weight_label_matching(weights: list[list[float]]) -> float:
    """Return the exact maximum one-to-one matching weight.

    Label sets are small, but a greedy edge ordering can still undercount a
    result when one OCR string is the only plausible match for one expected
    label and also happens to be a slightly better match for another.  This is
    the rectangular Hungarian algorithm, applied to negated weights.  Zero
    weight edges act as unmatched padding, so only similarities admitted by
    ``label_fidelity`` contribute to the total.
    """

    if not weights or not weights[0]:
        return 0.0
    row_count = len(weights)
    column_count = len(weights[0])
    if any(len(row) != column_count for row in weights):
        raise ValueError("label matching weights must be rectangular")
    # The implementation below requires rows <= columns.  Transposition does
    # not change the value of a maximum-weight bipartite matching.
    if row_count > column_count:
        weights = [list(row) for row in zip(*weights)]
        row_count, column_count = column_count, row_count

    potentials_rows = [0.0] * (row_count + 1)
    potentials_columns = [0.0] * (column_count + 1)
    matched_row = [0] * (column_count + 1)
    predecessor = [0] * (column_count + 1)
    for row_index in range(1, row_count + 1):
        matched_row[0] = row_index
        column_0 = 0
        minimum_slack = [math.inf] * (column_count + 1)
        used = [False] * (column_count + 1)
        while True:
            used[column_0] = True
            current_row = matched_row[column_0]
            delta = math.inf
            next_column = 0
            for column_index in range(1, column_count + 1):
                if used[column_index]:
                    continue
                cost = -weights[current_row - 1][column_index - 1]
                reduced_cost = (
                    cost
                    - potentials_rows[current_row]
                    - potentials_columns[column_index]
                )
                if reduced_cost < minimum_slack[column_index]:
                    minimum_slack[column_index] = reduced_cost
                    predecessor[column_index] = column_0
                if minimum_slack[column_index] < delta:
                    delta = minimum_slack[column_index]
                    next_column = column_index
            for column_index in range(column_count + 1):
                if used[column_index]:
                    potentials_rows[matched_row[column_index]] += delta
                    potentials_columns[column_index] -= delta
                else:
                    minimum_slack[column_index] -= delta
            column_0 = next_column
            if matched_row[column_0] == 0:
                break
        while True:
            previous_column = predecessor[column_0]
            matched_row[column_0] = matched_row[previous_column]
            column_0 = previous_column
            if column_0 == 0:
                break

    return sum(
        weights[row_index - 1][column_index - 1]
        for column_index, row_index in enumerate(matched_row[1:], 1)
        if row_index
    )


def label_fidelity(expected: list[str], recognized: list[str]) -> dict[str, float | None]:
    expected_normalized = [normalize_label(value) for value in expected if normalize_label(value)]
    recognized_normalized = [normalize_label(value) for value in recognized if normalize_label(value)]
    if not expected_normalized:
        return {"precision": None, "recall": None, "f1": None}
    weights = [
        [
            similarity if similarity >= 0.5 else 0.0
            for recognized_value in recognized_normalized
            for similarity in [label_similarity(expected_value, recognized_value)]
        ]
        for expected_value in expected_normalized
    ]
    matched_quality = maximum_weight_label_matching(weights)
    recall = matched_quality / len(expected_normalized)
    precision = matched_quality / len(recognized_normalized) if recognized_normalized else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def required_coverage(required: list[str], observed: dict[str, Any]) -> float | None:
    if not required:
        return None
    return sum(1.0 for item in required if observed.get(item) is True) / len(required)


def callout_coverage(required: list[str], observed: dict[str, Any]) -> float | None:
    if not required:
        return None
    values = {"correct": 1.0, "ambiguous": 0.25, "incorrect": 0.0, "missing": 0.0}
    return sum(values.get(str(observed.get(item, "missing")).lower(), 0.0) for item in required) / len(required)


def checked_likert(annotation: dict[str, Any], name: str) -> float:
    raw = (annotation.get("likert") or {}).get(name)
    if not isinstance(raw, (int, float)) or not 0 <= raw <= 4:
        raise ValueError(f"{annotation.get('run_id', '<unknown>')}: {name} must be in 0..4")
    return float(raw) / 4.0


def validate_prompts(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    required_lists = (
        "required_components",
        "required_relations",
        "functional_paths",
        "required_labels",
        "plate_requirements",
        "forbidden",
    )
    prompts: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, 1):
        prompt_id = str(row.get("id") or "").strip()
        if not prompt_id:
            raise ValueError(f"prompt row {index}: missing id")
        if prompt_id in prompts:
            raise ValueError(f"duplicate prompt id: {prompt_id}")
        if not str(row.get("generation_prompt") or "").strip():
            raise ValueError(f"{prompt_id}: missing generation_prompt")
        target_level = row.get("target_level")
        if not isinstance(target_level, int) or target_level not in {3, 4, 5}:
            raise ValueError(f"{prompt_id}: target_level must be 3, 4, or 5")
        for field in required_lists:
            value = row.get(field)
            if not isinstance(value, list):
                raise ValueError(f"{prompt_id}: {field} must be a list")
            if any(not isinstance(item, str) or not item.strip() for item in value):
                raise ValueError(f"{prompt_id}: {field} contains an empty/non-string item")
            normalized = [normalize_label(item) for item in value]
            if len(normalized) != len(set(normalized)):
                raise ValueError(f"{prompt_id}: {field} contains duplicate items")
        if not row["required_components"] or not row["required_relations"]:
            raise ValueError(f"{prompt_id}: components and relations cannot be empty")
        prompts[prompt_id] = row
    return prompts


def _validate_boolean_map(
    annotation: dict[str, Any], field: str, required: list[str]
) -> None:
    values = annotation.get(field)
    if not required:
        if values not in (None, {}):
            if not isinstance(values, dict) or any(not isinstance(value, bool) for value in values.values()):
                raise ValueError(f"{annotation.get('run_id', '<unknown>')}: {field} must be a boolean map")
        return
    if not isinstance(values, dict):
        raise ValueError(f"{annotation.get('run_id', '<unknown>')}: {field} must be an object")
    missing = [item for item in required if not isinstance(values.get(item), bool)]
    if missing:
        raise ValueError(
            f"{annotation.get('run_id', '<unknown>')}: {field} missing boolean decisions for {missing}"
        )


def validate_annotation(
    prompt: dict[str, Any],
    annotation: dict[str, Any],
    *,
    check_image: bool = False,
    minimum_image_side: int = 1,
    require_forbidden_audit: bool = False,
    require_error_taxonomy: bool = False,
    require_complete_status: bool = False,
) -> str | None:
    run_id = str(annotation.get("run_id") or "").strip()
    if not run_id:
        raise ValueError("each annotation needs a non-empty run_id")
    if (
        require_complete_status
        and annotation.get("annotation_schema_version")
        != "draw2explain_annotation_v1"
    ):
        raise ValueError(
            f"{run_id}: official scoring requires annotation_schema_version="
            "draw2explain_annotation_v1"
        )
    annotation_status = str(annotation.get("annotation_status") or "").casefold()
    if annotation_status == "pending":
        raise ValueError(f"{run_id}: annotation is still pending")
    if require_complete_status and annotation_status != "complete":
        raise ValueError(f"{run_id}: official scoring requires annotation_status=complete")
    if not str(annotation.get("model") or "").strip():
        raise ValueError(f"{run_id}: missing model")
    if annotation.get("seed") is None:
        raise ValueError(f"{run_id}: missing seed")
    image_path = str(annotation.get("image_path") or "").strip()
    if not image_path:
        raise ValueError(f"{run_id}: missing image_path")
    image_sha256 = str(annotation.get("image_sha256") or "").strip().casefold()
    if image_sha256 and not re.fullmatch(r"[0-9a-f]{64}", image_sha256):
        raise ValueError(f"{run_id}: image_sha256 must be 64 lowercase hex characters")
    if require_complete_status and not re.fullmatch(r"[0-9a-f]{64}", image_sha256):
        raise ValueError(f"{run_id}: official scoring requires a valid image_sha256")
    verified_image_sha256: str | None = image_sha256 or None
    if check_image:
        resolved = Path(image_path)
        if not resolved.is_absolute():
            resolved = ROOT / resolved
        try:
            verified_image_metadata(str(resolved.resolve()), minimum_image_side)
        except ValueError as exc:
            raise ValueError(f"{run_id}: {exc}") from exc
        actual_image_sha256 = sha256_file(resolved)
        if image_sha256 and image_sha256 != actual_image_sha256:
            raise ValueError(f"{run_id}: annotation image_sha256 differs from image bytes")
        verified_image_sha256 = actual_image_sha256
    gates = annotation.get("gates")
    if not isinstance(gates, dict):
        raise ValueError(f"{run_id}: gates must be an object")
    missing_gates = [name for name in GATE_NAMES if not isinstance(gates.get(name), bool)]
    if missing_gates:
        raise ValueError(f"{run_id}: missing boolean gates {missing_gates}")
    for name in LIKERT_NAMES:
        checked_likert(annotation, name)
    for prompt_field, annotation_field in (
        ("required_components", "component_presence"),
        ("required_relations", "relation_correctness"),
        ("functional_paths", "functional_path_correctness"),
        ("plate_requirements", "plate_requirement_presence"),
    ):
        _validate_boolean_map(annotation, annotation_field, prompt.get(prompt_field, []))
    recognized = annotation.get("recognized_labels")
    if not isinstance(recognized, list) or any(not isinstance(value, str) for value in recognized):
        raise ValueError(f"{run_id}: recognized_labels must be a list of strings")
    callouts = annotation.get("callout_grounding")
    if prompt.get("required_labels"):
        if not isinstance(callouts, dict):
            raise ValueError(f"{run_id}: callout_grounding must be an object")
        allowed = {"correct", "ambiguous", "incorrect", "missing"}
        invalid = [
            label
            for label in prompt["required_labels"]
            if str(callouts.get(label, "")).lower() not in allowed
        ]
        if invalid:
            raise ValueError(f"{run_id}: invalid/missing callout decisions for {invalid}")
    critical_errors = annotation.get("critical_errors")
    if not isinstance(critical_errors, list) or any(
        not isinstance(value, str) or not value.strip() for value in critical_errors
    ):
        raise ValueError(f"{run_id}: critical_errors must be a list of non-empty strings")
    critical_error_categories = annotation.get("critical_error_categories", [])
    if not isinstance(critical_error_categories, list) or any(
        not isinstance(value, str) or value not in CRITICAL_ERROR_CATEGORIES
        for value in critical_error_categories
    ):
        raise ValueError(
            f"{run_id}: critical_error_categories must use the documented taxonomy"
        )
    if require_error_taxonomy and critical_errors and not critical_error_categories:
        raise ValueError(f"{run_id}: critical errors require at least one taxonomy category")
    forbidden = prompt.get("forbidden", [])
    forbidden_presence = annotation.get("forbidden_presence")
    if require_forbidden_audit and forbidden:
        _validate_boolean_map(annotation, "forbidden_presence", forbidden)
    elif forbidden_presence is not None and forbidden:
        _validate_boolean_map(annotation, "forbidden_presence", forbidden)
    for field in ("latency_seconds", "cost_usd"):
        value = annotation.get(field)
        if value is not None and (not isinstance(value, (int, float)) or value < 0):
            raise ValueError(f"{run_id}: {field} must be non-negative or null")
    return verified_image_sha256


def weighted_score(dimensions: dict[str, float | None]) -> float:
    applicable_weight = sum(
        WEIGHTS[name] for name, value in dimensions.items() if value is not None
    )
    if not applicable_weight:
        raise ValueError("annotation has no applicable score dimensions")
    return 100.0 * sum(
        WEIGHTS[name] * float(value)
        for name, value in dimensions.items()
        if value is not None
    ) / applicable_weight


def dimension_floor_failures(
    dimensions: dict[str, float | None], floors: dict[str, float]
) -> list[str]:
    """Report applicable dimensions that miss a semantic quality floor."""

    failures: list[str] = []
    for name, floor in floors.items():
        value = dimensions.get(name)
        if value is not None and value < floor:
            failures.append(name)
    return failures


def score_annotation(
    prompt: dict[str, Any],
    annotation: dict[str, Any],
    *,
    check_image: bool = False,
    minimum_image_side: int = 1,
    require_forbidden_audit: bool = False,
    require_error_taxonomy: bool = False,
    require_complete_status: bool = False,
) -> dict[str, Any]:
    verified_image_sha256 = validate_annotation(
        prompt,
        annotation,
        check_image=check_image,
        minimum_image_side=minimum_image_side,
        require_forbidden_audit=require_forbidden_audit,
        require_error_taxonomy=require_error_taxonomy,
        require_complete_status=require_complete_status,
    )
    gates = annotation["gates"]
    components = required_coverage(prompt.get("required_components", []), annotation.get("component_presence") or {})
    relations = required_coverage(prompt.get("required_relations", []), annotation.get("relation_correctness") or {})
    paths = required_coverage(prompt.get("functional_paths", []), annotation.get("functional_path_correctness") or {})
    panels = required_coverage(prompt.get("plate_requirements", []), annotation.get("plate_requirement_presence") or {})
    labels = label_fidelity(prompt.get("required_labels", []), annotation.get("recognized_labels") or [])
    callouts = callout_coverage(prompt.get("required_labels", []), annotation.get("callout_grounding") or {})
    dimensions = {
        "object_identity": checked_likert(annotation, "object_identity"),
        "cutaway_clarity": checked_likert(annotation, "cutaway_clarity"),
        "component_recall": components,
        "relation_accuracy": relations,
        "functional_path_accuracy": paths,
        "label_fidelity": labels["f1"],
        "callout_grounding": callouts,
        "technical_plausibility": checked_likert(annotation, "technical_plausibility"),
        "layout_legibility": checked_likert(annotation, "layout_legibility"),
        "plate_completeness": panels,
    }
    raw_score = weighted_score(dimensions)
    critical_errors = [str(value) for value in annotation.get("critical_errors", []) if str(value).strip()]
    critical_error_categories = sorted(set(annotation.get("critical_error_categories", [])))
    forbidden_presence = annotation.get("forbidden_presence") or {}
    forbidden_hits = [
        item for item in prompt.get("forbidden", []) if forbidden_presence.get(item) is True
    ]
    # A forbidden hit is commonly also described in critical_errors. Use the
    # larger audit count so the failure cannot escape a penalty, but do not
    # charge twice merely because it was recorded in both structured and
    # free-text form.  A declared critical/forbidden engineering failure also
    # blocks HQ classification: visual polish cannot turn a materially wrong
    # mechanism into a Level-4 result.
    penalty_count = max(len(critical_errors), len(forbidden_hits))
    score = max(0.0, raw_score - min(25, 5 * penalty_count))
    gate_pass = all(gates[name] for name in GATE_NAMES)
    level3_floor_failures = dimension_floor_failures(
        dimensions, LEVEL3_DIMENSION_FLOORS
    )
    level4_floor_failures = dimension_floor_failures(
        dimensions, LEVEL4_DIMENSION_FLOORS
    )
    level5_floor_failures = dimension_floor_failures(
        dimensions, LEVEL5_DIMENSION_FLOORS
    )
    level3_qualified = gate_pass and not level3_floor_failures
    level4_qualified = level3_qualified and not level4_floor_failures
    level5_qualified = level4_qualified and not level5_floor_failures
    if not gates["real_engineered_object"] or not gates["object_is_primary"]:
        score = min(score, 19.0)
    elif not gates["hidden_structure_exposed"] or not gates["physical_relationships_visible"]:
        score = min(score, 49.0)
    elif not level3_qualified:
        score = min(score, 54.0)
    elif not level4_qualified:
        score = min(score, 71.0)
    if critical_errors or forbidden_hits:
        score = min(score, 71.0)
    if not gates["real_engineered_object"] or not gates["object_is_primary"] or score < 30:
        level = 1
    elif not level3_qualified or score < 55:
        level = 2
    elif (
        score >= 88
        and level5_qualified
        and not critical_errors
        and not forbidden_hits
        # Level 5 denotes success on a deliberately rich structure-analysis
        # contract.  A simpler prompt does not expose enough observable
        # requirements to prove that level, even when every requested item is
        # rendered perfectly.
        and int(prompt.get("target_level") or 0) >= 5
        and len(prompt.get("plate_requirements", [])) >= 3
        and panels is not None
    ):
        level = 5
    elif score >= 72 and level4_qualified and not critical_errors and not forbidden_hits:
        level = 4
    else:
        level = 3
    return {
        "run_id": annotation.get("run_id"),
        "prompt_id": prompt["id"],
        "model": annotation.get("model"),
        "seed": annotation.get("seed"),
        "image_path": annotation.get("image_path"),
        "image_sha256": verified_image_sha256,
        "scorer_sha256": SCORER_IMPLEMENTATION_SHA256,
        "prompt_record_sha256": prompt_record_sha256(prompt),
        "target_level": prompt["target_level"],
        "domain": prompt.get("domain", "unspecified"),
        "domain_group": reporting_domain(prompt.get("domain")),
        "difficulty": prompt.get("difficulty", "unspecified"),
        "difficulty_group": reporting_difficulty(prompt.get("difficulty")),
        "locale": prompt.get("locale", "unspecified"),
        "split": prompt.get("split", "unspecified"),
        "suite": prompt.get("suite", "unspecified"),
        "canonical_slices": canonical_slices(prompt),
        "source_family": first_present(
            prompt.get("source_family"),
            prompt.get("leakage_group"),
            prompt["id"],
        ),
        "score": round(score, 3),
        "raw_score_before_penalty_and_caps": round(raw_score, 3),
        "predicted_level": level,
        # A material engineering or explicitly forbidden failure means the
        # requested contract was not met, even when the remaining structure is
        # still useful enough to describe as Level 3.  Keeping this distinct
        # from ``predicted_level`` preserves diagnostic credit without turning
        # a wrong mechanism into a successful generation.
        "target_met": (
            level >= int(prompt["target_level"])
            and not critical_errors
            and not forbidden_hits
        ),
        "hard_gate_pass": gate_pass,
        "hq_error_free": not critical_errors and not forbidden_hits,
        "quality_floor_pass": {
            "level_3": level3_qualified,
            "level_4": level4_qualified,
            "level_5": level5_qualified,
        },
        "quality_floor_failures": {
            "level_3": level3_floor_failures,
            "level_4": level4_floor_failures,
            "level_5": level5_floor_failures,
        },
        "gates": {name: bool(gates[name]) for name in GATE_NAMES},
        "dimensions": {
            key: round(value, 4) if value is not None else None
            for key, value in dimensions.items()
        },
        "applicable_weight": sum(
            WEIGHTS[name] for name, value in dimensions.items() if value is not None
        ),
        "label_precision": round(labels["precision"], 4) if labels["precision"] is not None else None,
        "label_recall": round(labels["recall"], 4) if labels["recall"] is not None else None,
        "critical_error_count": len(critical_errors),
        "critical_errors": critical_errors,
        "critical_error_categories": critical_error_categories,
        "penalized_error_count": penalty_count,
        "forbidden_failure_count": len(forbidden_hits),
        "forbidden_failures_present": forbidden_hits,
        "forbidden_audit_complete": bool(prompt.get("forbidden")) and bool(annotation.get("forbidden_presence") is not None),
        "latency_seconds": annotation.get("latency_seconds"),
        "cost_usd": annotation.get("cost_usd"),
        "generation_status": "complete",
        "generation_missing": False,
    }


def missing_score_rows(
    prompts: dict[str, dict[str, Any]],
    coverage: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create explicit zero-score rows for missing prompt/seed generations."""

    rows: list[dict[str, Any]] = []
    for model, model_coverage in sorted(coverage.items()):
        for missing in model_coverage.get("missing_prompt_seed_pairs") or []:
            prompt_id = str(missing["prompt_id"])
            seed = str(missing["seed"])
            prompt = prompts[prompt_id]
            has_paths = bool(prompt.get("functional_paths"))
            has_labels = bool(prompt.get("required_labels"))
            has_panels = bool(prompt.get("plate_requirements"))
            dimensions: dict[str, float | None] = {
                "object_identity": 0.0,
                "cutaway_clarity": 0.0,
                "component_recall": 0.0,
                "relation_accuracy": 0.0,
                "functional_path_accuracy": 0.0 if has_paths else None,
                "label_fidelity": 0.0 if has_labels else None,
                "callout_grounding": 0.0 if has_labels else None,
                "technical_plausibility": 0.0,
                "layout_legibility": 0.0,
                "plate_completeness": 0.0 if has_panels else None,
            }
            rows.append(
                {
                    "run_id": f"missing__{model}__{prompt_id}__{seed}",
                    "prompt_id": prompt_id,
                    "model": model,
                    "seed": seed,
                    "image_path": None,
                    "image_sha256": None,
                    "scorer_sha256": SCORER_IMPLEMENTATION_SHA256,
                    "prompt_record_sha256": prompt_record_sha256(prompt),
                    "target_level": prompt["target_level"],
                    "domain": prompt.get("domain", "unspecified"),
                    "domain_group": reporting_domain(prompt.get("domain")),
                    "difficulty": prompt.get("difficulty", "unspecified"),
                    "difficulty_group": reporting_difficulty(
                        prompt.get("difficulty")
                    ),
                    "locale": prompt.get("locale", "unspecified"),
                    "split": prompt.get("split", "unspecified"),
                    "suite": prompt.get("suite", "unspecified"),
                    "canonical_slices": canonical_slices(prompt),
                    "source_family": first_present(
                        prompt.get("source_family"),
                        prompt.get("leakage_group"),
                        prompt["id"],
                    ),
                    "score": 0.0,
                    "raw_score_before_penalty_and_caps": 0.0,
                    "predicted_level": 1,
                    "target_met": False,
                    "hard_gate_pass": False,
                    "quality_floor_pass": {
                        "level_3": False,
                        "level_4": False,
                        "level_5": False,
                    },
                    "quality_floor_failures": {
                        "level_3": sorted(LEVEL3_DIMENSION_FLOORS),
                        "level_4": sorted(LEVEL4_DIMENSION_FLOORS),
                        "level_5": sorted(LEVEL5_DIMENSION_FLOORS),
                    },
                    "gates": {name: False for name in GATE_NAMES},
                    "dimensions": dimensions,
                    "applicable_weight": sum(
                        WEIGHTS[name]
                        for name, value in dimensions.items()
                        if value is not None
                    ),
                    "label_precision": 0.0 if has_labels else None,
                    "label_recall": 0.0 if has_labels else None,
                    "critical_error_count": 0,
                    "critical_errors": [],
                    "critical_error_categories": [],
                    "penalized_error_count": 0,
                    "forbidden_failure_count": 0,
                    "forbidden_failures_present": [],
                    "forbidden_audit_complete": False,
                    "latency_seconds": None,
                    "cost_usd": None,
                    "generation_status": "missing_scored_zero",
                    "generation_missing": True,
                }
            )
    return rows


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else 0.0


def bootstrap_mean_ci(
    values: list[float], iterations: int = 10000, seed: int = 0
) -> list[float] | None:
    if not values:
        return None
    if len(values) == 1:
        return [round(values[0], 3), round(values[0], 3)]
    rng = random.Random(seed)
    draws = [
        mean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(iterations)
    ]
    return [
        round(percentile(draws, 0.025) or 0.0, 3),
        round(percentile(draws, 0.975) or 0.0, 3),
    ]


def prompt_macro_scores(rows: list[dict[str, Any]]) -> list[float]:
    """Average seeds within each prompt so unequal seed counts cannot reweight cases."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["prompt_id"])].append(float(row["score"]))
    return [mean(grouped[prompt_id]) for prompt_id in sorted(grouped)]


def source_family_macro_scores(rows: list[dict[str, Any]]) -> list[float]:
    """Average prompts within provenance families after first averaging seeds."""
    by_prompt: dict[str, list[float]] = defaultdict(list)
    prompt_family: dict[str, str] = {}
    for row in rows:
        prompt_id = str(row["prompt_id"])
        family = str(row.get("source_family") or prompt_id)
        previous = prompt_family.setdefault(prompt_id, family)
        if previous != family:
            raise ValueError(
                f"prompt {prompt_id} is assigned to multiple source families"
            )
        by_prompt[prompt_id].append(float(row["score"]))
    by_family: dict[str, list[float]] = defaultdict(list)
    for prompt_id, values in by_prompt.items():
        by_family[prompt_family[prompt_id]].append(mean(values))
    return [mean(by_family[family]) for family in sorted(by_family)]


def prompt_scores_by_source_family(
    rows: list[dict[str, Any]],
) -> dict[str, list[float]]:
    """Return prompt-macro scores grouped by provenance family.

    Seeds are averaged before grouping.  A prompt is not allowed to change
    source family across seeds or model rows because that would make a cluster
    bootstrap silently ill-defined.
    """

    by_prompt: dict[str, list[float]] = defaultdict(list)
    prompt_family: dict[str, str] = {}
    for row in rows:
        prompt_id = str(row["prompt_id"])
        family = str(row.get("source_family") or prompt_id)
        previous = prompt_family.setdefault(prompt_id, family)
        if previous != family:
            raise ValueError(
                f"prompt {prompt_id} is assigned to multiple source families"
            )
        by_prompt[prompt_id].append(float(row["score"]))
    by_family: dict[str, list[float]] = defaultdict(list)
    for prompt_id in sorted(by_prompt):
        by_family[prompt_family[prompt_id]].append(mean(by_prompt[prompt_id]))
    return dict(by_family)


def source_family_cluster_bootstrap_ci(
    rows: list[dict[str, Any]], iterations: int = 10000, seed: int = 0
) -> list[float] | None:
    """Cluster-bootstrap the prompt-macro mean by source family.

    Resampling whole families preserves within-family dependence while keeping
    every prompt in a sampled family.  This is reported alongside, rather than
    in place of, the ordinary prompt bootstrap so readers can see sensitivity
    to provenance clustering.
    """

    by_family = prompt_scores_by_source_family(rows)
    families = sorted(by_family)
    if not families:
        return None
    observed = mean(value for family in families for value in by_family[family])
    if len(families) == 1:
        return [round(observed, 3), round(observed, 3)]
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(iterations):
        sampled = [families[rng.randrange(len(families))] for _ in families]
        draws.append(mean(value for family in sampled for value in by_family[family]))
    return [
        round(percentile(draws, 0.025) or 0.0, 3),
        round(percentile(draws, 0.975) or 0.0, 3),
    ]


def summarize_slice(
    rows: list[dict[str, Any]], *, bootstrap_iterations: int = 10000
) -> dict[str, Any]:
    scores = [float(row["score"]) for row in rows]
    macro_scores = prompt_macro_scores(rows)
    source_families = {
        str(row.get("source_family") or row.get("prompt_id") or "") for row in rows
    }
    return {
        "samples": len(rows),
        "prompts": len(macro_scores),
        "source_families": len(source_families),
        "mean_score": round(mean(macro_scores), 3),
        "mean_score_bootstrap_95_ci": bootstrap_mean_ci(
            macro_scores, iterations=bootstrap_iterations
        ),
        "mean_score_source_family_cluster_bootstrap_95_ci": (
            source_family_cluster_bootstrap_ci(
                rows, iterations=bootstrap_iterations
            )
        ),
        "sample_weighted_mean_score": round(mean(scores), 3),
        "median_score": round(statistics.median(macro_scores), 3),
        "distribution_unit": "prompt means after averaging seeds",
        "hard_gate_pass_rate": round(mean(float(row["hard_gate_pass"]) for row in rows), 4),
        "level_3_quality_floor_pass_rate": round(
            mean(float((row.get("quality_floor_pass") or {}).get("level_3", False)) for row in rows),
            4,
        ),
        "level_4_quality_floor_pass_rate": round(
            mean(float((row.get("quality_floor_pass") or {}).get("level_4", False)) for row in rows),
            4,
        ),
        "useful_rate_level_3_plus": round(mean(float(row["predicted_level"] >= 3) for row in rows), 4),
        "hq_rate_level_4_plus": round(mean(float(row["predicted_level"] >= 4) for row in rows), 4),
        "target_met_rate": round(mean(float(row["target_met"]) for row in rows), 4),
        "critical_error_rate": round(mean(float(row["critical_error_count"] > 0) for row in rows), 4),
        "forbidden_failure_rate": round(mean(float(row["forbidden_failure_count"] > 0) for row in rows), 4),
    }


def summarize_model(
    rows: list[dict[str, Any]],
    *,
    total_prompt_count: int | None = None,
    bootstrap_iterations: int = 10000,
) -> dict[str, Any]:
    scores = [float(row["score"]) for row in rows]
    macro_scores = prompt_macro_scores(rows)
    family_macro_scores = source_family_macro_scores(rows)
    lowest_count = max(1, math.ceil(len(macro_scores) / 4))
    latencies = [float(row["latency_seconds"]) for row in rows if row.get("latency_seconds") is not None]
    costs = [float(row["cost_usd"]) for row in rows if row.get("cost_usd") is not None]
    dimension_names = list(WEIGHTS)
    level5_rows = [row for row in rows if row["target_level"] == 5]
    by_prompt: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_prompt[str(row["prompt_id"])].append(float(row["score"]))
    seed_std = [statistics.pstdev(values) for values in by_prompt.values() if len(values) > 1]
    prompt_coverage = len(by_prompt)
    dimension_means = {}
    dimension_applicability = {}
    for name in dimension_names:
        values = [
            float(row["dimensions"][name])
            for row in rows
            if row["dimensions"].get(name) is not None
        ]
        dimension_means[name] = round(mean(values), 4) if values else None
        dimension_applicability[name] = round(len(values) / len(rows), 4)
    label_precisions = [
        float(row["label_precision"])
        for row in rows
        if row.get("label_precision") is not None
    ]
    label_recalls = [
        float(row["label_recall"])
        for row in rows
        if row.get("label_recall") is not None
    ]
    critical_category_counts = Counter(
        category
        for row in rows
        for category in row.get("critical_error_categories", [])
    )
    quality_floor_failure_counts = {
        level: dict(
            sorted(
                Counter(
                    dimension
                    for row in rows
                    for dimension in (row.get("quality_floor_failures") or {}).get(
                        level, []
                    )
                ).items()
            )
        )
        for level in ("level_3", "level_4", "level_5")
    }
    missing_generations = sum(bool(row.get("generation_missing")) for row in rows)
    by_domain = {
        value: summarize_slice(
            [row for row in rows if reporting_domain(row.get("domain")) == value],
            bootstrap_iterations=bootstrap_iterations,
        )
        for value in sorted({reporting_domain(row.get("domain")) for row in rows})
    }
    by_difficulty = {
        value: summarize_slice(
            [
                row
                for row in rows
                if reporting_difficulty(row.get("difficulty")) == value
            ],
            bootstrap_iterations=bootstrap_iterations,
        )
        for value in sorted(
            {reporting_difficulty(row.get("difficulty")) for row in rows}
        )
    }
    by_source_domain = {
        value: summarize_slice(
            [row for row in rows if str(row["domain"]) == value],
            bootstrap_iterations=bootstrap_iterations,
        )
        for value in sorted({str(row["domain"]) for row in rows})
    }
    by_source_difficulty = {
        value: summarize_slice(
            [row for row in rows if str(row["difficulty"]) == value],
            bootstrap_iterations=bootstrap_iterations,
        )
        for value in sorted({str(row["difficulty"]) for row in rows})
    }
    by_target_level = {
        value: summarize_slice(
            [row for row in rows if str(row["target_level"]) == value],
            bootstrap_iterations=bootstrap_iterations,
        )
        for value in sorted({str(row["target_level"]) for row in rows})
    }
    by_locale = {
        value: summarize_slice(
            [row for row in rows if str(row["locale"]) == value],
            bootstrap_iterations=bootstrap_iterations,
        )
        for value in sorted({str(row["locale"]) for row in rows})
    }
    by_suite = {
        value: summarize_slice(
            [row for row in rows if str(row["suite"]) == value],
            bootstrap_iterations=bootstrap_iterations,
        )
        for value in sorted({str(row["suite"]) for row in rows})
    }
    canonical_names = sorted(
        {
            str(value)
            for row in rows
            for value in (row.get("canonical_slices") or [])
            if str(value)
        }
    )
    by_canonical_slice = {
        value: summarize_slice(
            [row for row in rows if value in (row.get("canonical_slices") or [])],
            bootstrap_iterations=bootstrap_iterations,
        )
        for value in canonical_names
    }
    canonical_minimum = (
        CANONICAL_SLICE_MIN_HELDOUT_PROMPTS
        if total_prompt_count is not None and total_prompt_count <= 150
        else CANONICAL_SLICE_MIN_FULL_PROMPTS
    )
    for slice_stats in by_canonical_slice.values():
        slice_stats["minimum_prompts_for_stable_quantitative_reporting"] = (
            canonical_minimum
        )
        slice_stats["stable_quantitative_reporting_ready"] = (
            int(slice_stats["prompts"]) >= canonical_minimum
        )
    return {
        "samples": len(rows),
        "generated_samples": len(rows) - missing_generations,
        "missing_generations_scored_zero": missing_generations,
        "generation_completion_rate": round(
            (len(rows) - missing_generations) / len(rows), 4
        ),
        "prompt_coverage": prompt_coverage,
        "prompt_coverage_fraction": (
            round(prompt_coverage / total_prompt_count, 4)
            if total_prompt_count
            else None
        ),
        "mean_score": round(mean(macro_scores), 3),
        "domain_macro_mean_score": round(
            mean(value["mean_score"] for value in by_domain.values()), 3
        ),
        "source_family_macro_mean_score": round(mean(family_macro_scores), 3),
        "source_family_count": len(family_macro_scores),
        "difficulty_macro_mean_score": round(
            mean(value["mean_score"] for value in by_difficulty.values()), 3
        ),
        "sample_weighted_mean_score": round(mean(scores), 3),
        "mean_score_bootstrap_95_ci": bootstrap_mean_ci(
            macro_scores, iterations=bootstrap_iterations
        ),
        "mean_score_source_family_cluster_bootstrap_95_ci": (
            source_family_cluster_bootstrap_ci(
                rows, iterations=bootstrap_iterations
            )
        ),
        "source_family_macro_mean_score_bootstrap_95_ci": bootstrap_mean_ci(
            family_macro_scores, iterations=bootstrap_iterations
        ),
        "confidence_interval_unit": (
            "prompt means after averaging seeds; source-family cluster interval "
            "resamples complete provenance families"
        ),
        "median_score": round(statistics.median(macro_scores), 3),
        "score_p05": round(percentile(macro_scores, 0.05) or 0.0, 3),
        "score_p25": round(percentile(macro_scores, 0.25) or 0.0, 3),
        "score_p75": round(percentile(macro_scores, 0.75) or 0.0, 3),
        "score_p95": round(percentile(macro_scores, 0.95) or 0.0, 3),
        "distribution_unit": "prompt means after averaging seeds",
        "worst_quartile_mean": round(mean(sorted(macro_scores)[:lowest_count]), 3),
        "hard_gate_pass_rate": round(mean(float(row["hard_gate_pass"]) for row in rows), 4),
        "level_3_quality_floor_pass_rate": round(
            mean(float((row.get("quality_floor_pass") or {}).get("level_3", False)) for row in rows),
            4,
        ),
        "level_4_quality_floor_pass_rate": round(
            mean(float((row.get("quality_floor_pass") or {}).get("level_4", False)) for row in rows),
            4,
        ),
        "useful_rate_level_3_plus": round(mean(float(row["predicted_level"] >= 3) for row in rows), 4),
        "hq_rate_level_4_plus": round(mean(float(row["predicted_level"] >= 4) for row in rows), 4),
        "target_met_rate": round(mean(float(row["target_met"]) for row in rows), 4),
        "level5_prompt_success_rate": round(mean(float(row["predicted_level"] == 5) for row in level5_rows), 4) if level5_rows else None,
        "critical_error_rate": round(mean(float(row["critical_error_count"] > 0) for row in rows), 4),
        "critical_errors_per_image": round(mean(float(row["critical_error_count"]) for row in rows), 4),
        "forbidden_failure_rate": round(mean(float(row["forbidden_failure_count"] > 0) for row in rows), 4),
        "forbidden_audit_coverage": round(mean(float(row["forbidden_audit_complete"]) for row in rows), 4),
        "mean_label_precision": round(mean(label_precisions), 4) if label_precisions else None,
        "mean_label_recall": round(mean(label_recalls), 4) if label_recalls else None,
        "gate_pass_rates": {
            name: round(
                mean(float(row["gates"][name]) for row in rows), 4
            )
            for name in GATE_NAMES
        },
        "critical_error_category_counts": dict(sorted(critical_category_counts.items())),
        "quality_floor_failure_counts": quality_floor_failure_counts,
        "critical_error_category_sample_rates": {
            category: round(
                mean(
                    float(category in row.get("critical_error_categories", []))
                    for row in rows
                ),
                4,
            )
            for category in sorted(CRITICAL_ERROR_CATEGORIES)
        },
        "dimension_means": dimension_means,
        "dimension_applicability": dimension_applicability,
        "prompts_with_multiple_seeds": len(seed_std),
        "mean_within_prompt_seed_std": round(mean(seed_std), 3) if seed_std else None,
        "latency_seconds_p50": round(percentile(latencies, 0.5), 3) if latencies else None,
        "latency_seconds_p95": round(percentile(latencies, 0.95), 3) if latencies else None,
        "cost_usd_total": round(sum(costs), 6) if costs else None,
        "cost_usd_mean": round(mean(costs), 6) if costs else None,
        "by_domain": by_domain,
        "by_difficulty": by_difficulty,
        "by_source_domain": by_source_domain,
        "by_source_difficulty": by_source_difficulty,
        "by_target_level": by_target_level,
        "by_locale": by_locale,
        "by_suite": by_suite,
        "by_canonical_slice": by_canonical_slice,
    }


def paired_sign_flip_p_value(
    deltas: list[float], *, iterations: int = 10000, seed: int = 0
) -> tuple[float, str]:
    """Two-sided paired randomization test over prompt-level score deltas."""

    if not deltas:
        raise ValueError("paired sign-flip test requires at least one prompt delta")
    observed = abs(mean(deltas))
    tolerance = 1e-12
    if len(deltas) <= 16:
        assignments = 1 << len(deltas)
        extreme = 0
        for mask in range(assignments):
            randomized = mean(
                value if mask & (1 << index) else -value
                for index, value in enumerate(deltas)
            )
            extreme += abs(randomized) + tolerance >= observed
        return extreme / assignments, "paired_prompt_exact_sign_flip"

    rng = random.Random(seed)
    extreme = 0
    for _ in range(iterations):
        randomized = mean(
            value if rng.random() < 0.5 else -value for value in deltas
        )
        extreme += abs(randomized) + tolerance >= observed
    return (extreme + 1) / (iterations + 1), "paired_prompt_monte_carlo_sign_flip"


def paired_bootstrap(rows: list[dict[str, Any]], iterations: int = 10000) -> list[dict[str, Any]]:
    by_model: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    prompt_family: dict[str, str] = {}
    for row in rows:
        prompt_id = str(row["prompt_id"])
        family = str(row.get("source_family") or prompt_id)
        previous = prompt_family.setdefault(prompt_id, family)
        if previous != family:
            raise ValueError(
                f"prompt {prompt_id} is assigned to multiple source families"
            )
        by_model[str(row["model"])][(prompt_id, str(row.get("seed")))] = float(row["score"])
    models = sorted(by_model)
    bootstrap_rng = random.Random(0)
    comparisons = []
    for left_index, left in enumerate(models):
        for right in models[left_index + 1 :]:
            keys = sorted(set(by_model[left]) & set(by_model[right]))
            if not keys:
                continue
            common_by_prompt: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for key in keys:
                common_by_prompt[key[0]].append(key)
            deltas = [
                mean(
                    by_model[left][key] - by_model[right][key]
                    for key in common_by_prompt[prompt_id]
                )
                for prompt_id in sorted(common_by_prompt)
            ]
            deltas_by_family: dict[str, list[float]] = defaultdict(list)
            for prompt_id, delta in zip(sorted(common_by_prompt), deltas):
                deltas_by_family[prompt_family[prompt_id]].append(delta)
            families = sorted(deltas_by_family)
            family_deltas = [mean(deltas_by_family[family]) for family in families]
            draws = []
            for _ in range(iterations):
                sample = [
                    deltas[bootstrap_rng.randrange(len(deltas))] for _ in deltas
                ]
                draws.append(mean(sample))
            family_cluster_draws = []
            for _ in range(iterations):
                sampled_families = [
                    families[bootstrap_rng.randrange(len(families))]
                    for _ in families
                ]
                family_cluster_draws.append(
                    mean(
                        delta
                        for family in sampled_families
                        for delta in deltas_by_family[family]
                    )
                )
            randomization_seed = int.from_bytes(
                hashlib.sha256(f"{left}\0{right}".encode("utf-8")).digest()[:8],
                "big",
            )
            randomization_p, p_value_method = paired_sign_flip_p_value(
                deltas,
                iterations=iterations,
                seed=randomization_seed,
            )
            family_randomization_p, family_p_value_method = paired_sign_flip_p_value(
                family_deltas,
                iterations=iterations,
                seed=randomization_seed ^ 0x5F3759DF,
            )
            comparisons.append(
                {
                    "left": left,
                    "right": right,
                    "paired_prompts": len(deltas),
                    "paired_prompt_seed_samples": len(keys),
                    "mean_delta_left_minus_right": round(mean(deltas), 3),
                    "bootstrap_95_ci": [round(percentile(draws, 0.025) or 0.0, 3), round(percentile(draws, 0.975) or 0.0, 3)],
                    "bootstrap_probability_left_better": round(
                        mean(value > 0 for value in draws), 4
                    ),
                    "effect_ci_method": "paired_prompt_percentile_bootstrap",
                    "paired_source_families": len(families),
                    "source_family_macro_mean_delta_left_minus_right": round(
                        mean(family_deltas), 3
                    ),
                    "source_family_cluster_bootstrap_95_ci": [
                        round(percentile(family_cluster_draws, 0.025) or 0.0, 3),
                        round(percentile(family_cluster_draws, 0.975) or 0.0, 3),
                    ],
                    "source_family_effect_ci_method": (
                        "paired_source_family_cluster_percentile_bootstrap"
                    ),
                    "randomization_two_sided_p_value": round(randomization_p, 6),
                    "p_value_method": p_value_method,
                    "source_family_randomization_two_sided_p_value": round(
                        family_randomization_p, 6
                    ),
                    "source_family_p_value_method": family_p_value_method,
                }
            )
    # Ten models imply 45 pairwise tests. Holm adjustment prevents a table of
    # uncorrected p-values from turning random differences into ranking claims.
    ordered = sorted(
        range(len(comparisons)),
        key=lambda index: comparisons[index]["randomization_two_sided_p_value"],
    )
    running_adjusted = 0.0
    total = len(comparisons)
    for rank, index in enumerate(ordered):
        raw = float(comparisons[index]["randomization_two_sided_p_value"])
        running_adjusted = max(running_adjusted, min(1.0, (total - rank) * raw))
        comparisons[index]["holm_adjusted_p_value"] = round(running_adjusted, 6)
        comparisons[index]["significant_after_holm_0_05"] = running_adjusted < 0.05
    family_ordered = sorted(
        range(len(comparisons)),
        key=lambda index: comparisons[index][
            "source_family_randomization_two_sided_p_value"
        ],
    )
    running_family_adjusted = 0.0
    for rank, index in enumerate(family_ordered):
        raw = float(
            comparisons[index]["source_family_randomization_two_sided_p_value"]
        )
        running_family_adjusted = max(
            running_family_adjusted, min(1.0, (total - rank) * raw)
        )
        comparisons[index]["source_family_holm_adjusted_p_value"] = round(
            running_family_adjusted, 6
        )
        comparisons[index]["significant_after_source_family_holm_0_05"] = (
            running_family_adjusted < 0.05
        )
        comparisons[index]["robust_significant_after_dual_holm_0_05"] = bool(
            comparisons[index]["significant_after_holm_0_05"]
            and comparisons[index]["significant_after_source_family_holm_0_05"]
        )
    return comparisons


def artifact_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_key_sha256(rows: list[dict[str, Any]]) -> str:
    def key(row: dict[str, Any]) -> tuple[str, str, str]:
        return str(row.get("model")), str(row.get("prompt_id")), str(row.get("seed"))

    payload = "\n".join("\0".join(key(row)) for row in sorted(rows, key=key))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_artifact_sha256(rows: list[dict[str, Any]]) -> str:
    """Bind a reviewer set to both sample identities and exact output bytes."""

    def key(row: dict[str, Any]) -> tuple[str, str, str]:
        return str(row.get("model")), str(row.get("prompt_id")), str(row.get("seed"))

    entries = []
    for row in sorted(rows, key=key):
        digest = str(row.get("image_sha256") or "").strip().casefold()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{key(row)}: missing or invalid image_sha256")
        entries.append("\0".join((*key(row), digest)))
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def _png_contains_metadata(path: Path) -> bool:
    """Return whether a PNG contains a chunk capable of carrying source identity."""

    payload = path.read_bytes()
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"normalized blinded asset is not PNG: {path}")
    offset = 8
    metadata_chunks = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"iCCP", b"tIME"}
    while offset + 12 <= len(payload):
        length = int.from_bytes(payload[offset : offset + 4], "big")
        chunk_type = payload[offset + 4 : offset + 8]
        end = offset + 12 + length
        if end > len(payload):
            raise ValueError(f"malformed normalized PNG: {path}")
        if chunk_type in metadata_chunks:
            return True
        offset = end
        if chunk_type == b"IEND":
            return False
    raise ValueError(f"normalized PNG lacks IEND: {path}")


@lru_cache(maxsize=None)
def decoded_pixel_sha256(path_value: str) -> str:
    path = Path(path_value)
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-frames:v",
        "1",
        "-pix_fmt",
        "rgba",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    for attempt in range(3):
        decoded = subprocess.run(
            command,
            check=False,
            capture_output=True,
            timeout=60,
        )
        if decoded.returncode != 127 or attempt == 2:
            break
    if decoded.returncode != 0 or not decoded.stdout or decoded.stderr.strip():
        message = decoded.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"strict pixel decode failed for {path}: {message}")
    return hashlib.sha256(decoded.stdout).hexdigest()


def verify_blinding_binding(
    binding_path: Path,
    agreement_report_path: Path,
    annotations: list[dict[str, Any]],
    *,
    expected_prompt_fingerprint: str,
    expected_run_manifest_paths: list[Path],
) -> dict[str, Any]:
    """Recompute the private blind-to-original mapping used by official reviews.

    A hash copied into a reviewer row is not evidence by itself.  This check
    requires the actual private mapping, binds every reviewer row to it, and
    reopens both the normalized public asset and original model output.
    """

    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    if binding.get("schema_version") != "draw2explain_blinding_binding_v1":
        raise ValueError("official scoring received an invalid blinding binding")
    if binding.get("asset_mode") != "normalize" or binding.get("metadata_scrubbed") is not True:
        raise ValueError("official blinding binding must use metadata-scrubbed normalization")
    implementation = binding.get("blinding_implementation")
    if (
        not isinstance(implementation, dict)
        or implementation.get("sha256") != BLINDING_IMPLEMENTATION_SHA256
    ):
        raise ValueError("official blinding binding was produced by a stale implementation")

    prompt_artifact = binding.get("prompt_manifest")
    if not isinstance(prompt_artifact, dict):
        raise ValueError("blinding binding lacks prompt_manifest")
    prompt_file = artifact_path(str(prompt_artifact.get("path") or ""))
    if (
        not prompt_file.is_file()
        or sha256_file(prompt_file) != prompt_artifact.get("sha256")
        or suite_fingerprint(read_jsonl(prompt_file)) != expected_prompt_fingerprint
        or prompt_artifact.get("suite_fingerprint") != expected_prompt_fingerprint
    ):
        raise ValueError("blinding binding prompt manifest is stale or differs from scoring")
    run_manifests = binding.get("run_manifests")
    if not isinstance(run_manifests, list) or not run_manifests:
        raise ValueError("blinding binding lacks run-manifest evidence")
    for artifact in run_manifests:
        if not isinstance(artifact, dict):
            raise ValueError("blinding binding contains an invalid run-manifest entry")
        artifact_file = artifact_path(str(artifact.get("path") or ""))
        if not artifact_file.is_file() or sha256_file(artifact_file) != artifact.get("sha256"):
            raise ValueError("blinding binding run manifest is stale or missing")
    bound_run_hashes = sorted(str(row.get("sha256") or "") for row in run_manifests)
    scoring_run_hashes = sorted(sha256_file(path) for path in expected_run_manifest_paths)
    if bound_run_hashes != scoring_run_hashes:
        raise ValueError("blinding binding run manifests differ from official scoring inputs")

    mappings = binding.get("samples")
    if not isinstance(mappings, list) or not mappings:
        raise ValueError("blinding binding contains no samples")
    by_blind_id: dict[str, dict[str, Any]] = {}
    by_original_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    package_dir = Path(str(binding.get("public_package_dir") or "")).resolve()
    for mapping in mappings:
        if not isinstance(mapping, dict):
            raise ValueError("blinding binding contains a non-object sample")
        blind_id = str(mapping.get("blind_sample_id") or "")
        original = mapping.get("original_identity")
        blinded = mapping.get("blinded_identity")
        if not blind_id or blind_id in by_blind_id or not isinstance(original, dict) or not isinstance(blinded, dict):
            raise ValueError("blinding binding contains a missing or duplicate sample identity")
        key = (
            str(original.get("model") or ""),
            str(original.get("prompt_id") or ""),
            str(original.get("seed")),
        )
        if not all(key) or key in by_original_key:
            raise ValueError("blinding binding contains a missing or duplicate original identity")
        if str(blinded.get("run_id") or "") != blind_id:
            raise ValueError(f"{blind_id}: blinded run identity differs from sample identity")
        public_asset = (package_dir / str(blinded.get("image_path") or "")).resolve()
        try:
            public_asset.relative_to(package_dir)
        except ValueError as exc:
            raise ValueError(f"{blind_id}: blinded asset escapes the public package") from exc
        original_asset = artifact_path(str(original.get("image_path") or "")).resolve()
        if (
            not public_asset.is_file()
            or sha256_file(public_asset) != str(blinded.get("image_sha256") or "")
            or not original_asset.is_file()
            or sha256_file(original_asset) != str(original.get("image_sha256") or "")
        ):
            raise ValueError(f"{blind_id}: private binding asset hashes do not verify")
        if public_asset.suffix.casefold() != ".png" or _png_contains_metadata(public_asset):
            raise ValueError(f"{blind_id}: blinded public asset contains source metadata")
        expected_pixels = str(mapping.get("decoded_pixel_sha256") or "")
        if (
            not re.fullmatch(r"[0-9a-f]{64}", expected_pixels)
            or decoded_pixel_sha256(str(public_asset)) != expected_pixels
            or decoded_pixel_sha256(str(original_asset)) != expected_pixels
        ):
            raise ValueError(f"{blind_id}: blinded and original decoded pixels differ")
        by_blind_id[blind_id] = mapping
        by_original_key[key] = mapping

    consensus_by_key = {
        (str(row.get("model")), str(row.get("prompt_id")), str(row.get("seed"))): row
        for row in annotations
    }
    if len(consensus_by_key) != len(annotations) or set(consensus_by_key) != set(by_original_key):
        raise ValueError("private blinding binding sample set differs from consensus annotations")
    for key, annotation in consensus_by_key.items():
        original = by_original_key[key]["original_identity"]
        if (
            str(annotation.get("run_id")) != str(original.get("run_id"))
            or str(annotation.get("image_sha256") or "").casefold()
            != str(original.get("image_sha256") or "").casefold()
            or artifact_path(str(annotation.get("image_path") or "")).resolve()
            != artifact_path(str(original.get("image_path") or "")).resolve()
        ):
            raise ValueError(f"{key}: consensus identity differs from private blinding binding")

    assignments = binding.get("reviewer_assignments")
    if not isinstance(assignments, list) or len(assignments) < 2:
        raise ValueError("private blinding binding lacks reviewer assignments")
    assignment_map: dict[str, str] = {}
    for assignment in assignments:
        assignment_id = str((assignment or {}).get("reviewer_assignment_id") or "")
        reviewer_id = str((assignment or {}).get("reviewer_id") or "").strip()
        if not assignment_id or not reviewer_id or assignment_id in assignment_map:
            raise ValueError("private blinding binding has an invalid reviewer assignment")
        assignment_map[assignment_id] = reviewer_id

    agreement_report = json.loads(agreement_report_path.read_text(encoding="utf-8"))
    reviewer_inputs = agreement_report.get("reviewer_inputs")
    if not isinstance(reviewer_inputs, list) or len(reviewer_inputs) < 2:
        raise ValueError("agreement report lacks reviewer inputs for blinding verification")
    binding_sha256 = sha256_file(binding_path)
    observed_assignments: set[str] = set()
    for reviewer in reviewer_inputs:
        reviewer_path = artifact_path(str((reviewer or {}).get("path") or ""))
        reviewer_id = str((reviewer or {}).get("reviewer_id") or "").strip()
        rows = read_jsonl(reviewer_path)
        observed_blind_ids: set[str] = set()
        assignment_ids: set[str] = set()
        for row in rows:
            blind_id = str(row.get("blind_sample_id") or "")
            mapping = by_blind_id.get(blind_id)
            if mapping is None or blind_id in observed_blind_ids:
                raise ValueError("reviewer rows do not match unique private binding samples")
            observed_blind_ids.add(blind_id)
            assignment_ids.add(str(row.get("reviewer_assignment_id") or ""))
            original = mapping["original_identity"]
            for field in ("run_id", "model", "prompt_id", "seed", "image_sha256"):
                if str(row.get(field)) != str(original.get(field)):
                    raise ValueError(f"{blind_id}: unblinded reviewer identity differs from binding")
            if (
                artifact_path(str(row.get("image_path") or "")).resolve()
                != artifact_path(str(original.get("image_path") or "")).resolve()
                or row.get("blinding_package_id") != binding.get("package_id")
                or str(row.get("unblinding_binding_sha256") or "").casefold()
                != binding_sha256
                or row.get("review_contract_sha256")
                != mapping.get("review_contract_sha256")
                or row.get("blinding_implementation_sha256")
                != BLINDING_IMPLEMENTATION_SHA256
                or row.get("unblinding_implementation_sha256")
                != UNBLINDING_IMPLEMENTATION_SHA256
            ):
                raise ValueError(f"{blind_id}: reviewer row is not bound to the private mapping")
        if observed_blind_ids != set(by_blind_id) or len(assignment_ids) != 1:
            raise ValueError("reviewer file is incomplete or uses multiple assignments")
        assignment_id = next(iter(assignment_ids))
        if assignment_map.get(assignment_id) != reviewer_id:
            raise ValueError("reviewer assignment differs from private binding")
        observed_assignments.add(assignment_id)
    if len(observed_assignments) != len(reviewer_inputs):
        raise ValueError("official reviewers do not use distinct private assignments")
    return {
        "blinding_binding_verified": True,
        "blinding_binding": str(binding_path.resolve()),
        "blinding_binding_sha256": binding_sha256,
        "blinding_samples_verified": len(by_blind_id),
        "blinding_reviewer_assignments_verified": len(observed_assignments),
        "blinding_assets_metadata_scrubbed": True,
        "blinding_implementation_sha256": BLINDING_IMPLEMENTATION_SHA256,
        "unblinding_implementation_sha256": UNBLINDING_IMPLEMENTATION_SHA256,
    }


@lru_cache(maxsize=1)
def agreement_module() -> Any:
    """Load the canonical agreement implementation for independent recomputation."""

    path = Path(__file__).resolve().with_name("measure_annotation_agreement.py")
    spec = importlib.util.spec_from_file_location(
        "draw2explain_measure_annotation_agreement_for_score", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load agreement implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _annotation_decisions(row: dict[str, Any]) -> dict[str, Any]:
    """Return the human judgments that an official consensus may not rewrite silently."""

    decisions: dict[str, Any] = {}
    for field in ("gates", "likert", *(
        "component_presence",
        "relation_correctness",
        "functional_path_correctness",
        "callout_grounding",
        "plate_requirement_presence",
        "forbidden_presence",
    )):
        values = row.get(field) or {}
        if isinstance(values, dict):
            for name, value in values.items():
                decisions[f"{field}.{name}"] = value
    decisions["recognized_labels"] = tuple(
        sorted(normalize_label(value) for value in row.get("recognized_labels") or [])
    )
    decisions["critical_error_categories"] = tuple(
        sorted(str(value) for value in row.get("critical_error_categories") or [])
    )
    decisions["critical_errors"] = tuple(
        sorted(
            " ".join(str(value).casefold().split())
            for value in row.get("critical_errors") or []
        )
    )
    return decisions


def verify_consensus_adjudication(
    consensus_rows: list[dict[str, Any]],
    reviewer_row_sets: list[dict[tuple[str, str, str], dict[str, Any]]],
    reviewer_ids: list[str],
) -> dict[str, Any]:
    """Bind the scored consensus to the raw reviews and declared adjudication.

    Agreement alone is insufficient: without this check a consensus file could
    silently replace judgments on which all reviewers agreed.  Unanimous raw
    decisions are immutable.  Every actual disagreement must be explicitly
    listed and resolved in a blinded, traceable consensus row.
    """

    if len(reviewer_row_sets) < 2:
        raise ValueError("official consensus requires at least two raw reviewer sets")
    expected_reviewer_ids = set(reviewer_ids)
    consensus_by_key = {
        (str(row.get("model")), str(row.get("prompt_id")), str(row.get("seed"))): row
        for row in consensus_rows
    }
    expected_keys = set(consensus_by_key)
    if any(set(rows) != expected_keys for rows in reviewer_row_sets):
        raise ValueError("raw reviewer sample keys differ from the scored consensus")

    adjudicator_ids: set[str] = set()
    disputed_decisions = 0
    unanimous_decisions = 0
    for key in sorted(expected_keys):
        consensus = consensus_by_key[key]
        if consensus.get("annotation_role") != "adjudicated_consensus":
            raise ValueError(
                f"{key}: official consensus requires annotation_role=adjudicated_consensus"
            )
        if consensus.get("adjudication_status") != "complete":
            raise ValueError(
                f"{key}: official consensus requires adjudication_status=complete"
            )
        if consensus.get("blinding_confirmed") is not True:
            raise ValueError(f"{key}: consensus adjudication was not confirmed blinded")
        adjudicator_id = str(consensus.get("adjudicator_id") or "").strip()
        if not adjudicator_id:
            raise ValueError(f"{key}: official consensus requires adjudicator_id")
        if consensus.get("adjudicator_type") != "human":
            raise ValueError(f"{key}: official consensus requires adjudicator_type=human")
        if adjudicator_id in expected_reviewer_ids:
            raise ValueError(f"{key}: adjudicator must be distinct from raw reviewers")
        adjudicator_ids.add(adjudicator_id)
        source_reviewer_ids = consensus.get("source_reviewer_ids")
        if (
            not isinstance(source_reviewer_ids, list)
            or any(
                not isinstance(value, str) or not value.strip()
                for value in source_reviewer_ids
            )
        ):
            raise ValueError(
                f"{key}: source_reviewer_ids do not match the verified raw reviewers"
            )
        normalized_source_reviewer_ids = [
            value.strip() for value in source_reviewer_ids
        ]
        if (
            len(normalized_source_reviewer_ids)
            != len(set(normalized_source_reviewer_ids))
            or set(normalized_source_reviewer_ids) != expected_reviewer_ids
        ):
            raise ValueError(
                f"{key}: source_reviewer_ids do not match the verified raw reviewers"
            )
        declared_fields = consensus.get("adjudicated_fields")
        if not isinstance(declared_fields, list) or any(
            not isinstance(value, str) or not value.strip()
            for value in declared_fields
        ):
            raise ValueError(f"{key}: adjudicated_fields must be a list of field paths")
        if len(declared_fields) != len(set(declared_fields)):
            raise ValueError(f"{key}: adjudicated_fields contains duplicates")

        reviewer_decisions = [
            _annotation_decisions(rows[key]) for rows in reviewer_row_sets
        ]
        consensus_decisions = _annotation_decisions(consensus)
        decision_fields = set(consensus_decisions)
        if any(set(values) != decision_fields for values in reviewer_decisions):
            raise ValueError(f"{key}: reviewer and consensus decision fields differ")
        disagreements: set[str] = set()
        for field in sorted(decision_fields):
            values = [review[field] for review in reviewer_decisions]
            if all(value == values[0] for value in values[1:]):
                unanimous_decisions += 1
                if consensus_decisions[field] != values[0]:
                    raise ValueError(
                        f"{key}: consensus silently overrides unanimous decision {field}"
                    )
            else:
                disagreements.add(field)
                disputed_decisions += 1
        if set(declared_fields) != disagreements:
            missing = sorted(disagreements - set(declared_fields))
            extra = sorted(set(declared_fields) - disagreements)
            raise ValueError(
                f"{key}: adjudicated_fields do not exactly match reviewer disagreements; "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        if disagreements and not str(consensus.get("adjudication_notes") or "").strip():
            raise ValueError(f"{key}: disputed decisions require adjudication_notes")

    return {
        "consensus_adjudication_verified": True,
        "consensus_rows": len(consensus_rows),
        "consensus_adjudicator_ids": sorted(adjudicator_ids),
        "unanimous_decisions_locked": unanimous_decisions,
        "disputed_decisions_adjudicated": disputed_decisions,
    }


def verify_agreement_report(
    path: Path,
    annotations: list[dict[str, Any]],
    *,
    enforce_reliability: bool = False,
) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema_version") != "draw2explain_annotation_agreement_v1":
        raise ValueError("invalid annotation-agreement report schema")
    reviewer_inputs = report.get("reviewer_inputs")
    if not isinstance(reviewer_inputs, list) or len(reviewer_inputs) < 2:
        raise ValueError("official scoring requires at least two reviewer inputs")
    expected_key_hash = sample_key_sha256(annotations)
    expected_artifact_hash = sample_artifact_sha256(annotations) if enforce_reliability else None
    reviewer_paths: set[Path] = set()
    ordered_reviewer_paths: list[Path] = []
    reviewer_row_sets: list[dict[tuple[str, str, str], dict[str, Any]]] = []
    reviewer_ids: list[str] = []
    reviewer_assignment_ids: list[str] = []
    reviewer_binding_hashes: list[str] = []
    all_blinding_confirmed = True
    consensus_by_key = {
        (str(row.get("model")), str(row.get("prompt_id")), str(row.get("seed"))): row
        for row in annotations
    }
    for reviewer in reviewer_inputs:
        if not isinstance(reviewer, dict):
            raise ValueError("invalid reviewer input in annotation-agreement report")
        reviewer_path = artifact_path(str(reviewer.get("path") or ""))
        if reviewer_path.resolve() in reviewer_paths:
            raise ValueError("annotation-agreement report repeats a reviewer file")
        reviewer_paths.add(reviewer_path.resolve())
        if not reviewer_path.is_file():
            raise ValueError(f"reviewer annotation file is missing: {reviewer_path}")
        ordered_reviewer_paths.append(reviewer_path.resolve())
        if sha256_file(reviewer_path) != str(reviewer.get("sha256") or ""):
            raise ValueError(f"reviewer annotation hash mismatch: {reviewer_path}")
        if int(reviewer.get("samples") or -1) != len(annotations):
            raise ValueError("reviewer annotation count differs from consensus annotations")
        if str(reviewer.get("sample_key_sha256") or "") != expected_key_hash:
            raise ValueError("reviewer sample keys differ from consensus annotations")
        if enforce_reliability and str(
            reviewer.get("sample_artifact_sha256") or ""
        ) != expected_artifact_hash:
            raise ValueError(
                "reviewer image hashes differ from consensus annotations"
            )
        reviewer_id = str(reviewer.get("reviewer_id") or "").strip()
        if reviewer_id:
            reviewer_ids.append(reviewer_id)
        if reviewer.get("blinding_confirmed") is not True:
            all_blinding_confirmed = False
        if enforce_reliability:
            reviewer_rows = read_jsonl(reviewer_path)
            binding_hashes = {
                str(row.get("unblinding_binding_sha256") or "").casefold()
                for row in reviewer_rows
            }
            assignment_ids = {
                str(row.get("reviewer_assignment_id") or "")
                for row in reviewer_rows
            }
            package_ids = {
                str(row.get("blinding_package_id") or "") for row in reviewer_rows
            }
            if (
                len(binding_hashes) != 1
                or not re.fullmatch(r"[0-9a-f]{64}", next(iter(binding_hashes), ""))
            ):
                raise ValueError(
                    "official reviewer file lacks one valid unblinding binding hash"
                )
            if len(assignment_ids) != 1 or not next(iter(assignment_ids), ""):
                raise ValueError(
                    "official reviewer file lacks one reviewer assignment ID"
                )
            if len(package_ids) != 1 or not next(iter(package_ids), ""):
                raise ValueError("official reviewer file lacks one blinding package ID")
            if any(
                row.get("blinding_asset_mode") != "normalize"
                or row.get("blinding_metadata_scrubbed") is not True
                for row in reviewer_rows
            ):
                raise ValueError(
                    "official reviewers must use metadata-scrubbed normalized assets"
                )
            reviewer_binding_hashes.append(next(iter(binding_hashes)))
            reviewer_assignment_ids.append(next(iter(assignment_ids)))
            reviewer_row_sets.append(
                {
                    (
                        str(row.get("model")),
                        str(row.get("prompt_id")),
                        str(row.get("seed")),
                    ): row
                    for row in reviewer_rows
                }
            )
            for reviewer_row in reviewer_rows:
                key = (
                    str(reviewer_row.get("model")),
                    str(reviewer_row.get("prompt_id")),
                    str(reviewer_row.get("seed")),
                )
                consensus = consensus_by_key.get(key)
                if consensus is None:
                    raise ValueError(f"reviewer annotation has no consensus sample: {key}")
                if str(reviewer_row.get("annotator_id") or "").strip() != reviewer_id:
                    raise ValueError(f"{key}: reviewer_id does not match annotation rows")
                if reviewer_row.get("annotator_type") != "human":
                    raise ValueError(f"{key}: official reviewer must have annotator_type=human")
                if reviewer_row.get("blinding_confirmed") is not True:
                    raise ValueError(f"{key}: reviewer annotation is not blinded")
                if reviewer_row.get("annotation_role") != "reviewer":
                    raise ValueError(f"{key}: raw annotation role must be reviewer")
                if not re.fullmatch(
                    r"[0-9a-f]{64}",
                    str(reviewer_row.get("review_contract_sha256") or "").casefold(),
                ):
                    raise ValueError(f"{key}: review contract binding is missing")
                pseudo_prompt = {
                    "id": key[1],
                    "required_components": list(
                        (consensus.get("component_presence") or {}).keys()
                    ),
                    "required_relations": list(
                        (consensus.get("relation_correctness") or {}).keys()
                    ),
                    "functional_paths": list(
                        (consensus.get("functional_path_correctness") or {}).keys()
                    ),
                    "required_labels": list(
                        (consensus.get("callout_grounding") or {}).keys()
                    ),
                    "plate_requirements": list(
                        (consensus.get("plate_requirement_presence") or {}).keys()
                    ),
                    "forbidden": list(
                        (consensus.get("forbidden_presence") or {}).keys()
                    ),
                }
                validate_annotation(
                    pseudo_prompt,
                    reviewer_row,
                    require_forbidden_audit=True,
                    require_error_taxonomy=True,
                    require_complete_status=True,
                )
                for field in (
                    "component_presence",
                    "relation_correctness",
                    "functional_path_correctness",
                    "callout_grounding",
                    "plate_requirement_presence",
                    "forbidden_presence",
                ):
                    if set((reviewer_row.get(field) or {}).keys()) != set(
                        (consensus.get(field) or {}).keys()
                    ):
                        raise ValueError(
                            f"{key}: reviewer {field} keys differ from consensus contract"
                        )
    if enforce_reliability and (
        len(reviewer_ids) != len(reviewer_inputs)
        or len(set(reviewer_ids)) != len(reviewer_ids)
    ):
        raise ValueError(
            "official scoring requires a distinct, consistent reviewer_id for every reviewer file"
        )
    if enforce_reliability and (
        len(set(reviewer_binding_hashes)) != 1
        or len(set(reviewer_assignment_ids)) != len(reviewer_inputs)
    ):
        raise ValueError(
            "official reviewers must share one private binding and use distinct assignments"
        )
    if enforce_reliability and not all_blinding_confirmed:
        raise ValueError(
            "official scoring requires blinding_confirmed=true for every reviewer file"
        )
    comparisons = report.get("pairwise_comparisons")
    expected_comparisons = len(reviewer_inputs) * (len(reviewer_inputs) - 1) // 2
    if not isinstance(comparisons, list) or len(comparisons) != expected_comparisons:
        raise ValueError("annotation-agreement report lacks all reviewer pairs")
    if any(int(item.get("samples") or -1) != len(annotations) for item in comparisons):
        raise ValueError("annotation-agreement comparison has incomplete sample coverage")
    if enforce_reliability:
        recomputed = agreement_module().measure(ordered_reviewer_paths)
        if comparisons != recomputed.get("pairwise_comparisons"):
            raise ValueError(
                "annotation-agreement metrics do not reproduce from the hash-bound reviewer files"
            )
    reliability_failures: list[str] = []
    gate_agreements: list[float] = []
    atomic_agreements: list[float] = []
    likert_kappas: list[float] = []
    for comparison in comparisons:
        metrics = comparison.get("metrics")
        if not isinstance(metrics, dict):
            if enforce_reliability:
                reliability_failures.append("pairwise comparison lacks decision metrics")
            continue
        pair_name = f"{comparison.get('left')} vs {comparison.get('right')}"
        if enforce_reliability:
            required_metric_names = {
                *(f"gate.{name}" for name in GATE_NAMES),
                *(f"likert.{name}" for name in LIKERT_NAMES),
            }
            missing_metrics = sorted(required_metric_names - set(metrics))
            if missing_metrics:
                reliability_failures.append(
                    f"{pair_name} lacks required reliability metrics: {missing_metrics}"
                )
        for name, metric in metrics.items():
            if not isinstance(metric, dict) or int(metric.get("decisions") or 0) <= 0:
                continue
            exact = metric.get("exact_agreement")
            if not isinstance(exact, (int, float)):
                reliability_failures.append(f"{pair_name} {name} lacks exact agreement")
                continue
            exact = float(exact)
            if name.startswith("gate."):
                gate_agreements.append(exact)
                if exact < OFFICIAL_MIN_GATE_EXACT_AGREEMENT:
                    reliability_failures.append(
                        f"{pair_name} {name} exact agreement {exact:.3f} < "
                        f"{OFFICIAL_MIN_GATE_EXACT_AGREEMENT:.2f}"
                    )
            elif name.startswith("likert."):
                kappa = metric.get("quadratic_weighted_kappa")
                if isinstance(kappa, (int, float)):
                    likert_kappas.append(float(kappa))
                    if float(kappa) < OFFICIAL_MIN_LIKERT_QWK:
                        reliability_failures.append(
                            f"{pair_name} {name} QWK {float(kappa):.3f} < "
                            f"{OFFICIAL_MIN_LIKERT_QWK:.2f}"
                        )
                elif exact < 0.90:
                    reliability_failures.append(
                        f"{pair_name} {name} has undefined QWK and exact agreement "
                        f"{exact:.3f} < 0.90"
                    )
            else:
                atomic_agreements.append(exact)
                if exact < OFFICIAL_MIN_ATOMIC_EXACT_AGREEMENT:
                    reliability_failures.append(
                        f"{pair_name} {name} exact agreement {exact:.3f} < "
                        f"{OFFICIAL_MIN_ATOMIC_EXACT_AGREEMENT:.2f}"
                    )
    if enforce_reliability and reliability_failures:
        raise ValueError(
            "annotation agreement does not meet the official reliability floor: "
            + "; ".join(reliability_failures[:8])
        )
    consensus_integrity = (
        verify_consensus_adjudication(
            annotations, reviewer_row_sets, reviewer_ids
        )
        if enforce_reliability
        else {
            "consensus_adjudication_verified": False,
            "consensus_rows": None,
            "consensus_adjudicator_ids": [],
            "unanimous_decisions_locked": None,
            "disputed_decisions_adjudicated": None,
        }
    )
    return {
        "agreement_report_verified": True,
        "agreement_report": str(path.resolve()),
        "agreement_report_sha256": sha256_file(path),
        "reviewer_count": len(reviewer_inputs),
        "reviewer_ids": reviewer_ids,
        "reviewer_blinding_confirmed": all_blinding_confirmed,
        "reviewer_blinding_chain_verified": enforce_reliability,
        "human_review_attestations_verified": enforce_reliability,
        "reviewer_binding_sha256": (
            reviewer_binding_hashes[0] if reviewer_binding_hashes else None
        ),
        "reviewer_assignment_ids": reviewer_assignment_ids,
        "reviewer_metadata_scrubbed": bool(enforce_reliability),
        "reviewed_samples_per_reviewer": len(annotations),
        "reviewer_sample_key_sha256": expected_key_hash,
        "reviewer_sample_artifact_sha256": expected_artifact_hash,
        "agreement_metrics_recomputed": enforce_reliability,
        "reliability_thresholds_enforced": enforce_reliability,
        "minimum_gate_exact_agreement": min(gate_agreements) if gate_agreements else None,
        "minimum_atomic_exact_agreement": min(atomic_agreements) if atomic_agreements else None,
        "minimum_likert_quadratic_weighted_kappa": min(likert_kappas) if likert_kappas else None,
        "reliability_failures": reliability_failures,
        **consensus_integrity,
    }


def verify_run_manifests(
    prompts: dict[str, dict[str, Any]],
    annotations: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
    *,
    minimum_image_side: int = 1,
    require_reproducible_metadata: bool = False,
) -> dict[str, Any]:
    completed: dict[tuple[str, str, str], dict[str, Any]] = {}
    output_keys_by_hash: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    output_formats: Counter[str] = Counter()
    output_widths: list[int] = []
    output_heights: list[int] = []
    model_revisions: dict[str, set[str]] = defaultdict(set)
    reference_hashes = {
        str(prompt.get("reference_image_sha256") or "").casefold()
        for prompt in prompts.values()
        if str(prompt.get("reference_image_sha256") or "")
    }
    for row in manifest_rows:
        if row.get("status") != "complete":
            continue
        model = str(row.get("model_id") or row.get("model") or "").strip()
        prompt_id = str(row.get("prompt_id") or "").strip()
        seed_value = first_present(
            row.get("seed_requested"), row.get("seed_returned"), row.get("seed")
        )
        seed = "" if seed_value is None else str(seed_value)
        key = (model, prompt_id, seed)
        if not model or not prompt_id or not seed:
            raise ValueError(f"run manifest has an incomplete key: {key}")
        if require_reproducible_metadata:
            revision = str(row.get("model_revision") or "").casefold()
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError(f"{key}: official run requires a pinned 40-hex model_revision")
            model_revisions[model].add(revision)
            if row.get("prompt_enhancement") is not False or str(
                row.get("rewritten_prompt") or ""
            ):
                raise ValueError(f"{key}: official run requires prompt enhancement disabled")
            if not str(row.get("provider") or "").strip():
                raise ValueError(f"{key}: official run requires provider metadata")
            for field in ("width_requested", "height_requested"):
                if not isinstance(row.get(field), int) or int(row[field]) < minimum_image_side:
                    raise ValueError(
                        f"{key}: official run requires a valid {field}"
                    )
            for field in ("latency_seconds", "cost_usd"):
                value = row.get(field)
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    or float(value) < 0
                ):
                    raise ValueError(
                        f"{key}: official run requires a finite nonnegative {field}"
                    )
            for field in ("generation_parameters", "software_environment", "hardware"):
                value = row.get(field)
                if not isinstance(value, dict) or not value:
                    raise ValueError(
                        f"{key}: official run requires nonempty {field} metadata"
                    )
        if key in completed:
            raise ValueError(f"duplicate completed run-manifest key: {key}")
        if prompt_id not in prompts:
            raise ValueError(f"run manifest references unknown prompt_id: {prompt_id}")
        prompt_text = str(row.get("original_prompt") or "")
        expected_text = str(prompts[prompt_id]["generation_prompt"])
        if prompt_text != expected_text:
            raise ValueError(f"{key}: run-manifest prompt differs from benchmark prompt")
        expected_prompt_hash = hashlib.sha256(expected_text.encode("utf-8")).hexdigest()
        if row.get("prompt_sha256") != expected_prompt_hash:
            raise ValueError(f"{key}: prompt_sha256 mismatch")
        output_path = artifact_path(str(row.get("output_path") or ""))
        if not output_path.is_file():
            raise ValueError(f"{key}: output file is missing: {output_path}")
        try:
            image_metadata = verified_image_metadata(
                str(output_path.resolve()), minimum_image_side
            )
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        output_hash = sha256_file(output_path)
        if row.get("output_sha256") != output_hash:
            raise ValueError(f"{key}: output_sha256 mismatch")
        completed[key] = row
        output_keys_by_hash[output_hash].append(key)
        output_formats[image_metadata["format"]] += 1
        output_widths.append(int(image_metadata["width"]))
        output_heights.append(int(image_metadata["height"]))

    annotation_keys: set[tuple[str, str, str]] = set()
    for annotation in annotations:
        key = (
            str(annotation["model"]),
            str(annotation["prompt_id"]),
            str(annotation["seed"]),
        )
        if key not in completed:
            raise ValueError(f"annotation has no matching verified run-manifest row: {key}")
        annotation_path = artifact_path(str(annotation["image_path"])).resolve()
        manifest_path = artifact_path(str(completed[key]["output_path"])).resolve()
        if annotation_path != manifest_path:
            raise ValueError(f"{key}: annotation and run-manifest image paths differ")
        annotation_hash = annotation.get("image_sha256")
        if annotation_hash is not None and str(annotation_hash) != str(completed[key]["output_sha256"]):
            raise ValueError(f"{key}: annotation image_sha256 mismatch")
        annotation_keys.add(key)
    duplicate_output_groups = [
        {"output_sha256": digest, "sample_keys": [list(key) for key in keys]}
        for digest, keys in sorted(output_keys_by_hash.items())
        if len(keys) > 1
    ]
    cross_prompt_duplicate_groups = [
        group
        for group in duplicate_output_groups
        if len({key[1] for key in group["sample_keys"]}) > 1
    ]
    reference_copy_groups = [
        {"output_sha256": digest, "sample_keys": [list(key) for key in keys]}
        for digest, keys in sorted(output_keys_by_hash.items())
        if digest.casefold() in reference_hashes
    ]
    if require_reproducible_metadata:
        inconsistent = sorted(
            model for model, revisions in model_revisions.items() if len(revisions) != 1
        )
        if inconsistent:
            raise ValueError(
                f"official run uses inconsistent model revisions: {inconsistent}"
            )
    return {
        "run_manifest_verified": True,
        "completed_runs": len(completed),
        "annotated_runs": len(annotation_keys),
        "completed_runs_without_annotations": len(set(completed) - annotation_keys),
        "prompt_hashes_verified": True,
        "output_hashes_verified": True,
        "output_images_decoded": True,
        "output_image_validation": {
            "metadata_probe": "ffprobe",
            "strict_frame_decoder": "ffmpeg",
            "reject_decoder_error_stderr": True,
        },
        "minimum_required_image_side": minimum_image_side,
        "output_formats": dict(sorted(output_formats.items())),
        "minimum_output_width": min(output_widths) if output_widths else None,
        "minimum_output_height": min(output_heights) if output_heights else None,
        "unique_completed_output_hashes": len(output_keys_by_hash),
        "duplicate_output_hash_groups": len(duplicate_output_groups),
        "cross_prompt_duplicate_output_hash_groups": len(
            cross_prompt_duplicate_groups
        ),
        "cross_prompt_duplicate_outputs": cross_prompt_duplicate_groups,
        "reference_copy_hash_groups": len(reference_copy_groups),
        "reference_copy_outputs": reference_copy_groups,
        "reproducible_generation_metadata_verified": require_reproducible_metadata,
        "model_revisions": {
            model: next(iter(revisions))
            for model, revisions in sorted(model_revisions.items())
        },
    }


def coverage_report(
    prompts: dict[str, dict[str, Any]],
    annotations: list[dict[str, Any]],
    expected_seeds: list[str],
    expected_models: list[str] | None = None,
) -> dict[str, Any]:
    by_model: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for annotation in annotations:
        key = (str(annotation["prompt_id"]), str(annotation["seed"]))
        model = str(annotation["model"])
        if key in by_model[model]:
            raise ValueError(f"duplicate annotation sample for {model}: {key}")
        by_model[model].add(key)
    for model in expected_models or []:
        by_model[str(model)]
    result: dict[str, Any] = {}
    for model, observed in sorted(by_model.items()):
        observed_seeds = sorted({seed for _, seed in observed})
        seeds = expected_seeds or observed_seeds
        expected = {(prompt_id, seed) for prompt_id in prompts for seed in seeds}
        missing = sorted(expected - observed)
        result[model] = {
            "observed_samples": len(observed),
            "observed_prompts": len({prompt_id for prompt_id, _ in observed}),
            "observed_seeds": observed_seeds,
            "expected_samples": len(expected),
            "coverage_fraction": round(len(observed & expected) / len(expected), 4) if expected else 1.0,
            "missing_count": len(missing),
            "missing_prompt_seed_pairs": [
                {"prompt_id": prompt_id, "seed": seed} for prompt_id, seed in missing
            ],
        }
    return result


def markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Draw2Explain benchmark results",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "| Model | n | Completion | Prompt macro (95% CI) | Domain macro | Family macro | Median | Worst quartile | Gate pass | Useful ≥L3 | HQ ≥L4 | Target met | Critical error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, stats in sorted(summary["models"].items(), key=lambda item: -item[1]["mean_score"]):
        lines.append(
            f"| {model} | {stats['samples']} | {stats['generation_completion_rate']:.1%} | "
            f"{stats['mean_score']:.1f} "
            f"[{stats['mean_score_bootstrap_95_ci'][0]:.1f}, {stats['mean_score_bootstrap_95_ci'][1]:.1f}] | "
            f"{stats['domain_macro_mean_score']:.1f} | "
            f"{stats['source_family_macro_mean_score']:.1f} | "
            f"{stats['median_score']:.1f} | "
            f"{stats['worst_quartile_mean']:.1f} | {stats['hard_gate_pass_rate']:.1%} | "
            f"{stats['useful_rate_level_3_plus']:.1%} | {stats['hq_rate_level_4_plus']:.1%} | "
            f"{stats['target_met_rate']:.1%} | {stats['critical_error_rate']:.1%} |"
        )
    lines.extend(
        [
            "",
            "Quality scores do not include cost or latency. Seeds are averaged within a prompt before resampling; reports include both prompt and complete-source-family cluster bootstrap intervals.",
            "",
            "## Model diagnostics",
        ]
    )
    for model, stats in sorted(summary["models"].items(), key=lambda item: -item[1]["mean_score"]):
        lines.extend(
            [
                "",
                f"### {model}",
                "",
                f"Coverage: {stats['prompt_coverage']}/{summary['prompt_count']} prompts; "
                f"forbidden audit: {stats['forbidden_audit_coverage']:.1%}; "
                f"critical errors/image: {stats['critical_errors_per_image']:.3f}.",
                "",
                f"Text: label precision {stats['mean_label_precision']:.3f} and recall "
                f"{stats['mean_label_recall']:.3f}." if stats["mean_label_precision"] is not None else "Text: no label-bearing cases were applicable.",
                "",
                "| Dimension | Mean | Applicability |",
                "|---|---:|---:|",
            ]
        )
        for name in WEIGHTS:
            value = stats["dimension_means"][name]
            rendered = "n/a" if value is None else f"{value:.3f}"
            lines.append(
                f"| {name} | {rendered} | {stats['dimension_applicability'][name]:.1%} |"
            )
        lines.extend(
            [
                "",
                "| Benchmark suite | n | Mean | Gate pass | Useful >=L3 | HQ >=L4 |",
                "|---|---:|---:|---:|---:|---:|",
                *[
                    f"| {suite} | {slice_stats['samples']} | "
                    f"{slice_stats['mean_score']:.1f} | "
                    f"{slice_stats['hard_gate_pass_rate']:.1%} | "
                    f"{slice_stats['useful_rate_level_3_plus']:.1%} | "
                    f"{slice_stats['hq_rate_level_4_plus']:.1%} |"
                    for suite, slice_stats in stats["by_suite"].items()
                ],
                "",
                f"Latency: p50 {stats['latency_seconds_p50']} s; p95 {stats['latency_seconds_p95']} s. "
                f"Cost total/mean: {stats['cost_usd_total']} / {stats['cost_usd_mean']} USD.",
            ]
        )
        if stats.get("by_canonical_slice"):
            lines.extend(
                [
                    "",
                    "| Canonical object family | Prompts | Families | Mean | Stable quantitative slice |",
                    "|---|---:|---:|---:|---:|",
                    *[
                        f"| {name} | {slice_stats['prompts']} | "
                        f"{slice_stats['source_families']} | "
                        f"{slice_stats['mean_score']:.1f} | "
                        f"{'yes' if slice_stats['stable_quantitative_reporting_ready'] else 'no'} |"
                        for name, slice_stats in stats["by_canonical_slice"].items()
                    ],
                ]
            )
    if summary.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in summary["warnings"])
    lines.extend(
        [
            "",
            "The JSON report also contains per-domain, canonical object-family, difficulty, target-level and locale slices, gate-specific rates, seed stability, critical-error categories, run integrity, completeness, and paired comparisons.",
            "",
        ]
    )
    return "\n".join(lines)


def path_argument(value: str) -> Path:
    return Path(value).expanduser().resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=path_argument, default=DEFAULT_PROMPTS)
    parser.add_argument("--annotations", type=path_argument, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--json-out", type=path_argument, default=DEFAULT_JSON)
    parser.add_argument("--markdown-out", type=path_argument, default=DEFAULT_MARKDOWN)
    parser.add_argument("--scored-out", type=path_argument, default=DEFAULT_SCORED)
    parser.add_argument(
        "--run-manifest",
        action="append",
        type=path_argument,
        default=[],
        help="Verify prompt and output hashes against one or more generation manifests.",
    )
    parser.add_argument(
        "--expected-seeds",
        nargs="*",
        default=[],
        help="Expected seed values for completeness auditing, for example 0 1 2.",
    )
    parser.add_argument(
        "--expected-model",
        action="append",
        default=[],
        help="Model identifier expected even if its annotation file is empty; repeat as needed.",
    )
    parser.add_argument(
        "--strict-completeness",
        action="store_true",
        help="Fail if any model is missing an expected prompt/seed pair.",
    )
    parser.add_argument(
        "--score-missing-as-zero",
        action="store_true",
        help=(
            "Add an explicit zero-score row for every missing expected "
            "model/prompt/seed generation instead of dropping failures."
        ),
    )
    parser.add_argument(
        "--skip-image-check",
        action="store_true",
        help="Do not require annotation image_path files to exist.",
    )
    parser.add_argument(
        "--require-forbidden-audit",
        action="store_true",
        help="Require an explicit boolean decision for every forbidden failure.",
    )
    parser.add_argument(
        "--require-error-taxonomy",
        action="store_true",
        help="Require taxonomy categories whenever critical errors are recorded.",
    )
    parser.add_argument(
        "--agreement-report",
        type=path_argument,
        help="Hash-bound agreement report produced from at least two blinded reviewer files.",
    )
    parser.add_argument(
        "--blinding-binding",
        type=path_argument,
        help=(
            "Private binding produced by make_blinded_review_package.py. Required for "
            "official scoring and never distributed to reviewers."
        ),
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help=(
            "Enforce the publication protocol: frozen 312-case full or 96-case held-out suite, "
            "frozen seeds 0/1/2, expected model IDs, hash-verified run manifests, "
            "missing generations scored as zero, complete annotations, full forbidden/error "
            "audits, and a two-reviewer agreement report."
        ),
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    args = parser.parse_args(argv)

    if args.bootstrap_iterations <= 0:
        raise ValueError("--bootstrap-iterations must be positive")
    if args.score_missing_as_zero and not args.expected_seeds:
        raise ValueError("--score-missing-as-zero requires --expected-seeds")
    prompt_rows = read_jsonl(args.prompts)
    prompts = validate_prompts(prompt_rows)
    prompt_suite_fingerprint = suite_fingerprint(prompt_rows)
    official_suite = OFFICIAL_SUITE_FINGERPRINTS.get(prompt_suite_fingerprint)
    annotations = read_jsonl(args.annotations)
    if args.official:
        if official_suite is None:
            raise ValueError(
                "official scoring requires an exact frozen 312-case full or "
                "96-case held-out prompt suite; prompt IDs, text, and contracts are fingerprinted"
            )
        if set(str(seed) for seed in args.expected_seeds) != OFFICIAL_SEEDS:
            raise ValueError("official scoring requires the frozen seed set 0 1 2")
        if len(args.expected_seeds) != len(set(str(seed) for seed in args.expected_seeds)):
            raise ValueError("official scoring does not allow duplicate --expected-seeds")
        if not args.expected_model:
            raise ValueError("official scoring requires at least one --expected-model")
        if (
            any(not str(model).strip() for model in args.expected_model)
            or len(args.expected_model) != len(set(str(model) for model in args.expected_model))
        ):
            raise ValueError("official scoring requires unique non-empty --expected-model values")
        if not args.run_manifest:
            raise ValueError("official scoring requires one or more --run-manifest files")
        if not args.score_missing_as_zero:
            raise ValueError("official scoring requires --score-missing-as-zero")
        if args.skip_image_check:
            raise ValueError("official scoring cannot use --skip-image-check")
        if args.agreement_report is None:
            raise ValueError("official scoring requires --agreement-report")
        if args.blinding_binding is None:
            raise ValueError("official scoring requires --blinding-binding")
        args.require_forbidden_audit = True
        args.require_error_taxonomy = True
        expected_models = {str(model) for model in args.expected_model}
        expected_seeds = {str(seed) for seed in args.expected_seeds}
        unexpected_models = sorted(
            {str(row.get("model")) for row in annotations} - expected_models
        )
        unexpected_seeds = sorted(
            {str(row.get("seed")) for row in annotations} - expected_seeds
        )
        if unexpected_models:
            raise ValueError(
                f"official annotations contain undeclared models: {unexpected_models}"
            )
        if unexpected_seeds:
            raise ValueError(
                f"official annotations contain undeclared seeds: {unexpected_seeds}"
            )
    run_ids = [str(annotation.get("run_id") or "") for annotation in annotations]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("annotation run_id values must be unique")
    coverage = coverage_report(
        prompts,
        annotations,
        [str(seed) for seed in args.expected_seeds],
        [str(model) for model in args.expected_model],
    )
    incomplete_models = [
        model for model, stats in coverage.items() if stats["missing_count"]
    ]
    if args.strict_completeness and incomplete_models:
        details = ", ".join(
            f"{model} ({coverage[model]['missing_count']} missing)"
            for model in incomplete_models
        )
        raise ValueError(f"incomplete benchmark coverage: {details}")
    scored = []
    for annotation in annotations:
        prompt_id = annotation.get("prompt_id")
        if prompt_id not in prompts:
            raise ValueError(f"unknown prompt_id: {prompt_id!r}")
        scored.append(
            score_annotation(
                prompts[prompt_id],
                annotation,
                check_image=not args.skip_image_check,
                minimum_image_side=256 if args.official else 1,
                require_forbidden_audit=args.require_forbidden_audit,
                require_error_taxonomy=args.require_error_taxonomy,
                require_complete_status=args.official,
            )
        )
    missing_rows = missing_score_rows(prompts, coverage) if args.score_missing_as_zero else []
    scored.extend(missing_rows)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        by_model[str(row["model"])].append(row)
    integrity: dict[str, Any] = {
        "prompt_ids_unique": True,
        "annotation_run_ids_unique": True,
        "annotation_sample_keys_unique": True,
        "annotation_images_checked": not args.skip_image_check,
        "run_manifest_verified": False,
        "prompt_suite_fingerprint": prompt_suite_fingerprint,
        "official_suite_identity": official_suite,
    }
    if args.run_manifest:
        run_rows = [row for path in args.run_manifest for row in read_jsonl(path)]
        run_integrity = verify_run_manifests(
            prompts,
            annotations,
            run_rows,
            minimum_image_side=256 if args.official else 1,
            require_reproducible_metadata=args.official,
        )
        if args.official and run_integrity["completed_runs_without_annotations"]:
            raise ValueError(
                "official scoring requires an annotation for every completed run-manifest output"
            )
        if args.official and run_integrity["duplicate_output_hash_groups"]:
            raise ValueError(
                "official scoring rejects exact output-file reuse across model/prompt/seed runs"
            )
        if args.official and run_integrity["reference_copy_hash_groups"]:
            raise ValueError(
                "official scoring rejects outputs that exactly copy a benchmark reference image"
            )
        integrity.update(run_integrity)
    if args.agreement_report is not None:
        integrity.update(
            verify_agreement_report(
                args.agreement_report,
                annotations,
                enforce_reliability=args.official,
            )
        )
    if args.blinding_binding is not None:
        if args.agreement_report is None:
            raise ValueError("--blinding-binding requires --agreement-report")
        integrity.update(
            verify_blinding_binding(
                args.blinding_binding,
                args.agreement_report,
                annotations,
                expected_prompt_fingerprint=prompt_suite_fingerprint,
                expected_run_manifest_paths=args.run_manifest,
            )
        )
    # Do not publish even an intermediate scored-row artifact until all
    # supplied run-manifest and reviewer-evidence checks have passed.  Every
    # non-missing scored row carries the SHA-256 recomputed from its image.
    write_jsonl(args.scored_out, scored)
    summary = {
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).replace(microsecond=0).isoformat(),
        "prompt_count": len(prompts),
        "prompt_suite_fingerprint": prompt_suite_fingerprint,
        "official_suite_identity": official_suite,
        "annotation_count": len(annotations),
        "missing_generations_scored_zero": len(missing_rows),
        "bootstrap_iterations": args.bootstrap_iterations,
        "models": {
            model: summarize_model(
                rows,
                total_prompt_count=len(prompts),
                bootstrap_iterations=args.bootstrap_iterations,
            )
            for model, rows in by_model.items()
        },
        "coverage": coverage,
        "integrity": integrity,
        "paired_comparisons": paired_bootstrap(
            scored, iterations=args.bootstrap_iterations
        ),
        "official_protocol": args.official,
        "artifacts": {
            "scorer": {
                "path": str(Path(__file__).resolve()),
                "sha256": SCORER_IMPLEMENTATION_SHA256,
            },
            "agreement_implementation": {
                "path": str(AGREEMENT_IMPLEMENTATION_PATH),
                "sha256": AGREEMENT_IMPLEMENTATION_SHA256,
            },
            "blinding_implementation": {
                "path": str(BLINDING_IMPLEMENTATION_PATH),
                "sha256": BLINDING_IMPLEMENTATION_SHA256,
            },
            "unblinding_implementation": {
                "path": str(UNBLINDING_IMPLEMENTATION_PATH),
                "sha256": UNBLINDING_IMPLEMENTATION_SHA256,
            },
            "prompts": {
                "path": str(args.prompts),
                "sha256": sha256_file(args.prompts),
            },
            "annotations": {
                "path": str(args.annotations),
                "sha256": sha256_file(args.annotations),
            },
            "run_manifests": [
                {"path": str(path), "sha256": sha256_file(path)}
                for path in args.run_manifest
            ],
            "agreement_report": (
                {
                    "path": str(args.agreement_report),
                    "sha256": sha256_file(args.agreement_report),
                }
                if args.agreement_report is not None
                else None
            ),
            "blinding_binding": (
                {
                    "path": str(args.blinding_binding),
                    "sha256": sha256_file(args.blinding_binding),
                }
                if args.blinding_binding is not None
                else None
            ),
            "scored_rows": {
                "path": str(args.scored_out),
                "sha256": sha256_file(args.scored_out),
                "rows": len(scored),
            },
        },
        "warnings": [],
    }
    if any(len(stats["observed_seeds"]) < 3 for stats in coverage.values()):
        summary["warnings"].append(
            "A result with fewer than three seeds is diagnostic only; use at least three seeds per prompt for ranking claims."
        )
    if any(stats["missing_count"] for stats in coverage.values()):
        summary["warnings"].append("At least one model has incomplete prompt/seed coverage.")
    if not args.run_manifest:
        summary["warnings"].append("Generation manifest and artifact hashes were not verified in this invocation.")
    if any(
        stats["forbidden_audit_coverage"] < 1.0
        for stats in summary["models"].values()
    ):
        summary["warnings"].append("Forbidden-failure audit is incomplete for at least one model.")
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.markdown_out.write_text(markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
