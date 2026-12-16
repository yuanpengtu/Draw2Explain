#!/usr/bin/env python3
"""StructPlan as a plug-in for any generator: native vs StructPlan (typeset for label-specified requests, the
generator's own plate otherwise), per judge. Writes plugplay.json.

Typeset-route ablation runs also hold the fixed reference generator's plates for requests without labels; here those
requests are always taken from the generator's own native run, so every plate in a row comes from that generator."""
import json, math, os, statistics, sys
from collections import defaultdict
from pathlib import Path

# Runs are read from benchmark/evaluate.py's local root: <eval-root>/gen__<tag>/scored_<judge>/scored_rows.jsonl,
# i.e. a run collected from gen/native/moss_image_sft has tag native__moss_image_sft.
EVAL = Path(os.environ.get("D2E_EVAL_ROOT", "work/eval"))
HELD = {json.loads(l)["id"] for l in open(os.environ.get("D2E_HELDOUT", "data/prompts_heldout_96.jsonl"))}
REF = "structplan+Qwen/Qwen-Image-2.1"
JUDGES = {"32B": "fix_qwen3_vl_32b", "v2b": "v2b_qwen3_vl_32b", "27B": "fix_qwen3_8_27b", "7B": "fix_qwen2_5_vl_7b"}
DIMS = ["object_identity", "cutaway_clarity", "component_recall", "relation_accuracy", "functional_path_accuracy",
        "label_fidelity", "callout_grounding", "technical_plausibility", "layout_legibility", "plate_completeness"]


def rows(run, judge, seeds, keep_ref=False, drop_missing=False):
    """pid -> {seed: row} for the generator's own plates. run: one tag or a tuple of tags holding disjoint seeds
    (e.g. a seed-0 run and its seeds-1,2 extension); None unless every requested seed is scored under this judge."""
    out = defaultdict(dict)
    have = set()
    for tag in (run,) if isinstance(run, str) else run:
        cands = sorted((EVAL / f"gen__{tag}").glob(f"scored_{judge}*/scored_rows.jsonl"))
        if not cands:
            continue
        for r in map(json.loads, open(cands[0])):
            if r.get("model") == "x" or int(r["seed"]) not in seeds:
                continue
            have.add(int(r["seed"]))
            if r["model"] == REF and not keep_ref:
                continue
            if drop_missing and r.get("generation_missing"):  # requests this run did not generate (scored as zero by the scorer)
                continue
            out[r["prompt_id"]][int(r["seed"])] = r
    return out if have == set(seeds) else None


def summarize(per):  # per: pid -> list of rows (seeds)
    def m(f):
        vals = [statistics.mean(f(r) for r in rs) for rs in per.values()]
        return 100 * statistics.mean(vals) if vals else float("nan")
    out = {"score": m(lambda r: r["score"]) / 100, "n": len(per),
           "cf": m(lambda r: r["critical_error_count"] == 0), "l4": m(lambda r: r["predicted_level"] >= 4)}
    for d in DIMS:
        vals = [statistics.mean(r["dimensions"][d] for r in rs if r["dimensions"].get(d) is not None)
                for rs in per.values() if any(r["dimensions"].get(d) is not None for r in rs)]
        out[d] = 100 * statistics.mean(vals) if vals else float("nan")
    return out


def paired(a, b, pids):
    diffs = [statistics.mean(r["score"] for r in b[p]) - statistics.mean(r["score"] for r in a[p]) for p in pids]
    return statistics.mean(diffs), statistics.stdev(diffs) / math.sqrt(len(diffs))


def system(native, route, judge, seeds, keep_ref_route=False):
    """native/route: run tags; route None = native only."""
    nat = rows(native, judge, seeds, keep_ref=keep_ref_route)
    if nat is None:
        return None
    if route is None:
        per = {p: list(v.values()) for p, v in nat.items() if v}
        return per
    ro = rows(route, judge, seeds, keep_ref=keep_ref_route, drop_missing=True)
    if ro is None:
        return None
    per = {}
    for p in nat:
        src = ro.get(p) if ro.get(p) else nat[p]
        per[p] = list(src.values())
    return per


SYSTEMS = [  # name, base (native) run(s), StructPlan run, seeds, route needs native fill
    ("UniGen-1.5 7B", "native__unigen15_7b", "structplan__unigen15_7b", (0, 1, 2), True),
    ("MOSS-Image", "native__moss_image_sft", "structplan__moss_image_sft", (0, 1, 2), True),
    ("Qwen-Image 2.1", "native__qwen_image_2_1", "structplan__qwen_image_2_1", (0, 1, 2), "keep"),
    ("ERNIE-Image", ("native__ernie_image_s0", "native__ernie_image_s12"), "structplan__ernie_image", (0, 1, 2), True),
    ("Lumina-Image 2.0", ("native__lumina2_s0", "native__lumina2_s12"), "structplan__lumina2", (0, 1, 2), True),
    ("PixArt-Sigma", ("native__pixart_sigma_s0", "native__pixart_sigma_s12"), "structplan__pixart_sigma", (0, 1, 2), True),
    ("Sana-1.6B", ("native__sana_1600m_s0", "native__sana_1600m_s12"), "structplan__sana_1600m", (0, 1, 2), True),
    ("Sana-1.6B + D2E adapter", ("native__sana_1600m_d2e_s0", "native__sana_1600m_d2e_s12"), "structplan__sana_1600m_d2e", (0, 1, 2), True),
    ("Gemini-3.1-Flash-Image", "native__gemini_3p1_flash_image", None, (0, 1, 2), True),
]
# seed-0 fallback for the open backbones whose seeds 1-2 are not scored yet under a judge
SEED0 = {"ERNIE-Image": ("native__ernie_image_s0", "structplan__ernie_image_s0"), "Lumina-Image 2.0": ("native__lumina2_s0", "structplan__lumina2_s0"),
         "PixArt-Sigma": ("native__pixart_sigma_s0", "structplan__pixart_sigma"), "Sana-1.6B": ("native__sana_1600m_s0", "structplan__sana_1600m"),
         "Sana-1.6B + D2E adapter": ("native__sana_1600m_d2e_s0", "structplan__sana_1600m_d2e")}
SYSTEMS_3SEED = list(SYSTEMS)


def _available(nat, sp, seeds, judge="fix_qwen3_vl_32b"):
    return rows(nat, judge, seeds) is not None and (sp is None or rows(sp, judge, seeds, drop_missing=True) is not None)


# importers (reviewer.py, ...) get the 3-seed configuration once it is scored under the primary judge, else seed 0
SYSTEMS = [(n, nat, sp, seeds, mode) if n not in SEED0 or _available(nat, sp, seeds)
           else (n, SEED0[n][0], SEED0[n][1], (0,), mode) for n, nat, sp, seeds, mode in SYSTEMS_3SEED]



def compare(name, nat, sp, seeds, mode, jd):
    keep = mode == "keep"
    a = system(nat, None, jd, seeds, keep_ref_route=keep)
    if a is None:
        return None
    b = system(nat, sp, jd, seeds, keep_ref_route=keep) if sp else a
    if b is None:
        return {"base": summarize(a), "seeds": list(seeds)}
    pids = sorted(set(a) & set(b))
    ho = [p for p in pids if p in HELD]
    d, se = paired({p: a[p] for p in pids}, {p: b[p] for p in pids}, pids)
    dh, seh = paired(a, b, ho) if len(ho) > 2 else (float("nan"), float("nan"))
    sp_rows = rows(sp, jd, seeds, keep_ref=keep, drop_missing=True) if sp else {}
    ts = sum(1 for p in pids if sp_rows.get(p))
    return {"base": summarize({p: a[p] for p in pids}), "sp": summarize({p: b[p] for p in pids}), "delta": d, "se": se,
            "delta_ho": dh, "se_ho": seh, "n": len(pids), "typeset_prompts": ts, "seeds": list(seeds)}


if __name__ == "__main__":
    res = {}
    for name, nat, sp, seeds, mode in SYSTEMS_3SEED:
        res[name] = {}
        for jn, jd in JUDGES.items():
            e = compare(name, nat, sp, seeds, mode, jd)
            if (e is None or "sp" not in e) and name in SEED0:
                e = compare(name, SEED0[name][0], SEED0[name][1], (0,), mode, jd)
            if e is not None:
                res[name][jn] = e
        for jn, j in res[name].items():
            if "sp" in j:
                print(f"{name:26s} {jn:6s} s{''.join(map(str, j['seeds']))} {j['base']['score']:5.1f} -> {j['sp']['score']:5.1f}"
                      f"  d={j['delta']:+.1f}+-{j['se']:.1f} ho={j['delta_ho']:+.1f}+-{j['se_ho']:.1f}  n={j['n']} ts={j['typeset_prompts']}")
    json.dump(res, open(Path(__file__).with_name("plugplay.json"), "w"), indent=1)
