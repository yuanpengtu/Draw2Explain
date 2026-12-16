#!/usr/bin/env python3
"""Test-time search and training baselines vs StructPlan on Qwen-Image 2.1 (repaired 32B judge, all 312 requests).
Best-of-K picks by the structure verifier (or a disjoint judge), never by the reported judge. Writes search_train_baselines.json."""
import json
from pathlib import Path

from plugplay import paired, rows, summarize, system

OUT = Path(__file__).resolve().parent
JD = "fix_qwen3_vl_32b"
NAT = "native__qwen_image_2_1"
ARMS = [  # label, run, seeds
    ("best-of-4 (verifier), native prompt", "baselines__qwen_image_2_1_bo4_verifier", (0, 1, 2)),
    ("plan as prompt", "baselines__qwen_image_2_1_plan_prompt", (0, 1, 2)),
    ("RL, structure reward (r1)", "baselines__qwen_image_2_1_rl_r1", (0, 1, 2)),
    ("RL, structure reward (r5)", "baselines__qwen_image_2_1_rl_r5", (0, 1, 2)),
    ("plan as prompt, pass@1 of pool", "baselines__qwen_image_2_1_plan_prompt_k4_c0", (0,)),
    ("plan as prompt, best-of-4", "baselines__qwen_image_2_1_plan_prompt_bo4", (0,)),
    ("plan as prompt, best-of-16 (two-stage)", "baselines__qwen_image_2_1_plan_prompt_bo16", (0,)),
]
res = {}
for seeds in ((0, 1, 2), (0,)):
    nat = system(NAT, None, JD, seeds, keep_ref_route=True)
    sp = system(NAT, "structplan__qwen_image_2_1", JD, seeds, keep_ref_route=True)
    res[f"native_s{len(seeds)}"] = summarize(nat)
    res[f"structplan_s{len(seeds)}"] = summarize(sp)
    pids = sorted(set(nat) & set(sp))
    res[f"structplan_s{len(seeds)}"]["delta_native"] = paired(nat, sp, pids)
    for label, run, s in ARMS:
        if s != seeds:
            continue
        r = rows(run, JD, seeds, keep_ref=True)
        if r is None:
            print("missing", run); continue
        per = {p: list(v.values()) for p, v in r.items() if v}
        q = sorted(set(per) & set(nat) & set(sp))
        d = summarize({p: per[p] for p in q})
        d["delta_native"] = paired(nat, per, q)
        d["sp_minus"] = paired(per, sp, q)
        d["run"] = run; d["seeds"] = seeds
        res[label] = d
for k, v in res.items():
    print(f"{k:42s} n={v['n']:3d} score={v['score']:.2f} cf={v['cf']:.1f} lab={v['label_fidelity']:.0f} call={v['callout_grounding']:.0f} comp={v['component_recall']:.0f} rel={v['relation_accuracy']:.0f}"
          + (f" d_nat={v['delta_native'][0]:+.2f}±{v['delta_native'][1]:.2f}" if 'delta_native' in v else "")
          + (f" sp-minus={v['sp_minus'][0]:+.2f}±{v['sp_minus'][1]:.2f}" if 'sp_minus' in v else ""))
json.dump(res, open(OUT / "search_train_baselines.json", "w"), indent=1)
