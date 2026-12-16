#!/usr/bin/env python3
"""Editing baseline vs StructPlan (seed 0, all 312 requests): an instruction editor (Qwen-Image 2.1 edit mode) is
asked to correct each label-specified native plate to the exact requested labels; unlabelled requests keep the native
plate (the edit runs are generated separately and collected like any run). StructPlan uses the same composite as
plugplay.py. Writes edit_baseline.json and
tables/t_edit_baseline.tex."""
import json
import os
import statistics
from pathlib import Path

from plugplay import HELD, paired, rows, summarize, system

OUT = Path(__file__).resolve().parent
GENS = [  # name, native run, StructPlan run, edit run, keep reference group (Qwen runs are labelled with it)
    ("Qwen-Image 2.1", "native__qwen_image_2_1", "structplan__qwen_image_2_1", "edit__qwen_image_2_1", True),
    ("MOSS-Image", "native__moss_image_sft", "structplan__moss_image_sft", "edit__moss_image_sft", False),
    ("Lumina-Image 2.0", "native__lumina2_s0", "structplan__lumina2_s0", "edit__lumina2", False),
]
JUDGES = {"32B": "fix_qwen3_vl_32b", "v2b": "v2b_qwen3_vl_32b", "27B": "fix_qwen3_8_27b"}
LABELLED = {json.loads(l)["id"] for l in open(os.environ.get("D2E_PROMPTS", "data/prompts_official_312.jsonl"))
            if json.loads(l).get("required_labels")}


def per(run_rows):
    return {p: list(v.values()) for p, v in run_rows.items() if v}


res = {}
for name, nat, sp, ed, keep in GENS:
    res[name] = {}
    for jn, jd in JUDGES.items():
        a = system(nat, None, jd, (0,), keep_ref_route=keep)
        b = system(nat, sp, jd, (0,), keep_ref_route=keep)
        e_rows = rows(ed, jd, (0,), keep_ref=True, drop_missing=True)
        if a is None or b is None or e_rows is None:
            continue
        e = per(e_rows)
        pids = sorted(set(a) & set(b) & set(e))
        if len(pids) < 300:
            print(name, jn, "incomplete", len(pids))
            continue
        lab = [p for p in pids if p in LABELLED]
        entry = {"n": len(pids)}
        for key, sub in (("all", pids), ("labelled", lab)):
            entry[key] = {
                "native": summarize({p: a[p] for p in sub}), "edit": summarize({p: e[p] for p in sub}),
                "sp": summarize({p: b[p] for p in sub}),
                "d_edit": paired(a, e, sub), "d_sp": paired(a, b, sub), "sp_vs_edit": paired(e, b, sub),
                "d_edit_ho": paired(a, e, [p for p in sub if p in HELD]),
            }
        res[name][jn] = entry
        x = entry["all"]
        print(f"{name:18s} {jn:4s} native {x['native']['score']:.1f} edit {x['edit']['score']:.1f} "
              f"({x['d_edit'][0]:+.1f}+-{x['d_edit'][1]:.1f}) SP {x['sp']['score']:.1f} ({x['d_sp'][0]:+.1f}) "
              f"SP-edit {x['sp_vs_edit'][0]:+.1f}+-{x['sp_vs_edit'][1]:.1f}  lab {x['native']['label_fidelity']:.0f}/"
              f"{x['edit']['label_fidelity']:.0f}/{x['sp']['label_fidelity']:.0f}")
json.dump(res, open(OUT / "edit_baseline.json", "w"), indent=1)


def sig(d):
    m, s = d
    t = f"{m:+.1f}$\\pm${s:.1f}"
    return f"\\textbf{{{t}}}" if abs(m) > 2 * s else t


lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}", r"\toprule",
         r"Generator & Correction & \metric{} & $\Delta$ & vs.\ editor & Lab & Call & Comp & CF & v2b $\Delta$ & 27B $\Delta$\\", r"\midrule"]
for name, *_ in GENS:
    if "32B" not in res.get(name, {}):
        continue
    x = res[name]["32B"]["all"]
    v = res[name].get("v2b", {}).get("all")
    q = res[name].get("27B", {}).get("all")
    for arm, label, d, dv, dq in (("native", "none (native)", None, None, None),
                                  ("edit", "instruction editor", x["d_edit"], v and v["d_edit"], q and q["d_edit"]),
                                  ("sp", r"\method{}", x["d_sp"], v and v["d_sp"], q and q["d_sp"])):
        s = x[arm]
        lines.append(f"{name if arm == 'native' else ''} & {label} & {s['score']:.1f} & {sig(d) if d else ''} & "
                     f"{sig(x['sp_vs_edit']) if arm == 'sp' else ''} & "
                     f"{s['label_fidelity']:.0f} & {s['callout_grounding']:.0f} & {s['component_recall']:.0f} & "
                     f"{s['cf']:.0f} & {sig(dv) if dv else ('' if arm == 'native' else '--')} & "
                     f"{sig(dq) if dq else ('' if arm == 'native' else '--')}\\\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular*}")
(OUT / "tables").mkdir(exist_ok=True)
(OUT / "tables/t_edit_baseline.tex").write_text("\n".join(lines) + "\n")
print("wrote tables/t_edit_baseline.tex")
