#!/usr/bin/env python3
"""Main leaderboard (tab:main): repaired Qwen3-VL-32B judge, 312 prompts x 3 seeds, prompt-macro means.

Reads <eval-root>/gen__<tag>/scored_fix_qwen3_vl_32b/{scored_rows.jsonl,summary.json} written by
`benchmark/evaluate.py score --judge strongfix`. StructPlan rows combine the StructPlan run with the generator's
native run as in plugplay.py. Prints LaTeX rows (default) or --markdown."""
import json, random, statistics, sys
from plugplay import DIMS, EVAL, system

JUDGE = "fix_qwen3_vl_32b"
# name, native run, StructPlan run (None: native only), keep rows of the reference generator
ROWS = [
    ("Lumina-mGPT 2.0", "native__lumina_mgpt_2", None, False), ("OmniGen2", "native__omnigen2", None, False),
    ("Janus-Pro-7B", "native__janus_pro_7b", None, False), ("JanusFlow-1.3B", "native__janusflow_1_3b", None, False),
    ("BAGEL-7B-MoT", "native__bagel_7b_mot", None, False), ("BLIP3-o 8B", "native__blip3o_8b", None, False),
    ("Show-o $512\\times512$", "native__show_o_512", None, False), ("MMaDA-8B-MixCoT", "native__mmada_8b_mixcot", None, False),
    ("Emu3-Gen", "native__emu3_gen", None, False), ("UniGen-1.5 7B", "native__unigen15_7b", None, False),
    ("Show-o2-7B", "native__show_o2_7b", None, False), ("ERNIE-Image", "native__ernie_image", None, False),
    ("MOSS-Image-SFT", "native__moss_image_sft", None, False), ("Qwen-Image 2.1", "native__qwen_image_2_1", None, True),
    ("Gemini-3.1-Flash-Image", "native__gemini_3p1_flash_image", None, False),
    ("UniGen-1.5 7B + \\method{}", "native__unigen15_7b", "structplan__unigen15_7b", False),
    ("Qwen-Image 2.1 + \\method{}", "native__qwen_image_2_1", "structplan__qwen_image_2_1", True),
    ("MOSS-Image + \\method{}", "native__moss_image_sft", "structplan__moss_image_sft", False),
]


def cells(per, ci=None):
    """Score, 95% CI, Gate, L3+, L4+, Tgt, Crit (%) and the ten dimensions (x100). Single runs take the scorer's
    prompt-bootstrap CI; StructPlan rows use the same prompt bootstrap (2000 draws, seed 0)."""
    P = list(per)
    m = lambda f: 100 * statistics.mean(statistics.mean(f(r) for r in per[p]) for p in P)
    sc = [statistics.mean(r["score"] for r in per[p]) for p in P]
    if ci is None:
        rng = random.Random(0)
        bs = sorted(statistics.mean(rng.choices(sc, k=len(sc))) for _ in range(2000))
        ci = (bs[50], bs[1949])
    out = [statistics.mean(sc), *ci, m(lambda r: bool(r["hard_gate_pass"])), m(lambda r: (r["predicted_level"] or 0) >= 3),
           m(lambda r: (r["predicted_level"] or 0) >= 4), m(lambda r: bool(r["target_met"])), m(lambda r: r["critical_error_count"] > 0)]
    for d in DIMS:
        v = [statistics.mean(r["dimensions"][d] for r in per[p] if r["dimensions"].get(d) is not None)
             for p in P if any(r["dimensions"].get(d) is not None for r in per[p])]
        out.append(100 * statistics.mean(v))
    return out


def main():
    table = {}
    for name, native, route, keep in ROWS:
        per = system(native, route, JUDGE, (0, 1, 2), keep)
        if per is None:
            print(f"skip {name}: {native}/{route} not scored under {JUDGE}", file=sys.stderr)
            continue
        ci = None
        if route is None:
            models = json.load(open(EVAL / f"gen__{native}" / f"scored_{JUDGE}" / "summary.json"))["models"]
            ci = next(iter(models.values()))["mean_score_bootstrap_95_ci"] if len(models) == 1 else None
        table[name] = cells(per, ci)
    for name, v in table.items():
        if "--markdown" in sys.argv:
            print(f"| {name} | {v[0]:.1f} | [{v[1]:.1f}, {v[2]:.1f}] | " + " | ".join(f"{x:.1f}" for x in v[3:8]) + " | "
                  + " | ".join(f"{x:.0f}" for x in v[8:]) + " |")
        else:
            print(f"{name} & {v[0]:.1f} & [{v[1]:.1f}, {v[2]:.1f}] & " + " & ".join(f"{x:.1f}" for x in v[3:8]) + " & "
                  + " & ".join(f"{x:.0f}" for x in v[8:]) + r"\\")
    json.dump(table, open("main_table.json", "w"), indent=1)


if __name__ == "__main__":
    main()
