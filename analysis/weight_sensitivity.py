#!/usr/bin/env python3
"""StructScore robustness to its design choices (weights, caps, critical-error penalty), recomputed from stored
per-image judge annotations of the leaderboard systems (Qwen3-VL-32B, repaired protocol). Output: JSON + printed table."""
import collections, glob, json, os, random, statistics as st, sys
from itertools import combinations

EVAL = os.environ.get("D2E_EVAL_ROOT", "work/eval")  # benchmark/evaluate.py local root
W = {"object_identity": 8, "cutaway_clarity": 14, "component_recall": 15, "relation_accuracy": 18,
     "functional_path_accuracy": 10, "label_fidelity": 8, "callout_grounding": 8, "technical_plausibility": 10,
     "layout_legibility": 4, "plate_completeness": 5}
SYS = {"native__gemini_3p1_flash_image": "Gemini-3.1-Flash-Image", "native__qwen_image_2_1": "Qwen-Image 2.1",
       "native__ernie_image": "ERNIE-Image", "native__moss_image_sft": "MOSS-Image-SFT", "native__unigen15_7b": "UniGen-1.5 7B",
       "native__show_o2_7b": "Show-o2-7B", "native__emu3_gen": "Emu3-Gen", "native__mmada_8b_mixcot": "MMaDA-8B",
       "native__show_o_512": "Show-o 512", "native__blip3o_8b": "BLIP3-o 8B", "native__bagel_7b_mot": "BAGEL-7B",
       "native__janusflow_1_3b": "JanusFlow-1.3B", "native__janus_pro_7b": "Janus-Pro-7B", "native__omnigen2": "OmniGen2",
       "native__lumina_mgpt_2": "Lumina-mGPT 2.0", "structplan__moss_image_sft": "MOSS + StructPlan",
       "structplan__unigen15_7b": "UniGen-1.5 7B + StructPlan", "structplan__qwen_image_2_1": "Qwen + StructPlan"}


def load():
    data = {}
    for key, name in SYS.items():
        rows = [json.loads(l) for l in open(glob.glob(f"{EVAL}/gen__{key}/scored_fix_qwen3_vl_32b/scored_rows.jsonl")[0])]
        data[name] = rows
    return data


def score(r, w, caps=True, penalty=True, crit_cap=True):
    if r.get("generation_missing") or r.get("generation_status") != "complete":
        return 0.0
    d = r["dimensions"]
    num = sum(w[k] * d[k] for k in w if d.get(k) is not None)
    den = sum(w[k] for k in w if d.get(k) is not None)
    s = 100 * num / den if den else 0.0
    n = max(r["critical_error_count"], r.get("forbidden_failure_count", 0))
    if penalty:
        s -= min(5 * n, 25)
    if caps:
        g = r["gates"]
        if not (g.get("real_engineered_object") and g.get("object_is_primary")):
            s = min(s, 19)
        elif not (g.get("hidden_structure_exposed") and g.get("physical_relationships_visible")):
            s = min(s, 49)
        elif not r["quality_floor_pass"]["level_3"]:  # dimension floors of Level 3 / Level 4
            s = min(s, 54)
        elif not r["quality_floor_pass"]["level_4"]:
            s = min(s, 71)
    if crit_cap and (n > 0 or r.get("forbidden_failure_count", 0) > 0):
        s = min(s, 71)
    return max(0.0, s)


def macro(rows, **kw):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["prompt_id"]].append(score(r, **kw))
    return st.mean(st.mean(v) for v in by.values())


def kendall(a, b):
    names = list(a)
    c = d = 0
    for x, y in combinations(names, 2):
        s = (a[x] - a[y]) * (b[x] - b[y])
        c += s > 0
        d += s < 0
    return (c - d) / (c + d) if c + d else 1.0


def main():
    data = load()
    stored = {n: st.mean(st.mean(v) for v in _by(rows).values()) for n, rows in data.items()}
    base = {n: macro(rows, w=W) for n, rows in data.items()}
    out = {"stored": stored, "recomputed": base, "variants": {}}
    print("reproduction max |diff| = %.3f" % max(abs(stored[n] - base[n]) for n in base))
    variants = {
        "uniform weights": dict(w={k: 1 for k in W}),
        "no gate / floor caps": dict(w=W, caps=False),
        "no critical penalty": dict(w=W, penalty=False),
        "no critical cap (71)": dict(w=W, crit_cap=False),
        "raw weighted mean only": dict(w=W, caps=False, penalty=False, crit_cap=False),
        "structure only (Obj,Cut,Comp,Rel,Path,Plaus)": dict(w={k: (v if k in ("object_identity", "cutaway_clarity", "component_recall", "relation_accuracy", "functional_path_accuracy", "technical_plausibility") else 0) for k, v in W.items()}),
        "text only (Lab,Call,Leg)": dict(w={k: (v if k in ("label_fidelity", "callout_grounding", "layout_legibility") else 0) for k, v in W.items()}),
    }
    for k in W:
        variants[f"drop {k}"] = dict(w={j: (0 if j == k else v) for j, v in W.items()})
    for name, kw in variants.items():
        m = {n: macro(rows, **kw) for n, rows in data.items()}
        out["variants"][name] = {"scores": m, "kendall_tau": kendall(base, m)}
    rng = random.Random(0)
    taus = []
    for _ in range(200):
        w = {k: v * rng.uniform(0.5, 1.5) for k, v in W.items()}
        m = {n: macro(rows, w=w) for n, rows in data.items()}
        taus.append(kendall(base, m))
    out["random_pm50"] = {"mean_tau": st.mean(taus), "min_tau": min(taus), "share_identical": sum(t == 1 for t in taus) / len(taus)}
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "weight_sensitivity.json", "w"), indent=1)
    order = sorted(base, key=lambda n: -base[n])
    print("%-32s %6s" % ("variant", "tau") + "".join("%8s" % n[:7] for n in order[:6]))
    for name, v in out["variants"].items():
        print("%-32s %6.3f" % (name[:32], v["kendall_tau"]) + "".join("%8.1f" % v["scores"][n] for n in order[:6]))
    print("random +-50%% weights: mean tau %.3f, min %.3f, identical %.2f" % (st.mean(taus), min(taus), out["random_pm50"]["share_identical"]))


def _by(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["prompt_id"]].append(r["score"])
    return by


if __name__ == "__main__":
    main()
