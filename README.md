<div align="center">

# Draw2Explain: Can Image Generators Explain How Machines Work?

[Yuanpeng Tu](https://yuanpengtu.github.io/) &nbsp;·&nbsp; The University of Hong Kong

[![Paper](https://img.shields.io/badge/Paper-ResearchGate-00ccbb?style=flat-square)](https://www.researchgate.net/publication/419432893_Draw2Explain_Can_Image_Generators_Explain_How_Machines_Work)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72ff?style=flat-square)](https://yuanpengtu.github.io/draw2explain/)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Draw2Explain-ffc107?style=flat-square)](https://huggingface.co/datasets/Tuyuanpeng/Draw2Explain)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-D2E%20adapter-ffc107?style=flat-square)](https://huggingface.co/Tuyuanpeng/Draw2ExplainModel)
[![Supplementary](https://img.shields.io/badge/Supplementary-PDF-b31b1b?style=flat-square)](supplementary.pdf)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

<p align="center"><img src="assets/fig1_teaser.webp" width="100%"></p>

## 🔥 News

- **[2026/12]** The paper is available on [ResearchGate](https://www.researchgate.net/publication/419432893_Draw2Explain_Can_Image_Generators_Explain_How_Machines_Work).
- **[2026/12]** Code, benchmark prompts and contracts, the D2E adapter ([🤗 Tuyuanpeng/Draw2ExplainModel](https://huggingface.co/Tuyuanpeng/Draw2ExplainModel)), generated examples and supplementary material are released.
- **[2026/12]** The Draw2Explain corpus is released on Hugging Face: [🤗 Tuyuanpeng/Draw2Explain](https://huggingface.co/datasets/Tuyuanpeng/Draw2Explain).

## 💡 TL;DR

A benchmark that checks whether a generated engineering plate shows the right hidden parts, connections and labels, and **StructPlan**, a plug-and-play framework that plans the structure, lets any generator draw, and letters the plate. Once a generator can draw the device, **lettering, not drawing, becomes the bottleneck**.

## 📊 Results at a glance

| Corpus | Benchmark | StructPlan (training-free) | D2E adapter |
|:---:|:---:|:---:|:---:|
| **151,761** engineering illustrations, provenance-tracked | **312** requests with structural contracts, scored by StructScore | improves **all 7** generators that cannot letter, by up to **+20.7** | **+46.2** StructScore for Sana-1.6B (drawing only) |

- **StructScore** gates on the object before weighing ten contract dimensions; auditing its automated judge, we find and repair a validator flaw that silently scores label-rich plates as zero.
- **StructPlan** works with open and API-only models and outperforms test-time search, reinforcement learning and instruction editing, while standard metrics such as CLIPScore miss these gains.
- A blinded **human study** confirms both the benchmark ranking and the gains.

## 🧭 Method: plan → draw → verify → letter

<p align="center"><img src="assets/fig5_method.webp" width="100%"></p>
<p align="center"><sub>StructPlan on one request: plan, draw, verify, and letter, with the real intermediate outputs.</sub></p>

<p align="center"><img src="assets/fig7_plugin.webp" width="100%"></p>
<p align="center"><sub><b>One framework, four generators:</b> same requests and seeds; misspelled, garbled, or missing labels become exact callouts.</sub></p>

<p align="center"><img src="assets/s_tune.webp" width="100%"></p>
<p align="center"><sub><b>D2E adapter on Sana-1.6B:</b> same requests, seed, and sampler. Lettered by StructPlan (middle) or by the model itself (bottom).</sub></p>

## 🖼️ Generated examples

[`examples/draw2explain_generated_examples.zip`](examples/draw2explain_generated_examples.zip) (13 MB) holds 56 benchmark plates, eight requests for each of seven generators (Qwen-Image 2.1, MOSS-Image, ERNIE-Image, UniGen-1.5 7B, Lumina-Image 2.0, PixArt-Σ, Sana-1.6B), each as the generator's own output and as the StructPlan output with the same request and seed; `index.csv` lists the pairs.

## 📦 What is in this repository

Code for **Draw2Explain: Can Image Generators Explain How Machines Work?** The repository contains:

- the Draw2Explain benchmark prompts and contracts
- StructScore, the contract-based metric, with its repaired VLM-judge protocol
- StructPlan, the training-free plan → draw → verify → letter method
- the D2E adapter training code (the trained adapter for Sana-1.6B is on [Hugging Face](https://huggingface.co/Tuyuanpeng/Draw2ExplainModel))
- the scripts behind the paper's tables

## Install

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Python >= 3.10
pip install -r requirements.txt                          # CUDA GPU(s) required for generation and judging
```

A fresh install was tested with Python 3.12. It resolves to torch 2.14, diffusers 0.43, transformers 5.25 and vllm 0.35.

- **ffmpeg / ffprobe:** `benchmark/score_benchmark.py` uses them for image checks. Pass `--skip-image-check` to skip.
- **Models:** each one is pinned to a Hugging Face repo and revision and downloads on first use. To work offline, put each snapshot in `$STRUCTPLAN_MODELS/<repo with / replaced by _>@<first 12 chars of revision>`.
- **MOSS-Image** loads the `pipeline_moss_image.py` shipped in its model repo (`trust_remote_code=True`); review it before use.
- **Fonts:** fonts are not redistributed. Put `DejaVuSans.ttf` and `NotoSansCJK-Regular.ttc` in `structplan/fonts/`, or set `STRUCTPLAN_FONT_DIR`.

## Data

The benchmark has two tracks:

| File | Content |
|---|---|
| `data/prompts_official_312.jsonl` | Full suite: 312 requests with contracts (`id`, `generation_prompt`, `required_labels`, `required_components`, `required_relations`, `forbidden`, `split`, ...). |
| `data/prompts_heldout_96.jsonl` | Held-out track: 96 requests. |

- The held-out file is an exact subset of the official file (same 96 records).
- The scorer recognises both suites by fingerprint.
- Reference images are **not included**. Generators never see them and scoring does not use them. Each record keeps the public source in `source_id` (`commons:<page id>` on Wikimedia Commons, `loc:<id>` at the Library of Congress, `nasa:<id>`, `wellcome:<id>`, `internet_archive:<item>:n<page>`, `uspto_patent:<number>:...`, `openverse:<id>`) and the file's `reference_image_sha256`. `reference_image_path` is the file name we used locally.
- The 12 `canonical_stress` requests have no source by design.
- The corpus webdataset shards and annotations are on Hugging Face: [Tuyuanpeng/Draw2Explain](https://huggingface.co/datasets/Tuyuanpeng/Draw2Explain). Point `--data-dir` / `--data-root` or `$D2E_CORPUS_DIR` at a local copy.

## Layout

| Paper | Files |
|---|---|
| Corpus annotation, StructGraph | `structplan/structgraph.py`, `structplan/annotate_struct.py` |
| StructScore and judge | `benchmark/score_benchmark.py`; `judge/run_vlm_judge*.py` and `judge/vlm_judge_protocol.py`; repaired protocol `judge/judge_fix.py`; driver `benchmark/evaluate.py` |
| StructPlan: plan | `structplan/planner.py`, `planprompt.py`, `layout.py`, `sketch.py` |
| StructPlan: draw | `structplan/gen_structplan.py` (plan-conditioned or text-free plates), `structplan/gen_t2i.py` (native generation) |
| StructPlan: verify | `structplan/transcribe_run.py`, `verify_route.py`, `sim_verify_route.py`, `verify.py`, `quality.py` |
| StructPlan: letter | `structplan/annotate_plate.py`, `typeset.py`; label routing `route_runs.py`; ablations `repair_labels.py`, `relocate.py` |
| D2E adapter | `structplan/train_lora.py`, `fm.py`, `train_sana_lora.py`, `verify_parts.py` |
| Tables and analyses | `analysis/main_table.py` (main leaderboard), `plugplay.py`, `search_train_baselines.py`, `edit_baseline.py`, `weight_sensitivity.py`, `paired.py` |

## Generate

Each generation run is a directory of `shard-*.tar` files. Shard large runs with `--shard-index/--shard-count`.

```bash
# native plates of a generator (all 312 prompts, seeds 0,1,2)
python structplan/gen_t2i.py --model qwen_image_2_1 --output-dir gen/native/qwen_image_2_1

# StructPlan: plan (Qwen3.8-27B), draw, letter, verify-then-route
python structplan/planner.py --output-dir runs/plans
python structplan/gen_structplan.py --benchmark-id sp_textfree --plans runs/plans --textfree --output-dir gen/structplan/textfree
python structplan/annotate_plate.py --gen gen/structplan/textfree --style v2 --vlm qwen3-vl-32b --output-dir gen/structplan/typeset
python structplan/gen_structplan.py --benchmark-id sp_planned --plans runs/plans --output-dir gen/structplan/planned

# routing reads collected runs (see "Judge and score")
python benchmark/evaluate.py collect --run gen/native/qwen_image_2_1
python benchmark/evaluate.py collect --run gen/structplan/typeset
python benchmark/evaluate.py collect --run gen/structplan/planned

# reported Qwen-Image 2.1 + StructPlan row: typeset plates for label-specified requests, plan-conditioned plates otherwise
python structplan/route_runs.py --typeset gen/structplan/typeset --drawn gen/structplan/planned --out gen/structplan/qwen_image_2_1

# verify-then-route variant (supplement, routing table)
python structplan/transcribe_run.py --gen gen/native/qwen_image_2_1 --output-dir runs/transcripts/qwen_image_2_1
python structplan/verify_route.py --native gen/native/qwen_image_2_1 --typeset gen/structplan/typeset \
    --transcripts runs/transcripts/qwen_image_2_1 --min-recall 0.75 --out gen/structplan/qwen_image_2_1_verified

# MOSS-Image takes the plan as its layout input
python structplan/gen_structplan.py --benchmark-id structplan_moss --base moss --plans runs/plans --output-dir gen/structplan/moss_image_sft
```

## Judge and score

`benchmark/evaluate.py` collects a run into `$D2E_EVAL_ROOT/<tag>/` (default `work/eval`), where `tag` is the run path with `/` replaced by `__` (e.g. `gen/native/qwen_image_2_1` → `gen__native__qwen_image_2_1`). It then judges the run with the repaired Qwen3-VL-32B protocol and scores it.

```bash
python benchmark/evaluate.py collect --run gen/native/qwen_image_2_1
python benchmark/evaluate.py judge   --run gen/native/qwen_image_2_1 --judge strongfix
python benchmark/evaluate.py score   --run gen/native/qwen_image_2_1 --judge strongfix --model-id Qwen/Qwen-Image-2.1
```

Scores land in `work/eval/<tag>/scored_fix_qwen3_vl_32b/`, which holds `scored_rows.jsonl` and `summary.json`.

`--model-id` is the generator id recorded in the run manifest: the Hugging Face repo for native runs, `structplan+<repo>` for StructPlan runs (e.g. `structplan+Qwen/Qwen-Image-2.1`). Runs that mix ids, such as the verify-then-route variant, are scored per id; `analysis/plugplay.py` combines them.

`collect` expects 936 outputs (312 prompts × 3 seeds). For a run with missing generations (e.g. API refusals) pass `--expected <n>`.

## Reproduce the main table

1. Collect, judge and score each system of the leaderboard under the run tags listed in `analysis/main_table.py`:
   - native runs: `gen/native/<model>` (tag `native__<model>`, e.g. `native__lumina_mgpt_2`)
   - StructPlan runs: `gen/structplan/<model>`
   - `structplan/gen_t2i.py` covers Qwen-Image 2.1, MOSS-Image-SFT, ERNIE-Image, SANA, Lumina 2 and PixArt-Σ. Generate the other open models with their official code and pack the plates into the same run layout (`shard-*.tar` holding the images and a `run_manifest.jsonl`, as written by `structplan/runs.py`).
   - Gemini (API) and UniGen-1.5 7B (queried through an API) cannot be regenerated from this repository.
2. From the repository root, run:

```bash
python analysis/main_table.py            # LaTeX rows; --markdown for a Markdown table
```

StructPlan runs that do not cover every request (the UniGen-1.5 7B row) are filled from the generator's native run, as in `analysis/plugplay.py`.

The rows differ in how they were built:
- **Qwen-Image 2.1 + StructPlan** is the `route_runs.py` run above: it letters every label-specified request (typeset route, no verification) and draws the unlabelled requests from the plan sketch. The verify-then-route variant scores lower (supplement, routing table).
- **MOSS-Image + StructPlan** is the plan-as-layout run above.

The exact settings of every reported run are in the paper and supplement.

## License

MIT (see `LICENSE`).

## Citation

```bibtex
@misc{tu2026draw2explain,
  title   = {Draw2Explain: Can Image Generators Explain How Machines Work?},
  author  = {Tu, Yuanpeng},
  year    = {2026},
  url     = {https://www.researchgate.net/publication/419432893_Draw2Explain_Can_Image_Generators_Explain_How_Machines_Work}
}
```
