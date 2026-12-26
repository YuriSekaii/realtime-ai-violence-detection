# Modification Report: Retroactive Data-Parity, Code-Integrity, and Reference Audit

**Date:** December 26, 2026  
**Scope:** End-to-end retroactive audit of all metrics, tables, figures, training/evaluation scripts, datasets, and bibliography references in `paper/main.tex` (15 tables, 12 figures, 52/53 references) against raw artifacts in `results/`, `data/`, `scripts/`, and `src/`.

---

## 1. Questions Audited

1. **Raw-Result Parity:** Does every metric, dataset count, table cell, figure array (`paper/generate_paper_figures.py`), and prose claim in `paper/main.tex` match the raw JSON/CSV/disk artifacts in `results/` and `data/`?
2. **Data-Generation & Code Integrity:** Were datasets, zero-leakage splits, GD2 annotations, OOF readouts, normal-only RMD, TensorRT/CUDA Graph benchmarks, weapon gates, and E2E replays generated without leakage or hidden bugs?
3. **Reference & Link Accessibility:** Are all 52 bibliography entries in `paper/references.bib` real, accurately formatted, live/accessible via DOI/arXiv/URL, and faithful to the claims attributed to them in `paper/main.tex`?

---

## 2. What Was Run

- **Raw-result & dataset parity scripts:** Python verifiers cross-checking `data/` (`Ground_Truth_Dataset`, `Ground_Truth_Dataset_v2`, `stage1_negatives/lab_gt_clean`, `lab_stage1_gt`, `Cut-Down/Stab/Thrust/Validate`, `lab_recordings/2026-{10-31,11-05,11-14}`, `stage2_relabel/intervals.csv`) and raw JSONs in `results/{gd2_distill,e2e_benchmark,amp_edge_speed,stage2_relabel,stage2_segments,ground_truth_benchmark,stage1_kd}/`.
- **Adversarial code & leakage audit:** Line-by-line inspection of all Stage 1 (`train_stage1_gd2_story.py`, `gd2_score_stage1*.py`, `stage1_wiseft_story_sweep.py`, `bench_stage1_*`, `quantize_stage1_ptq.py`, `prune_stage1_isomorphic.py`, `bench_edge_rtx3050.py`, `bench_jetson_trt.py`) and Stage 2 / E2E (`gd2_score_stage2.py`, `train_stage2_gd2.py`, `train_stage2_story.py`, `eval_stage2_*`, `deploy_stage2_gd2.py`, `bench_full_pipeline_e2e.py`, `src/{weapon_gate,stage2b_staircase,pipeline_buffer,trt_runner,stage2a_pose_tracker}.py`) scripts.
- **Unified cleaned 1,437-knife `LabGT` re-benchmark (after fixing `bench_stage1_story_all.py`):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\bench_stage1_story_all.py --device cuda:0 --models "kdgtclean_26s=weights/stage1_repro846_kdgtclean_p250.engine,baseline_26n=weights/stage1_yolo26n_kd26x_fp16.engine,sharp_noaux=weights/stage1_yolo26n_gd2_sharp_noaux.engine,hc_wiseft_gd2=weights/stage1_hc_wiseft_gd2.engine,hc_wiseft_l60=weights/stage1_hc_wiseft_gd2_lam60.engine,p3p4_nop5bb_gd2v2_mt=weights/stage1_yolo26n_p3p4_nop5bb_gd2v2_mt.engine,story_v3_ep1=weights/stage1_26n_story_v3_noaux.engine,story_v2_ep1=weights/stage1_26n_story_v2_nogrip.engine,hc_story_v2_2ep=weights/stage1_hc_story_v2_2ep.engine" --out results\gd2_distill\stage1_story_bench_lab1437_audit.json
  ```
- **Citation, link, and full-text claim audit (`citation-checker` + `paper-finder` + `citation-check-viewer`):**
  - `check_existence.py` on `paper/main.pdf` (52 refs via CrossRef + OpenAlex + web check of `ref-38`),
  - Live HTTP/DOI Handle API check across all 34 DOIs, arXiv links, and URLs,
  - `paper-finder/scripts/get_papers.py` (47/51 PDFs downloaded + `ref-38.md` = 48/52 full texts),
  - `check_claims_against_fulltext_pdf.py` (128 attributed claims checked across 48 full texts).

---

## 3. Audit Findings & Resolution Table

### A. Discrepancies & Bugs Found (and Fixed)

| # | Severity | Scope | Finding | Resolution |
|---|---|---|---|---|
| 1 | **CRITICAL** | `scripts/bench_stage1_story_all.py`, `bench_stage1_clean_all.py`, Table V, Fig. 7 | **LabGT `1,437` vs `1,376` denominator bug:** `visibility.json` contains `1,489` boxes (`1,376` raw + `113` from `test_label_fix.json`: `925` clear, `209` blur, `294` hidden, `9` `?`, `45` dup `'d'`, `7` wrong `'x'`). Earlier `kdgtclean` evaluated on the cleaned `1,437`-box set, but `bench_stage1_story_all.py` never loaded `test_label_fix.json` or skipped `'d'`/`'x'`, evaluating all Story/GD2 models on `1,376` raw boxes (`905/190/259` + `14` dup/wrong + `8` `?`). Also `box_fix.json` (1 box) ran in `story_all` (`87.36%`) but not `clean_all` (`87.29%`), and greedy matching did not skip already-matched GT boxes. | Fixed `scripts/bench_stage1_story_all.py` (loads `test_label_fix.json`, drops `'d'`/`'x'`, skips matched GT boxes); re-benchmarked all 9 Table V engines into `results/gd2_distill/stage1_story_bench_lab1437_audit.json`; updated Table V, Abstract, Table I, and Figs. 1/3/7 to apples-to-apples `1,437`-knife numbers. |
| 2 | **CRITICAL** | `scripts/train_stage1_gd2_story.py`, Sec. V-D | **Confounded `story_v2` vs `story_v3` ablation & unenabled KD flags:** `story_v3_noaux` (`aux=0.0`) simultaneously changed 6 other settings vs `story_v2_ep1` (`epochs 6 vs 16`, `warmup 1 vs 2`, `lr 5e-5 vs 1e-4`, `--gate-teacher-kd`, `--protect-gt-kd`, `--ema`); both KD flags were OFF in promoted `story_v2` / `hc_story_v2`. Also Story A weights CIoU only (`reg_max=1` -> DFL = 0). | Updated Sec. III-B and Sec. V-D in `paper/main.tex` to state exact active flags and frame `story_v2` vs `story_v3` accurately as a joint recipe comparison rather than a single-factor `aux` ablation. |
| 3 | **CRITICAL** | `scripts/stage1_wiseft_story_sweep.py:88-89` | **Broken `val_2025` filter:** Checked `startswith("2025_")` instead of `"2025-09-27"`, yielding `f1_2025 = 0.0` on all sweep entries (`train_stage1_gd2_story.py:506` used `"2025-09-27"` correctly, so training `best.pt` was unaffected). | Fixed filter to `startswith("2025-09-27")`. |
| 4 | **MODERATE** | `scripts/bench_full_pipeline_e2e.py:249` | **Stateful counterfactual corruption bug:** Calling `stage2b.evaluate_clip()` on hand-gate-dropped clips mutated live `_ema_margin` and `_prev_s25`. Unaffected on current `test14`/`test31`/`test_confuser` runs (`0` hand drops); mutated state on `042_put_down_table` (`2` drops). | Fixed `scripts/bench_full_pipeline_e2e.py` to save/restore `_ema_margin` and `_prev_s25` around counterfactual calls. |
| 5 | **MODERATE** | Table XV, `fig_weapon_gates.pdf` | **`042_put_down` drop count mix-up:** Reported `197` clips with `10` hand drops (`5 far + 5 no_person`) under `v2`, mixing `v2` (`197` clips, `5` drops = `5 far + 0 np`) with `v1` (`244` clips, `10` drops = `5 far + 5 np`). Also `0/2,181` held-knife drops was `v1` (`0/2,146` under `v2`). | Fixed Table XV, Sec. V-E, and `fig_weapon_gates.pdf` to report exact `v2` (`5` drops, `0/2,146`) and `v1` (`10` drops, `0/2,181`). |
| 6 | **MODERATE** | Table V (`tab:stage1_unified`) | **Misleading delta label:** `p3p4_nop5bb_gd2v2_mt` listed `+1.89% vs. 26n`, whereas `+1.89%` (`85.60 - 83.71`) was vs `p3p4_nop5bb_base`, not `baseline_26n` (`84.44%`). | Replaced with exact unified 1,437-knife metrics (`87.23% [91.6/68.9/78.9]`, `@0.20 86.47%`). |
| 7 | **MODERATE** | `data/stage2_relabel/intervals.csv`, Sec. IV–V | **`41` vs `42` (`test31`) & `54` vs `55` (`test_confuser`) event count:** Two nested overlapping rows in `intervals.csv` (`test31` `[1520,1526]` inside `[1521,1548]`; `test_confuser` `[774,785]` inside `[774,797]`) collapse to 1 event per stride-10 window in skeleton eval (`41`/`54`) vs separate CSV rows in E2E (`42`). | Documented explicitly in Sec. IV-A of `paper/main.tex`. |
| 8 | **MODERATE** | Sec. IV-A, V-D, VI | **Zero-leakage vs cross-family selection transparency:** **PASS** on all learned weights, GD2 scoring (`100%` train-only), 5-fold OOF Ridge/MLP, normal-only RMD, z-norm, `normal_q99`, INT8 calibration, and within-family seeds (`S6 s3`, `S7 s1` strictly best on `cal`). However, cross-family promotion (`S6` over `S7` despite `S7` winning `cal_q99_f1` `0.773` vs `0.758`, `story_v2_ep1`, `hc_wiseft_l60`, fixed `ema_alpha=0.75`, and Stage 1 oracle `best_conf` columns) was assessed on held-out test/E2E suites. | Clarified explicitly in Sec. IV-A, Table V caption, and Sec. VI Limitations. |
| 9 | **MINOR** | Table VIII, `src/stage2b_staircase.py`, Sec. V-D | Table VIII mixed `26s` PTQ normal (`4.38`) with QAD graph (`2.40`) and showed only `kd26s` timings in `stk/kd26s` row; `gd2_story_v2` `max|Δp|` is `0.000655` (written `<= 0.00065`); `stage2b_staircase.py` `evaluate_video()` skipped EMA for `gd2_v2` and `heatmap_reused` checked `item2 & item3` instead of any 2+ tiers; skeleton-bench (150f) vs E2E (30f) FA merge windows were unnamed. | Fixed `src/stage2b_staircase.py`, Table VIII + footnote, `<= 0.00066`, and Sec. V-E merge-window definition. |

### B. Apples-to-Apples Unified Cleaned 1,437-Knife `LabGT` Re-Benchmark (`stage1_story_bench_lab1437_audit.json`)

Evaluated uniformly on `data/lab_stage1_gt/test.txt` (`2,842` images) with `test_label_fix.json` (`+113` boxes), `box_fix.json`, and `'d'` (`45`) / `'x'` (`7`) dropped -> **1,437 GT knives** (`925` clear, `209` blurred, `294` hidden, `9` unsure):

| Model (TRT FP16, `384x640`, `NMS=0.50`) | GT1 Best (OOD) | GTv2 Best (P/R/OOD) | LabGT 1,437 Best F1 [Clr / Blr / Hid] | Fixed `@0.20` (GT1 / GTv2 / LabGT) | LabGT `@0.20` [Clr / Blr / Hid] |
|---|---:|---:|---:|---:|---:|
| `kdgtclean_26s` (9.5M) | 73.33% (29) | 80.29% (79.6/81.0/45) | **90.35%** (@0.15) [93.4/64.6/80.3] | 69.24 / 80.06 / **89.98** | 92.8 / 63.6 / 78.2 |
| `baseline_26n` (2.51M) | 77.02% (6) | 81.25% (87.2/76.0/21) | 85.84% (@0.30) [90.5/63.2/72.5] | 74.59 / 80.70 / 85.15 | 92.6 / 68.9 / 79.6 |
| `26n_gd2_sharp_noaux` (2.51M) | 77.47% (7) | 79.67% (89.7/71.6/11) | **88.61%** (@0.18) [92.9/68.4/77.2] | 77.22 / 79.08 / **88.31** | 92.5 / 66.0 / 75.5 |
| `hc_wiseft_gd2` (1.70M, $\lambda=.35$) | 78.28% (8) | **81.63%** (91.9/73.4/9) | 83.39% (@0.25) [91.9/61.2/73.1] | 78.10 / **81.63** / 82.73 | 92.8 / 65.1 / 76.9 |
| `hc_wiseft_l60` (1.70M, $\lambda=.60$) | **78.56%** (7) | 80.65% (89.9/73.1/12) | 84.90% (@0.22) [91.5/62.2/73.1] | **78.43** / 80.07 / 84.77 | 92.0 / 63.6 / 74.8 |
| `p3p4_nop5bb_gd2v2_mt` (0.57M) | 73.66% (6) | 70.84% (91.2/57.9/10) | 87.23% (@0.12) [91.6/68.9/78.9] | 73.23 / 68.04 / 86.47 | 88.2 / 62.7 / 70.8 |
| `story_v3_ep1` (`aux=0`, 2.51M) | 77.97% (3) | 81.11% (86.2/76.6/15) | 87.42% (@0.25) [91.2/62.2/72.8] | 76.75 / 80.39 / 87.40 | 91.9 / 63.2 / 76.2 |
| **`story_v2_ep1` (PROMOTED, 2.51M)** | **78.31% (2)** | **81.10% (90.6/73.4/6)** | **88.43%** (@0.12) [**93.5/74.6/84.4**] | 76.66 / 80.07 / 87.99 | 92.0 / 65.6 / 77.6 |
| **`hc_story_v2_2ep` (1.70M alt)** | 77.91% (9) | 80.00% (88.3/73.1/11) | 87.62% (@0.12) [92.1/67.9/79.6] | 76.68 / 77.57 / 86.79 | 89.5 / 62.2 / 73.1 |

### C. Verified Exact Matches (No Discrepancy)

- **Datasets:** `GT1` (715 imgs / 240 boxes), `GTv2` (625 imgs / 506 txts / 342 boxes), `lab_gt_clean` (4,395 train = 2,328 pos / 2,067 neg, 350 val), `stage2_relabel/intervals.csv` (358 unique items, 853 violent events, 76 normal items), `stage1_train_scores*.jsonl` (4,395 lines, 0 test paths), `stage2_train_scores.jsonl` (8,272 lines = 8,269 scored + 3 blocked, 100% `train`).
- **Stage 1 Paradigms (Table III), Edge Compression (34 AGX Orin + 31 RTX 3050 + RTX 3090 CUDA Graph engines), Stage 2a Accuracy/Drift, Stage 2b 3-Seed Story-CBN Matrix (Table XIII, 4-decimal match), Ridge Concept `r` (`0.859->0.909`, `0.859->0.889`, `0.827->0.877`, `0.567->0.691`), GD2 Intensity Continuum (`0.142 -> 0.603`), and Corrected 24-Take Story-Context E2E (`178/184`, `41/42`, `30` FD clips, `10/10` clean).**
- **Hardware Benchmark Validity (`bench_edge_rtx3050.py`, `bench_jetson_trt.py`, `src/trt_runner.py`):** Warmup, CUDA sync, event timing, `trtexec` flags, and static-buffer CUDA Graph capture verified clean (`max_abs_diff == 0.0`).
- **Production Modules (`src/weapon_gate.py`, `src/pipeline_buffer.py`, `src/stage2a_pose_tracker.py`):** Parameters and formulas match paper specifications.

### D. Reference, Link & Claim Fact-Check Audit (52 -> 53 Entries)

| Check | Result | Key Fixes Applied |
|---|---|---|
| **Existence & Metadata (52 entries)** | **52/52 real (0 fabricated)**: `41` Correct, `11` Minor inconsistency, `0` Major inconsistency | Updated 7 IEEE CVPR/ICCV/ICCVW entries (`sun2023hsc`, `chen2021ctrgcn`, `duan2022poseconv3d`, `park2019rkd`, `wang2022vim`, `yang2023dwpose`, `wortsman2022wiseft`) to exact IEEE Xplore DOIs & page ranges; fixed `nvidia2026tensorrt` title and split Q/DQ guide into `nvidia2026trtquant` (53rd entry, HTTP 200). |
| **Live Link Accessibility (34 -> 35 links)** | **100% valid & resolvable** (all 14 arXiv links, GitHub repo, and both NVIDIA docs returned HTTP 200; all 18 DOIs resolved cleanly via publisher HTTP 200 or `doi.org/api/handles`) | Verified `https://github.com/YuriSekaii/realtime-ai-violence-detection` (HTTP 200) and `https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html` (HTTP 200). |
| **Full-Text Claim Fact-Check (48/52 full texts, 128 claims)** | `84` Supported, `32` Inconclusive, `12` No full text (4 paywalled Elsevier PDFs: `ref-1`, `ref-5`, `ref-11`, `ref-29`) | Fixed **11 genuine attribution inaccuracies** in `paper/main.tex` Table II & Section II: removed ACF `Edge/Gr.` checkmark (`hnoohom2022acf`), corrected Torregrosa `-13 FPS` attribution (`torregrosa2024effective`), corrected Fierro Silva 6-class mAP (`fierrosilva2026comparative`), separated YOLO26 DFL removal vs one-to-one assignment (`ultralytics2026yolo26`), separated our COCO-17/R(2+1)D usage from original ST-GCN/CTR-GCN/PoseConv3D papers, corrected HSC tracklet/ViT roles (`sun2023hsc`), clarified Garcia-Cobo 62.6k downstream classifier (`garciacobo2023human`), restricted `<2.3 ms` TRT pose claim to RTMPose (`jiang2023rtmpose`), clarified Sinha `170x` software jitter via GPU-resident execution (`sinha2026gpuresident`), corrected Menon distillation variance-reduction framing (`menon2021kd_semiparametric`), corrected CLOD expansion & Liu et al. Prob-AUC vs UCF-HN/MSAD-HN motivation (`chachula2022combating`, `liu2025rethinking`), and renamed `Sa2VA-7B` -> `Sa2VA (Qwen2.5-VL-7B)` (`yuan2025sa2va`). |

---

## 4. What Was Not Checked

- **4 paywalled Elsevier full texts** (`perezhernandez2020sohas`, `lamas2022wedepe`, `salazargonzalez2020cctv`, `ruizsantaquiteria2023handgun`): metadata and DOI resolution were verified (HTTP 200 on ScienceDirect/LinkingHub), but full-text PDFs were not open-access for automated sentence-level claim entailment.
- **Re-running training from scratch or re-running the full 24-take E2E replay** after the `bench_full_pipeline_e2e.py` counterfactual fix (not needed for `test14`/`test31`/`test_confuser` because they had 0 hand-gate drops; only `042_put_down_table` had 2 drops, which already produced 0 FA).
- **Physical Jetson AGX Orin / RTX 3050 live camera E2E replay** (remains an open limitation in Section VI).

---

## 5. Modified & Generated Files

- **Code fixes:** `scripts/stage1_wiseft_story_sweep.py`, `scripts/bench_full_pipeline_e2e.py`, `scripts/bench_stage1_story_all.py`, `src/stage2b_staircase.py`.
- **Audit result artifact:** `results/gd2_distill/stage1_story_bench_lab1437_audit.json`.
- **Paper & figures:** `paper/main.tex`, `paper/references.bib`, `paper/generate_paper_figures.py`, `paper/figures/*.{pdf,png}`, `paper/main.pdf`, `paper/main.bbl`, `paper/arxiv_submission.zip` (gitignored).
- **Summary sync:** `reports/FINAL_PROJECT_SUMMARY.md`.
