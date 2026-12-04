# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: `modal`
- Team lead: `@rohanarun`
- Branch of the public fork that holds the final code: `ft-gemma-seg`

## What we did and why

Off-the-shelf `google/gemma-4-E4B-it` struggles to emit reliable, schema-compliant `[0, 1000]` spatial JSON across dense vision and visual-reasoning tasks: on open-vocabulary polygon segmentation it frequently falls back to internal `<unused...>` mask tokens (`open_vocab_seg` reward `0.0416`, `16.7%` format validity), and across 13 unified vision tasks its overall macro format validity is only `35.9%` (`macro_reward = 0.4014`).

We built **Super-Vision** in **[Halo](https://github.com/whitecircle/halo)** (`scripts/vision/super_vision_13/`, `scripts/vision/`, `scripts/segmentation/`, and `examples/sft/gemma4/`): a unified 13-task token-native `[0, 1000]` JSON vision dataset (`rohanarun/Super-Vision-13-dataset`), two-round Halo VLM LoRA SFT training pipeline with targeted hard-task upsampling (`build_r2_curriculum.py`), and deterministic 13-task verifiable evaluation harness. Round-2 post-training of `google/gemma-4-E4B-it` into [`rohanarun/Super-Vision`](https://huggingface.co/rohanarun/Super-Vision) lifts 13-task macro reward from **0.4014 → 0.6686 (+0.2671, 1.67×; up from 0.5986 in Round 1)** and macro format validity from **35.9% → 94.9%**. In addition, our dedicated two-stage SAM 3 polygon segmentation pipeline (Stage-1 SFT + Stage-2 SMPO) lifted held-out `val50` open-vocabulary segmentation `mIoU` from **0.0563 → 0.3023 (+0.2460, 5.37×)**, `cIoU` from **0.0844 → 0.3741**, and eliminated hard-negative false positives (`neg_fpr 0.2308 → 0.0000`).

## Method

1. **Unified 13-Task Super-Vision Dataset (`scripts/vision/super_vision_13/merge_13task_dataset.py` → `rohanarun/Super-Vision-13-dataset`):**
   - **8 Core Dense & Spatial Vision Tasks (`scripts/vision/`):** `open_vocab_seg` (SAM 3 `unsloth/sam3.1` polygons on OpenImages V7), `referring_seg`, `pointing_count`, `pose_keypoints`, `gui_grounding`, `depth_3d`, `doc_ocr_diagram`, and 3-frame `video_tracking`.
   - **5 Visual Reasoning Tasks (`scripts/vision/reasoning/`):** `counterfactual_physics`, `meaningful_absence`, `sql_over_pixels`, `gaze_intent`, and `causal_hazard`.
   - Every example uses a uniform Arrow-compatible schema (`id, task, split, images, messages, ground_truth_json, meta_json`) with strict `[0, 1000]` integer coordinate JSON targets and deterministic per-task programmatic verifiers.
2. **Halo VLM LoRA SFT (`scripts/training/sft.py`, `examples/sft/gemma4/gemma4-e4b-multitask-vision-sft.yaml`):**
   - Fine-tuned `google/gemma-4-E4B-it` with LoRA (`r=32`, `lora_alpha=64` on `q_proj, k_proj, v_proj, o_proj`), `attn_implementation=eager`, `packing=false`, `max_length=4096`, `learning_rate=2e-4`, cosine schedule, `30` warmup steps, effective batch size `8` on 1× H200 (141 GB), and merged weights into [`rohanarun/Super-Vision`](https://huggingface.co/rohanarun/Super-Vision).
3. **Two-Stage Open-Vocabulary Segmentation SMPO (`scripts/segmentation/`, `examples/preference/gemma4/gemma4-26b-a4b-seg-smpo.yaml`):**
   - Stage-1 SFT on 4,173 SAM 3 polygon examples (`rohanarun/gemma4-sam3-seg-sft`) followed by Stage-2 Halo VLM SMPO on 48 Hungarian-IoU-scored preference pairs (`rohanarun/gemma4-sam3-seg-smpo`), producing `rohanarun/gemma4-e4b-sam3-seg-smpo`.

## Results

### 1. Unified 13-Task Super-Vision Evaluation — Round 2 (`eval_sv13_gemma4_r2.json`)

Deterministic greedy decoding (`temperature=0.0`, `max_new_tokens=1024`, `attn_implementation=eager`) on 78 held-out examples (`6` per task × `13` tasks) from `rohanarun/Super-Vision-13-dataset` on 1× H200 (141 GB):

| Task (`n=6` each) | Base Reward (`google/gemma-4-E4B-it`) | Round-2 Tuned Reward (`rohanarun/Super-Vision`) | Delta | Base Format Valid | Round-2 Format Valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| `open_vocab_seg` | 0.0416 | **0.4598** | +0.4183 | 16.7% | 100.0% |
| `referring_seg` | 0.2277 | **0.6243** | +0.3966 | 16.7% | 100.0% |
| `pointing_count` | 0.4143 | **0.6729** | +0.2586 | 16.7% | 100.0% |
| `pose_keypoints` | 0.2449 | **0.6311** | +0.3862 | 0.0% | 100.0% |
| `gui_grounding` | 0.9278 | **0.9975** | +0.0698 | 100.0% | 100.0% |
| `depth_3d` | 0.2593 | **0.4116** | +0.1524 | 0.0% | 100.0% |
| `doc_ocr_diagram` | 0.1529 | **0.9998** | +0.8470 | 0.0% | 100.0% |
| `video_tracking` | **0.3543** | 0.3385 | -0.0158 | 0.0% | 50.0% |
| `counterfactual_physics` | 0.4291 | **0.9778** | +0.5487 | 16.7% | 100.0% |
| `meaningful_absence` | 0.6595 | **0.9095** | +0.2501 | 100.0% | 100.0% |
| `sql_over_pixels` | **0.6234** | 0.5832 | -0.0402 | 66.7% | 100.0% |
| `gaze_intent` | **0.3313** | 0.2544 | -0.0768 | 50.0% | 100.0% |
| `causal_hazard` | 0.5525 | **0.8307** | +0.2782 | 83.3% | 83.3% |
| **MACRO (13 tasks, `n=78`)** | **0.4014** | **0.6686** | **+0.2671 (1.67×)** | **35.9%** | **94.9%** |

### 2. Dedicated Open-Vocabulary Segmentation Stage-2 SMPO (`eval_smpo_val50.json`)

On the first 50 held-out examples (`37` positive, `13` hard-negative) of `rohanarun/gemma4-sam3-seg-val`:
- `mIoU` (union-mask): `0.0563 → 0.3023` (+0.2460, 5.37×)
- `cIoU`: `0.0844 → 0.3741` (+0.2897, 4.43×)
- `hungarian_mIoU`: `0.0427 → 0.2721` (+0.2294, 6.38×)
- `neg_fpr` (hard negatives, lower is better): `0.2308 → 0.0000` (`neg_tnr 0.7692 → 1.0000`)

## How to reproduce

### 1. Deterministic 13-Task Evaluation (~25 minutes on 1× H200)

```bash
python3 scripts/vision/super_vision_13/eval_super_vision_13.py \
  --baseline-model google/gemma-4-E4B-it \
  --model-name-or-path rohanarun/Super-Vision \
  --eval-dataset /mnt/halo/data/super_vision_13/val.jsonl \
  --max-per-task 6 \
  --max-new-tokens 1024 \
  --temperature 0.0 \
  --output-json eval_sv13_gemma4.json
```

### 2. Halo VLM SFT Training (1× H200)

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py \
  examples/sft/gemma4/gemma4-e4b-multitask-vision-sft.yaml \
  --dataset /mnt/halo/data/super_vision_13/train.jsonl \
  --attn_implementation eager \
  --report_to none
```

### 3. End-to-End Modal Pipeline (`scripts/vision/super_vision_13/modal_sv13_runner.py`)

```bash
modal run scripts/vision/super_vision_13/modal_sv13_runner.py --stage merge
modal run scripts/vision/super_vision_13/modal_sv13_runner.py --stage eval \
  --baseline-model google/gemma-4-E4B-it --target-model rohanarun/Super-Vision --max-per-task 6
```

## Platforms used

| Platform | Workload | Hardware / Usage | Why |
| --- | --- | --- | --- |
| **Modal** | OpenImages V7 manifest, parallel image download, & 13-task dataset merge | 8 vCPU, 16 GB RAM (~0.3 h) | Fast parallel dataset preparation onto persistent Modal Volume v2 (`halo-gemma4-seg`) |
| **Modal** | SAM 3 (`unsloth/sam3.1`) mask-to-polygon distillation | 1× NVIDIA H100 80 GB (~1.5 GPU-h) | High-throughput batched SAM 3 inference and round-trip IoU filtering |
| **Modal** | Halo VLM SFT (13-task Super-Vision + Stage-1/Stage-2 SMPO) & deterministic evaluations | 1× NVIDIA H200 141 GB (~5.5 GPU-h total) | Prebuilt `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with 141 GB VRAM for multi-frame VLM training and evaluation |
| **Hugging Face Hub** | Hosting `rohanarun/Super-Vision`, `rohanarun/Super-Vision-13-dataset`, and segmentation checkpoints/datasets | Storage & Hub API | Reproducible dataset and checkpoint distribution for Halo training and competition reruns |

## Third-party materials

- **Halo:** [`whitecircle/halo`](https://github.com/whitecircle/halo) (base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- **Gemma 4:** [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (Gemma license)
- **SAM 3:** [`unsloth/sam3.1`](https://huggingface.co/unsloth/sam3.1) / `facebook/sam3`
- **OpenImages V7:** Google OpenImages V7 human-verified image-level labels and images

## Limits

- Evaluated with deterministic greedy decoding (`temperature=0.0`, 1 seed) on 6 held-out examples per task (`78` total) from `rohanarun/Super-Vision-13-dataset`.
- Three tasks (`video_tracking`, `sql_over_pixels`, `gaze_intent`) show mild reward regressions relative to base `google/gemma-4-E4B-it` despite improved format compliance on all three; task-balanced sampling and multi-task verifiable RL remain future work.
- Public writeup URL, X post, and `final_review: true` will be added before the final competition cutoff.

## Acknowledgment

- Rules read and accepted by: `@rohanarun`, 2026-12-03
