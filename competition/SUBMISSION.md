# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: `modal`
- Team lead: `@rohanarun`
- Branch of the public fork that holds the final code: `ft-gemma-seg`

## What we did and why

Base `google/gemma-4-E4B-it` struggles to follow open-vocabulary JSON polygon segmentation instructions out of the box: on held-out prompts it frequently emits Gemma's internal `<unused...>` mask tokens instead of valid `[0, 1000]` JSON polygons (`format_valid_rate = 0.2200`, `mIoU = 0.0563`) and hallucinates objects on 23.1% of absent-concept prompts (`neg_fpr = 0.2308`).

We built an end-to-end synthetic distillation, two-stage Halo VLM post-training (SFT + SMPO), and verifiable evaluation pipeline for Gemma 4 in **[Halo](https://github.com/whitecircle/halo)** (`scripts/segmentation/` and `examples/{sft,preference}/gemma4/`) that teaches `google/gemma-4-E4B-it` to emit clean, token-native `[0, 1000]` JSON polygons (`[{"label", "box_2d", "polygon"}, ...]`) for arbitrary object concepts and `[]` when the concept is absent. We also generalized this `[0, 1000]` JSON framework into 7 additional vision modules under `scripts/vision/` (`referring_seg`, `pointing_count`, `pose_keypoints`, `gui_grounding`, `depth_3d`, `doc_ocr_diagram`, `video_tracking`) with a unified multi-task router and Halo SFT config.

## Method

1. **OpenImages V7 Prompt Manifest (`scripts/segmentation/build_openimages_manifest.py`):** Sampled human-verified positive and negative image-level labels from OpenImages V7 (`3,000` train images and `80` disjoint validation images).
2. **SAM 3 Polygon Distillation (`scripts/segmentation/generate_sam3_seg_data.py`):** Ran `unsloth/sam3.1` on Modal H100 (`score_threshold=0.55`, `mask_threshold=0.50`), extracted contours with OpenCV, binary-searched Douglas-Peucker simplification to ≤ 32 integer vertices in `[0, 1000]` space, and kept only instances with area ratio in `[0.005, 0.95]` and round-trip rasterized IoU ≥ 0.90. Hard-negative prompts were verified against SAM 3 and discarded if SAM 3 detected the concept with confidence ≥ 0.35.
   - **Train dataset (`rohanarun/gemma4-sam3-seg-sft`):** 4,173 rows (`2,533` positive / `1,640` hard-negative) across `1,622` unique images and `383` concepts (`5,244` polygon instances; mean round-trip IoU `0.9734`, mean `30.4` vertices/polygon).
   - **Held-out val dataset (`rohanarun/gemma4-sam3-seg-val`):** 189 rows (`129` positive / `60` hard-negative) across `78` unique images and `87` concepts (`266` polygon instances; mean round-trip IoU `0.9743`, mean `30.9` vertices/polygon).
3. **Stage-1 Halo VLM SFT (`scripts/training/sft.py`):** Fine-tuned `google/gemma-4-E4B-it` with LoRA (`r=32`, `lora_alpha=64` on `q_proj, k_proj, v_proj, o_proj`) for 3 epochs (`1,335` steps, `learning_rate=2e-4`, cosine schedule, `30` warmup steps, effective batch size `8`, `max_length=4096`, `packing=false`, `attn_implementation=eager`, `seed=42`) on 1× H200 (141 GB), producing [`rohanarun/gemma4-e4b-sam3-seg-sft`](https://huggingface.co/rohanarun/gemma4-e4b-sam3-seg-sft).
4. **Stage-2 Verifiable Reward & Halo VLM SMPO (`scripts/segmentation/polygon_seg_reward.py`, `build_smpo_pairs.py`, `scripts/training/preference/smpo.py`):** Sampled `K=8` rollouts across 80 prompts from Stage-1 SFT, scored completions with composite verifiable reward `0.20 * R_format + 0.60 * R_iou + 0.20 * R_count` (Hungarian-matched mask IoU on a 256×256 grid), and kept 48 margin-filtered preference pairs (`16` sampled chosen + `32` GT fallback, [`rohanarun/gemma4-sam3-seg-smpo`](https://huggingface.co/datasets/rohanarun/gemma4-sam3-seg-smpo)). Merged the Stage-1 LoRA and ran 1 epoch (`6` steps, `beta=1.0`, `chosen_sft_ratio=0.75`, `lr=5e-6`, `train_loss=1.238`, `eval_loss=1.045`) of Halo VLM SMPO on 1× H200, then merged the final weights into [`rohanarun/gemma4-e4b-sam3-seg-smpo`](https://huggingface.co/rohanarun/gemma4-e4b-sam3-seg-smpo).

## Results

Deterministic held-out evaluation (`eval_sft1335_val50.json` and `eval_smpo_val50.json`, `seed=42`, greedy decoding `temperature=0.0`, 256×256 raster grid) on the first 50 examples of `rohanarun/gemma4-sam3-seg-val` (`37` positive, `13` hard-negative) on 1× H200 (141 GB):

| Metric | Base (`google/gemma-4-E4B-it`) | Stage-1 SFT (`checkpoint-1335`) | Stage-2 SMPO (`merged-E4B-smpo`) | Delta (SMPO vs Base) |
| --- | ---: | ---: | ---: | ---: |
| `mIoU` (union-mask, primary) | 0.0563 | 0.2911 | **0.3023** | +0.2460 (5.37×) |
| `cIoU` (cumulative) | 0.0844 | 0.3324 | **0.3741** | +0.2897 (4.43×) |
| `hungarian_mIoU` (instance) | 0.0427 | 0.2656 | **0.2721** | +0.2294 (6.38×) |
| `neg_fpr` (lower is better) | 0.2308 | 0.0000 | **0.0000** | -0.2308 |
| `neg_tnr` | 0.7692 | 1.0000 | **1.0000** | +0.2308 |
| `format_valid_rate` | 0.2200 | **0.9400** | 0.9200 | +0.7000 |
| `count_exact_acc` | 0.2400 | 0.5400 | **0.5600** | +0.3200 |
| `mean_reward` | 0.2489 | **0.6058** | 0.6057 | +0.3568 |

Stage-2 SMPO improves over Stage-1 SFT on `mIoU` (+0.0112), `cIoU` (+0.0417), `hungarian_mIoU` (+0.0066), and `count_exact_acc` (+0.0200) while keeping `neg_fpr = 0.0000`. Qualitative highlights on held-out images include `cat` (IoU `0.885 -> 0.913`), `tower` (`0.871 -> 0.881`), and `rhinoceros` (`0.255 -> 0.785`).

## How to reproduce

### 1. Deterministic Evaluation (~6 minutes on 1× H200)

```bash
python3 scripts/segmentation/eval_segmentation.py \
  --model-name-or-path rohanarun/gemma4-e4b-sam3-seg-smpo \
  --baseline-model google/gemma-4-E4B-it \
  --eval-dataset rohanarun/gemma4-sam3-seg-val \
  --split train \
  --max-samples 50 \
  --seed 42 \
  --output-json eval_smpo_val50.json
```

### 2. Two-Stage Halo VLM Training (1× H200)

```bash
# Stage 1: Halo VLM SFT
torchrun --nproc_per_node=1 scripts/training/sft.py \
  examples/sft/gemma4/gemma4-26b-a4b-seg-sft.yaml \
  --model_name_or_path google/gemma-4-E4B-it \
  --expert_parallel_size 1 \
  --attn_implementation eager \
  --learning_rate 2e-4 \
  --num_train_epochs 3.0 \
  --report_to none

# Stage 2: Halo VLM SMPO (on merged Stage-1 checkpoint)
torchrun --nproc_per_node=1 scripts/training/preference/smpo.py \
  examples/preference/gemma4/gemma4-26b-a4b-seg-smpo.yaml \
  --model_name_or_path rohanarun/gemma4-e4b-sam3-seg-sft \
  --expert_parallel_size 1 \
  --attn_implementation eager \
  --num_train_epochs 1.0 \
  --report_to none
```

### 3. End-to-End Modal Pipeline (`scripts/segmentation/modal_runner.py`)

```bash
modal run scripts/segmentation/modal_runner.py --stage manifest --split train --num-images 3000
modal run scripts/segmentation/modal_runner.py --stage sam3 --split train --hf-dataset-repo rohanarun/gemma4-sam3-seg-sft
modal run scripts/segmentation/modal_runner.py --stage sft --base-model google/gemma-4-E4B-it --hf-model-repo rohanarun/gemma4-e4b-sam3-seg-sft
modal run scripts/segmentation/modal_runner.py --stage pairs --base-model google/gemma-4-E4B-it --max-samples 80 --hf-dataset-repo rohanarun/gemma4-sam3-seg-smpo
modal run scripts/segmentation/modal_runner.py --stage smpo --base-model google/gemma-4-E4B-it --hf-model-repo rohanarun/gemma4-e4b-sam3-seg-smpo
modal run scripts/segmentation/modal_runner.py --stage eval --base-model google/gemma-4-E4B-it --max-samples 50
```

## Platforms used

| Platform | Workload | Hardware / Usage | Why |
| --- | --- | --- | --- |
| **Modal** | OpenImages V7 manifest & parallel image download | 8 vCPU, 16 GB RAM (~0.2 h) | Fast parallel downloads directly onto persistent Modal Volume v2 (`halo-gemma4-seg`) |
| **Modal** | SAM 3 (`unsloth/sam3.1`) mask-to-polygon distillation | 1× NVIDIA H100 80 GB (~1.5 GPU-h) | High-throughput batched SAM 3 inference and round-trip IoU filtering for 3,080 images |
| **Modal** | Stage-1 Halo VLM SFT (3 epochs / 1,335 steps), Stage-2 SMPO pair generation + training (1 epoch / 6 steps), & deterministic evals | 1× NVIDIA H200 141 GB (~3.5 GPU-h total) | Prebuilt `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with ample VRAM for 4096-token VLM batches and K=8 rollouts without OOM |
| **Hugging Face Hub** | Hosting `rohanarun/gemma4-sam3-seg-sft`, `rohanarun/gemma4-sam3-seg-smpo`, `rohanarun/gemma4-sam3-seg-val`, `rohanarun/gemma4-e4b-sam3-seg-sft`, and `rohanarun/gemma4-e4b-sam3-seg-smpo` | Storage & Hub API | Reproducible dataset/checkpoint distribution for Halo training and competition reruns |

## Third-party materials

- **Halo:** [`whitecircle/halo`](https://github.com/whitecircle/halo) (base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- **Gemma 4:** [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (Gemma license)
- **SAM 3:** [`unsloth/sam3.1`](https://huggingface.co/unsloth/sam3.1) / `facebook/sam3`
- **OpenImages V7:** Google OpenImages V7 human-verified image-level labels and images

## Limits

- Reported held-out numbers are single-seed (`seed=42`) on the first 50 of 189 validation examples from `rohanarun/gemma4-sam3-seg-val`; 3-seed evaluation across the full validation set and external human-annotated benchmarks (e.g. RefCOCO) remain future work.
- Stage-2 SMPO was trained on 48 preference pairs (from 80 prompts × `K=8` rollouts); scaling rollout sampling across more prompts is expected to improve polygon precision further.
- Single-polygon-per-instance simplification (`<= 32` vertices) cannot represent disconnected multi-part masks or ultra-fine concavities without mild IoU loss.
- Public writeup URL, X post, and `final_review: true` will be added before final competition cutoff.

## Acknowledgment

- Rules read and accepted by: `@rohanarun`, 2026-12-03
