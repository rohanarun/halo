# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: `modal`
- Team lead: `@rohanarun`
- Branch of the public fork that holds the final code: `ft-gemma-seg`

## What we did and why

Base `google/gemma-4-E4B-it` struggles to follow open-vocabulary JSON polygon segmentation instructions out of the box: on held-out prompts it frequently emits Gemma's internal `<unused...>` mask tokens instead of valid `[0, 1000]` JSON polygons (`format_valid_rate = 0.2200`, `mIoU = 0.0563`) and hallucinates objects on 23.1% of absent-concept prompts (`neg_fpr = 0.2308`).

We built an end-to-end synthetic distillation, post-training, and verifiable evaluation pipeline for Gemma 4 in **[Halo](https://github.com/whitecircle/halo)** (`scripts/segmentation/` and `examples/{sft,preference}/gemma4/`) that teaches `google/gemma-4-E4B-it` to emit clean, token-native `[0, 1000]` JSON polygons (`[{"label", "box_2d", "polygon"}, ...]`) for arbitrary object concepts and `[]` when the concept is absent.

## Method

1. **OpenImages V7 Prompt Manifest (`scripts/segmentation/build_openimages_manifest.py`):** Sampled human-verified positive and negative image-level labels from OpenImages V7 (`3,000` train images and `80` disjoint validation images).
2. **SAM 3 Polygon Distillation (`scripts/segmentation/generate_sam3_seg_data.py`):** Ran `unsloth/sam3.1` on Modal H100 (`score_threshold=0.55`, `mask_threshold=0.50`), extracted contours with OpenCV, binary-searched Douglas-Peucker simplification to ≤ 32 integer vertices in `[0, 1000]` space, and kept only instances with area ratio in `[0.005, 0.95]` and round-trip rasterized IoU ≥ 0.90. Hard-negative prompts were verified against SAM 3 and discarded if SAM 3 detected the concept with confidence ≥ 0.35.
   - **Train dataset (`rohanarun/gemma4-sam3-seg-sft`):** 4,173 rows (`2,533` positive / `1,640` hard-negative) across `1,622` unique images and `383` concepts (`5,244` polygon instances; mean round-trip IoU `0.9734`, mean `30.4` vertices/polygon).
   - **Held-out val dataset (`rohanarun/gemma4-sam3-seg-val`):** 189 rows (`129` positive / `60` hard-negative) across `78` unique images and `87` concepts (`266` polygon instances; mean round-trip IoU `0.9743`, mean `30.9` vertices/polygon).
3. **Stage-1 Halo VLM SFT (`scripts/training/sft.py`):** Fine-tuned `google/gemma-4-E4B-it` with LoRA (`r=32`, `lora_alpha=64` on `q_proj, k_proj, v_proj, o_proj`) for 3 epochs (`1,335` steps, `learning_rate=2e-4`, cosine schedule, `30` warmup steps, effective batch size `8`, `max_length=4096`, `packing=false`, `attn_implementation=eager`, `seed=42`) on 1× H200 (141 GB), producing [`rohanarun/gemma4-e4b-sam3-seg-sft`](https://huggingface.co/rohanarun/gemma4-e4b-sam3-seg-sft).
4. **Verifiable Reward & Stage-2 SMPO (`scripts/segmentation/polygon_seg_reward.py`, `build_smpo_pairs.py`, `examples/preference/gemma4/gemma4-26b-a4b-seg-smpo.yaml`):** Defined a composite verifiable reward `0.20 * R_format + 0.60 * R_iou + 0.20 * R_count` using Hungarian-matched mask IoU on a 256×256 grid for deterministic evaluation and Stage-2 Halo VLM SMPO preference pair generation.

## Results

Deterministic held-out evaluation (`eval_sft1335_val50.json`, `seed=42`, greedy decoding `temperature=0.0`, 256×256 raster grid) on the first 50 examples of `rohanarun/gemma4-sam3-seg-val` (`37` positive, `13` hard-negative) on 1× H200 (141 GB):

| Metric | Base (`google/gemma-4-E4B-it`) | Stage-1 SFT (`checkpoint-1335`) | Delta |
| --- | ---: | ---: | ---: |
| `mIoU` (union-mask, primary) | 0.0563 | **0.2911** | +0.2348 (5.17×) |
| `cIoU` (cumulative) | 0.0844 | **0.3324** | +0.2479 (3.94×) |
| `hungarian_mIoU` (instance) | 0.0427 | **0.2656** | +0.2229 (6.22×) |
| `neg_fpr` (lower is better) | 0.2308 | **0.0000** | -0.2308 |
| `neg_tnr` | 0.7692 | **1.0000** | +0.2308 |
| `format_valid_rate` | 0.2200 | **0.9400** | +0.7200 |
| `count_exact_acc` | 0.2400 | **0.5400** | +0.3000 |
| `mean_reward` | 0.2489 | **0.6058** | +0.3569 |

## How to reproduce

### 1. Deterministic Evaluation (~6 minutes on 1× H200)

```bash
python3 scripts/segmentation/eval_segmentation.py \
  --model-name-or-path google/gemma-4-E4B-it \
  --adapter-path rohanarun/gemma4-e4b-sam3-seg-sft \
  --baseline-model google/gemma-4-E4B-it \
  --eval-dataset rohanarun/gemma4-sam3-seg-val \
  --split train \
  --max-samples 50 \
  --seed 42 \
  --output-json eval_sft1335_val50.json
```

### 2. Stage-1 Halo VLM SFT Training (1× H200)

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py \
  examples/sft/gemma4/gemma4-26b-a4b-seg-sft.yaml \
  --model_name_or_path google/gemma-4-E4B-it \
  --expert_parallel_size 1 \
  --attn_implementation eager \
  --learning_rate 2e-4 \
  --num_train_epochs 3.0 \
  --report_to none
```

### 3. End-to-End Modal Pipeline (`scripts/segmentation/modal_runner.py`)

```bash
modal run scripts/segmentation/modal_runner.py --stage manifest --split train --num-images 3000
modal run scripts/segmentation/modal_runner.py --stage sam3 --split train --hf-dataset-repo rohanarun/gemma4-sam3-seg-sft
modal run scripts/segmentation/modal_runner.py --stage sft --base-model google/gemma-4-E4B-it --hf-model-repo rohanarun/gemma4-e4b-sam3-seg-sft
modal run scripts/segmentation/modal_runner.py --stage eval --base-model google/gemma-4-E4B-it --max-samples 50
```

## Platforms used

| Platform | Workload | Hardware / Usage | Why |
| --- | --- | --- | --- |
| **Modal** | OpenImages V7 manifest & parallel image download | 8 vCPU, 16 GB RAM (~0.2 h) | Fast parallel downloads directly onto persistent Modal Volume v2 (`halo-gemma4-seg`) |
| **Modal** | SAM 3 (`unsloth/sam3.1`) mask-to-polygon distillation | 1× NVIDIA H100 80 GB (~1.5 GPU-h) | High-throughput batched SAM 3 inference and round-trip IoU filtering for 3,080 images |
| **Modal** | Stage-1 Halo VLM SFT (3 epochs / 1,335 steps), Stage-2 SMPO, & deterministic eval | 1× NVIDIA H200 141 GB (~2.5 GPU-h for SFT + eval) | Prebuilt `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with ample VRAM for 4096-token VLM batches without OOM |
| **Hugging Face Hub** | Hosting `rohanarun/gemma4-sam3-seg-sft`, `rohanarun/gemma4-sam3-seg-val`, and `rohanarun/gemma4-e4b-sam3-seg-sft` | Storage & Hub API | Reproducible dataset/checkpoint distribution for Halo training and competition reruns |

## Third-party materials

- **Halo:** [`whitecircle/halo`](https://github.com/whitecircle/halo) (base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- **Gemma 4:** [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (Gemma license)
- **SAM 3:** [`unsloth/sam3.1`](https://huggingface.co/unsloth/sam3.1) / `facebook/sam3`
- **OpenImages V7:** Google OpenImages V7 human-verified image-level labels and images

## Limits

- Reported held-out numbers are single-seed (`seed=42`) on the first 50 of 189 validation examples from `rohanarun/gemma4-sam3-seg-val`; 3-seed evaluation across the full validation set and external human-annotated benchmarks (e.g. RefCOCO) remain future work.
- Single-polygon-per-instance simplification (`<= 32` vertices) cannot represent disconnected multi-part masks or ultra-fine concavities without mild IoU loss.
- Stage-2 SMPO preference tuning is in progress; public writeup URL, X post, and `final_review: true` will be added before final submission.

## Acknowledgment

- Rules read and accepted by: `@rohanarun`, 2026-12-03
