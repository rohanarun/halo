# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `modal`
- Team lead: `@rohanarun`
- Branch of the public fork that holds the final code: `ft-mistral-super-vision`

## What we did and why

Off-the-shelf `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Pixtral vision tower + Ministral-3 text backbone) rarely follows strict `[0, 1000]` spatial JSON schemas across dense vision and visual-reasoning tasks: on 78 held-out Super-Vision examples across 13 tasks, its macro format validity is only `5.1%` and its macro verifiable reward is `0.2777`.

We built **Super-Vision** in **[Halo](https://github.com/whitecircle/halo)** (`scripts/vision/super_vision_13/` and `examples/sft/ministral3/ministral3-8b-super-vision-13.yaml`): a unified 13-task token-native `[0, 1000]` JSON vision dataset (`rohanarun/Super-Vision-13-dataset`), two-round Halo VLM LoRA SFT recipe with targeted hard-task upsampling (`build_r2_curriculum.py`) targeting the Ministral-3 language model while keeping the Pixtral tower frozen, and deterministic 13-task verifiable evaluation harness. Round-2 post-training of `mistralai/Ministral-3-8B-Instruct-2512-BF16` into [`rohanarun/Super-Vision-Ministral3-8B`](https://huggingface.co/rohanarun/Super-Vision-Ministral3-8B) lifts 13-task macro reward from **0.2777 → 0.6367 (+0.3590, 2.29×; up from 0.5237 in Round 1)** and macro format validity from **5.1% → 92.3%**, improving 11 of 13 tasks (reaching `1.0000` on `doc_ocr_diagram`, `0.9723` on `gui_grounding`, `0.8413` on `meaningful_absence`, and `0.8393` on `causal_hazard`).

## Method

1. **Unified 13-Task Super-Vision Dataset (`scripts/vision/super_vision_13/merge_13task_dataset.py` → `rohanarun/Super-Vision-13-dataset`):**
   - **8 Core Dense & Spatial Vision Tasks (`scripts/vision/`):** `open_vocab_seg` (SAM 3 `unsloth/sam3.1` polygons on OpenImages V7), `referring_seg`, `pointing_count`, `pose_keypoints`, `gui_grounding`, `depth_3d`, `doc_ocr_diagram`, and 3-frame `video_tracking`.
   - **5 Visual Reasoning Tasks (`scripts/vision/reasoning/`):** `counterfactual_physics`, `meaningful_absence`, `sql_over_pixels`, `gaze_intent`, and `causal_hazard`.
   - Every example uses a uniform Arrow-compatible schema (`id, task, split, images, messages, ground_truth_json, meta_json`) with strict `[0, 1000]` integer coordinate JSON targets and deterministic programmatic verifiers.
2. **Halo VLM LoRA SFT (`scripts/training/sft.py`, `examples/sft/ministral3/ministral3-8b-super-vision-13.yaml`):**
   - Fine-tuned `mistralai/Ministral-3-8B-Instruct-2512-BF16` with language-model-only LoRA (`r=32`, `lora_alpha=64` on `.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))`), `use_liger_kernel=false`, `packing=false`, `max_length=6144`, `num_train_epochs=2.0`, `learning_rate=2e-4`, cosine schedule, `30` warmup steps, effective batch size `8`, `assistant_message_template="[/INST]"` on 1× H200 (141 GB), then merged into [`rohanarun/Super-Vision-Ministral3-8B`](https://huggingface.co/rohanarun/Super-Vision-Ministral3-8B).

## Results

Deterministic greedy decoding (`temperature=0.0`, `max_new_tokens=1024`) on 78 held-out examples (`6` per task × `13` tasks) from `rohanarun/Super-Vision-13-dataset` (`eval_sv13_ministral3_r2.json`) on 1× H200 (141 GB):

| Task (`n=6` each) | Base Reward (`Ministral-3-8B`) | Round-2 Tuned Reward (`rohanarun/Super-Vision-Ministral3-8B`) | Delta | Base Format Valid | Round-2 Format Valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| `open_vocab_seg` | **0.3655** | 0.3518 | -0.0136 | 0.0% | 66.7% |
| `referring_seg` | 0.3312 | **0.4744** | +0.1433 | 0.0% | 100.0% |
| `pointing_count` | 0.3784 | **0.6600** | +0.2816 | 0.0% | 100.0% |
| `pose_keypoints` | 0.2219 | **0.4799** | +0.2581 | 0.0% | 83.3% |
| `gui_grounding` | 0.1910 | **0.9723** | +0.7813 | 0.0% | 100.0% |
| `depth_3d` | 0.0766 | **0.4747** | +0.3981 | 0.0% | 100.0% |
| `doc_ocr_diagram` | 0.3105 | **1.0000** | +0.6895 | 0.0% | 100.0% |
| `video_tracking` | **0.3778** | 0.3233 | -0.0545 | 0.0% | 50.0% |
| `counterfactual_physics` | 0.2634 | **0.7637** | +0.5003 | 0.0% | 100.0% |
| `meaningful_absence` | 0.3855 | **0.8413** | +0.4558 | 0.0% | 100.0% |
| `sql_over_pixels` | 0.4999 | **0.6170** | +0.1171 | 16.7% | 100.0% |
| `gaze_intent` | 0.1001 | **0.4794** | +0.3793 | 0.0% | 100.0% |
| `causal_hazard` | 0.1082 | **0.8393** | +0.7311 | 50.0% | 100.0% |
| **MACRO (13 tasks, `n=78`)** | **0.2777** | **0.6367** | **+0.3590 (2.29×)** | **5.1%** | **92.3%** |

## How to reproduce

### 1. Deterministic 13-Task Evaluation (~17 minutes on 1× H200)

```bash
python3 scripts/vision/super_vision_13/eval_super_vision_13.py \
  --baseline-model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --model-name-or-path rohanarun/Super-Vision-Ministral3-8B \
  --eval-dataset /mnt/halo/data/super_vision_13/val.jsonl \
  --max-per-task 6 \
  --max-new-tokens 1024 \
  --temperature 0.0 \
  --output-json eval_sv13_ministral3.json
```

### 2. Halo VLM SFT Training (1× H200)

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py \
  examples/sft/ministral3/ministral3-8b-super-vision-13.yaml \
  --dataset /mnt/halo/data/super_vision_13/train.jsonl \
  --report_to none
```

### 3. End-to-End Modal Pipeline (`scripts/vision/super_vision_13/modal_sv13_runner.py`)

```bash
modal run scripts/vision/super_vision_13/modal_sv13_runner.py \
  --stage sft --base-yaml examples/sft/ministral3/ministral3-8b-super-vision-13.yaml
modal run scripts/vision/super_vision_13/modal_sv13_runner.py \
  --stage eval --baseline-model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --target-model rohanarun/Super-Vision-Ministral3-8B --max-per-task 6
```

## Platforms used

| Platform | Workload | Hardware / Usage | Why |
| --- | --- | --- | --- |
| **Modal** | OpenImages V7 manifest, parallel image download, & 13-task dataset merge | 8 vCPU, 16 GB RAM (~0.3 h) | Fast parallel dataset preparation onto persistent Modal Volume v2 (`halo-gemma4-seg`) |
| **Modal** | SAM 3 (`unsloth/sam3.1`) mask-to-polygon distillation | 1× NVIDIA H100 80 GB (~1.5 GPU-h) | High-throughput batched SAM 3 inference and round-trip IoU filtering |
| **Modal** | `mistralai/Ministral-3-8B-Instruct-2512-BF16` Halo VLM LoRA SFT (2 epochs), LoRA merge, & deterministic 13-task evaluation | 1× NVIDIA H200 141 GB (~2.0 GPU-h) | Prebuilt `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with 141 GB VRAM for 6144-token multi-frame VLM batches |
| **Hugging Face Hub** | Hosting `rohanarun/Super-Vision-Ministral3-8B` and `rohanarun/Super-Vision-13-dataset` | Storage & Hub API | Reproducible dataset and checkpoint distribution for Halo training and competition reruns |

## Third-party materials

- **Halo:** [`whitecircle/halo`](https://github.com/whitecircle/halo) (base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- **Ministral 3:** [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- **SAM 3:** [`unsloth/sam3.1`](https://huggingface.co/unsloth/sam3.1) / `facebook/sam3`
- **OpenImages V7:** Google OpenImages V7 human-verified image-level labels and images

## Limits

- Evaluated with deterministic greedy decoding (`temperature=0.0`, 1 seed) on 6 held-out examples per task (`78` total) from `rohanarun/Super-Vision-13-dataset`.
- Polygon segmentation (`open_vocab_seg`, `referring_seg`) and `video_tracking` show reward regressions relative to base despite improved JSON format compliance (`0% → 33.3%–50.0%`) and would benefit from task-weighted SFT or verifiable-reward RL.
- Public writeup URL, X post, and `final_review: true` will be added before the final competition cutoff.

## Acknowledgment

- Rules read and accepted by: `@rohanarun`, 2026-12-03
