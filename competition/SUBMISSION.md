# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`
- Team lead: `@rohanarun`
- Branch of the public fork that holds the final code: `ft-inkling-super-vision`

## What we did and why

Off-the-shelf `thinkingmachines/Inkling-2-Mini` fails to emit valid `[0, 1000]` spatial JSON across all 13 Super-Vision tasks: on 78 held-out examples (`6` per task), its macro format validity is `0.0%` and its macro verifiable reward is `0.1055`.

We built **Super-Vision** in **[Halo](https://github.com/whitecircle/halo)** (`scripts/vision/super_vision_13/` and `examples/sft/inkling2/inkling2-mini-super-vision-13.yaml`): a unified 13-task token-native `[0, 1000]` JSON vision dataset (`rohanarun/Super-Vision-13-dataset`), two-round Halo VLM LoRA SFT recipe with targeted hard-task upsampling (`build_r2_curriculum.py`) for Inkling-2-Mini (EP1, experts frozen, text-tower self-attention LoRA), and deterministic 13-task verifiable evaluation harness. Round-2 post-training of `thinkingmachines/Inkling-2-Mini` into [`rohanarun/Super-Vision-Inkling2-Mini`](https://huggingface.co/rohanarun/Super-Vision-Inkling2-Mini) lifts 13-task macro reward from **0.1055 → 0.5563 (+0.4509, 5.28×; up from 0.5339 in Round 1)** and macro format validity from **0.0% → 71.8%**, improving **every single one of the 13 tasks** (reaching `0.9877` on `gui_grounding`, `0.9859` on `doc_ocr_diagram`, `0.7903` on `meaningful_absence`, and `0.7413` on `counterfactual_physics`).

## Method

1. **Unified 13-Task Super-Vision Dataset (`scripts/vision/super_vision_13/merge_13task_dataset.py` → `rohanarun/Super-Vision-13-dataset`):**
   - **8 Core Dense & Spatial Vision Tasks (`scripts/vision/`):** `open_vocab_seg` (SAM 3 `unsloth/sam3.1` polygons on OpenImages V7), `referring_seg`, `pointing_count`, `pose_keypoints`, `gui_grounding`, `depth_3d`, `doc_ocr_diagram`, and 3-frame `video_tracking`.
   - **5 Visual Reasoning Tasks (`scripts/vision/reasoning/`):** `counterfactual_physics`, `meaningful_absence`, `sql_over_pixels`, `gaze_intent`, and `causal_hazard`.
   - Every example uses a uniform Arrow-compatible schema (`id, task, split, images, messages, ground_truth_json, meta_json`) with strict `[0, 1000]` integer coordinate JSON targets and deterministic programmatic verifiers.
2. **Halo VLM LoRA SFT (`scripts/training/sft.py`, `examples/sft/inkling2/inkling2-mini-super-vision-13.yaml`):**
   - Fine-tuned `thinkingmachines/Inkling-2-Mini` on 1× H200 (141 GB, EP1, `moe_balancing=none`, experts frozen) with text-tower self-attention LoRA (`r=32`, `lora_alpha=64` on `.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear`), `packing=false`, `max_length=8192`, `num_train_epochs=2.0`, `learning_rate=1e-4`, cosine schedule, `20` warmup steps, effective batch size `8`, `assistant_message_template="<|message_model|>"`, then merged into [`rohanarun/Super-Vision-Inkling2-Mini`](https://huggingface.co/rohanarun/Super-Vision-Inkling2-Mini).

## Results

Deterministic greedy decoding (`temperature=0.0`, `max_new_tokens=512`) on 78 held-out examples (`6` per task × `13` tasks) from `rohanarun/Super-Vision-13-dataset` (`eval_sv13_inkling2_r2.json`) on 1× H200 (141 GB):

| Task (`n=6` each) | Base Reward (`Inkling-2-Mini`) | Round-2 Tuned Reward (`rohanarun/Super-Vision-Inkling2-Mini`) | Delta | Base Format Valid | Round-2 Format Valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| `open_vocab_seg` | 0.0000 | **0.2082** | +0.2082 | 0.0% | 33.3% |
| `referring_seg` | 0.0000 | **0.1792** | +0.1792 | 0.0% | 33.3% |
| `pointing_count` | 0.1500 | **0.5892** | +0.4392 | 0.0% | 100.0% |
| `pose_keypoints` | 0.0000 | **0.5225** | +0.5225 | 0.0% | 83.3% |
| `gui_grounding` | 0.7542 | **0.9877** | +0.2335 | 0.0% | 100.0% |
| `depth_3d` | 0.0000 | **0.1053** | +0.1053 | 0.0% | 16.7% |
| `doc_ocr_diagram` | 0.0000 | **0.9859** | +0.9859 | 0.0% | 100.0% |
| `video_tracking` | 0.0000 | **0.2125** | +0.2125 | 0.0% | 16.7% |
| `counterfactual_physics` | 0.0000 | **0.7413** | +0.7413 | 0.0% | 100.0% |
| `meaningful_absence` | 0.1500 | **0.7903** | +0.6403 | 0.0% | 100.0% |
| `sql_over_pixels` | 0.1500 | **0.6114** | +0.4614 | 0.0% | 83.3% |
| `gaze_intent` | 0.0000 | **0.6717** | +0.6717 | 0.0% | 100.0% |
| `causal_hazard` | 0.1667 | **0.6271** | +0.4604 | 0.0% | 66.7% |
| **MACRO (13 tasks, `n=78`)** | **0.1055** | **0.5563** | **+0.4509 (5.28×)** | **0.0%** | **71.8%** |

## How to reproduce

### 1. Deterministic 13-Task Evaluation (~28 minutes on 1× H200)

```bash
python3 scripts/vision/super_vision_13/eval_super_vision_13.py \
  --baseline-model thinkingmachines/Inkling-2-Mini \
  --model-name-or-path rohanarun/Super-Vision-Inkling2-Mini \
  --eval-dataset /mnt/halo/data/super_vision_13/val.jsonl \
  --max-per-task 6 \
  --max-new-tokens 512 \
  --temperature 0.0 \
  --output-json eval_sv13_inkling2.json
```

### 2. Halo VLM SFT Training (1× H200)

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py \
  examples/sft/inkling2/inkling2-mini-super-vision-13.yaml \
  --dataset /mnt/halo/data/super_vision_13/train.jsonl \
  --report_to none
```

### 3. End-to-End Modal Pipeline (`scripts/vision/super_vision_13/modal_sv13_runner.py`)

```bash
modal run scripts/vision/super_vision_13/modal_sv13_runner.py \
  --stage sft --base-yaml examples/sft/inkling2/inkling2-mini-super-vision-13.yaml
modal run scripts/vision/super_vision_13/modal_sv13_runner.py \
  --stage eval --baseline-model thinkingmachines/Inkling-2-Mini \
  --target-model rohanarun/Super-Vision-Inkling2-Mini --max-per-task 6 --max-new-tokens 512
```

## Platforms used

| Platform | Workload | Hardware / Usage | Why |
| --- | --- | --- | --- |
| **Modal** | OpenImages V7 manifest, parallel image download, & 13-task dataset merge | 8 vCPU, 16 GB RAM (~0.3 h) | Fast parallel dataset preparation onto persistent Modal Volume v2 (`halo-gemma4-seg`) |
| **Modal** | SAM 3 (`unsloth/sam3.1`) mask-to-polygon distillation | 1× NVIDIA H100 80 GB (~1.5 GPU-h) | High-throughput batched SAM 3 inference and round-trip IoU filtering |
| **Modal** | `thinkingmachines/Inkling-2-Mini` Halo VLM LoRA SFT (2 epochs, EP1), LoRA merge, & deterministic 13-task evaluation | 1× NVIDIA H200 141 GB (~2.5 GPU-h) | Prebuilt `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with 141 GB VRAM for 8192-token multi-frame MoE VLM training |
| **Hugging Face Hub** | Hosting `rohanarun/Super-Vision-Inkling2-Mini` and `rohanarun/Super-Vision-13-dataset` | Storage & Hub API | Reproducible dataset and checkpoint distribution for Halo training and competition reruns |

## Third-party materials

- **Halo:** [`whitecircle/halo`](https://github.com/whitecircle/halo) (base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- **Inkling-2-Mini:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **SAM 3:** [`unsloth/sam3.1`](https://huggingface.co/unsloth/sam3.1) / `facebook/sam3`
- **OpenImages V7:** Google OpenImages V7 human-verified image-level labels and images

## Limits

- Evaluated with deterministic greedy decoding (`temperature=0.0`, 1 seed, `max_new_tokens=512`) on 6 held-out examples per task (`78` total) from `rohanarun/Super-Vision-13-dataset`.
- The 512-token generation cap can truncate verbose dense outputs (`depth_3d`, `video_tracking`, `open_vocab_seg`); increasing `max_new_tokens` and adding verifiable-reward RL are expected to improve those tasks further.
- Public writeup URL, X post, and `final_review: true` will be added before the final competition cutoff.

## Acknowledgment

- Rules read and accepted by: `@rohanarun`, 2026-12-03
