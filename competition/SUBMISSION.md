# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`
- Team lead: `@rohanarun`
- Branch of the public fork that holds the final code: `ft-inkling-super-vision`

## What we did and why

Off-the-shelf `thinkingmachines/Inkling-2-Mini` fails to emit valid `[0, 1000]` spatial JSON across all 13 Super-Vision tasks: across all 146 held-out examples, its strict JSON format validity is `0.0%` and its macro verifiable reward is `0.0708` (95% CI `[4.2%, 10.3%]`).

We built **Super-Vision** in **[Halo](https://github.com/whitecircle/halo)** (`scripts/vision/super_vision_13/` and `examples/sft/inkling2/inkling2-mini-super-vision-13.yaml`): a unified 13-task token-native `[0, 1000]` JSON vision dataset (`rohanarun/Super-Vision-13-dataset`), Halo VLM LoRA SFT recipe with targeted hard-task upsampling (`build_r2_curriculum.py`) for Inkling-2-Mini (EP1, experts frozen, text-tower self-attention LoRA), and deterministic 13-task verifiable evaluation harness (`modal_bench146.py`, `generate_benchmark_charts.py`). Post-training `thinkingmachines/Inkling-2-Mini` into [`rohanarun/Super-Vision-Inkling2-Mini`](https://huggingface.co/rohanarun/Super-Vision-Inkling2-Mini) lifts full-146 13-task macro reward from **0.0708 → 0.5635 (+49.27 pp, 7.96×; 95% bootstrap CI `[51.7%, 61.3%]`)**, strict JSON format validity from **0.0% → 74.9%**, and pass@0.7 from **6.7% → 48.7%**, improving **every single one of the 13 tasks** (reaching `0.9799` on `gui_grounding`, `0.9733` on `doc_ocr_diagram`, `0.8476` on `meaningful_absence`, and `0.7677` on `counterfactual_physics`).

## Method

1. **Unified 13-Task Super-Vision Dataset (`scripts/vision/super_vision_13/merge_13task_dataset.py` → `rohanarun/Super-Vision-13-dataset`):**
   - **8 Core Dense & Spatial Vision Tasks (`scripts/vision/`):** `open_vocab_seg` (SAM 3 `unsloth/sam3.1` polygons on OpenImages V7), `referring_seg`, `pointing_count`, `pose_keypoints`, `gui_grounding`, `depth_3d`, `doc_ocr_diagram`, and 3-frame `video_tracking`.
   - **5 Visual Reasoning Tasks (`scripts/vision/reasoning/`):** `counterfactual_physics`, `meaningful_absence`, `sql_over_pixels`, `gaze_intent`, and `causal_hazard`.
   - Every example uses a uniform Arrow-compatible schema (`id, task, split, images, messages, ground_truth_json, meta_json`) with strict `[0, 1000]` integer coordinate JSON targets and deterministic programmatic verifiers.
2. **Halo VLM LoRA SFT (`scripts/training/sft.py`, `examples/sft/inkling2/inkling2-mini-super-vision-13.yaml`):**
   - Fine-tuned `thinkingmachines/Inkling-2-Mini` on 1× H200 (141 GB, EP1, `moe_balancing=none`, experts frozen) with text-tower self-attention LoRA (`r=32`, `lora_alpha=64` on `.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear`), `packing=false`, `max_length=8192`, `num_train_epochs=2.0`, `learning_rate=1e-4`, cosine schedule, `20` warmup steps, effective batch size `8`, `assistant_message_template="<|message_model|>"`, published as a combined r=64 PEFT LoRA adapter at [`rohanarun/Super-Vision-Inkling2-Mini`](https://huggingface.co/rohanarun/Super-Vision-Inkling2-Mini).

## Results

Deterministic greedy decoding (`temperature=0.0`, `max_new_tokens=512`) on **all 146 held-out examples** (`12` each for 8 core spatial/dense tasks + `10` each for 5 visual reasoning tasks) from `rohanarun/Super-Vision-13-dataset` (`bench146_inkling2.json`) on 1× H200 (141 GB), with 1,000-resample stratified bootstrap 95% confidence intervals:

| Task | `n` | Base Reward (`Inkling-2-Mini`) | Tuned Reward (`rohanarun/Super-Vision-Inkling2-Mini`) | Delta | Base Format Valid | Tuned Format Valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `open_vocab_seg` | 12 | 0.0000 | **0.2377** | +0.2377 | 0.0% | 33.3% |
| `referring_seg` | 12 | 0.0000 | **0.3717** | +0.3717 | 0.0% | 58.3% |
| `pointing_count` | 12 | 0.0750 | **0.6490** | +0.5740 | 0.0% | 100.0% |
| `pose_keypoints` | 12 | 0.0000 | **0.5294** | +0.5294 | 0.0% | 91.7% |
| `gui_grounding` | 12 | 0.5649 | **0.9799** | +0.4150 | 0.0% | 100.0% |
| `depth_3d` | 12 | 0.0000 | **0.1627** | +0.1627 | 0.0% | 33.3% |
| `doc_ocr_diagram` | 12 | 0.0000 | **0.9733** | +0.9733 | 0.0% | 100.0% |
| `video_tracking` | 12 | 0.0000 | **0.1523** | +0.1523 | 0.0% | 16.7% |
| `counterfactual_physics` | 10 | 0.0000 | **0.7677** | +0.7677 | 0.0% | 100.0% |
| `meaningful_absence` | 10 | 0.0900 | **0.8476** | +0.7576 | 0.0% | 100.0% |
| `sql_over_pixels` | 10 | 0.0900 | **0.5701** | +0.4801 | 0.0% | 80.0% |
| `gaze_intent` | 10 | 0.0000 | **0.4442** | +0.4442 | 0.0% | 90.0% |
| `causal_hazard` | 10 | 0.1000 | **0.6399** | +0.5399 | 0.0% | 70.0% |
| **MACRO (13 tasks)** | **146** | **0.0708** `[4.2%, 10.3%]` | **0.5635** `[51.7%, 61.3%]` | **+49.27 pp (7.96×)** | **0.0%** | **74.9%** |

- **Pass@0.7 (macro):** `6.7% → 48.7%` (+42.05 pp)
- **Micro reward (`N=146`):** `0.0718 → 0.5573` (+48.55 pp)

## How to reproduce

### 1. Deterministic Full-146 13-Task Evaluation (~80 minutes on 1× H200, or sharded via `modal_bench146.py`)

```bash
python3 scripts/vision/super_vision_13/eval_super_vision_13.py \
  --baseline-model thinkingmachines/Inkling-2-Mini \
  --model-name-or-path thinkingmachines/Inkling-2-Mini \
  --adapter-path rohanarun/Super-Vision-Inkling2-Mini \
  --eval-dataset rohanarun/Super-Vision-13-dataset \
  --split validation \
  --max-per-task 0 \
  --max-new-tokens 512 \
  --temperature 0.0 \
  --output-json bench146_inkling2.json
```

### 2. Halo VLM SFT Training (1× H200)

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py \
  examples/sft/inkling2/inkling2-mini-super-vision-13.yaml \
  --dataset rohanarun/Super-Vision-13-dataset \
  --report_to none
```

### 3. End-to-End Modal Pipeline (`scripts/vision/super_vision_13/modal_sv13_runner.py` & `modal_bench146.py`)

```bash
modal run scripts/vision/super_vision_13/modal_sv13_runner.py \
  --stage sft --base-yaml examples/sft/inkling2/inkling2-mini-super-vision-13.yaml
modal run scripts/vision/super_vision_13/modal_bench146.py --models inkling2
python3 scripts/vision/super_vision_13/generate_benchmark_charts.py
```

## Platforms used

| Platform | Workload | Hardware / Usage | Why |
| --- | --- | --- | --- |
| **Modal** | OpenImages V7 manifest, parallel image download, & 13-task dataset merge | 8 vCPU, 16 GB RAM (~0.3 h) | Fast parallel dataset preparation onto persistent Modal Volume v2 (`halo-gemma4-seg`) |
| **Modal** | SAM 3 (`unsloth/sam3.1`) mask-to-polygon distillation | 1× NVIDIA H100 80 GB (~1.5 GPU-h) | High-throughput batched SAM 3 inference and round-trip IoU filtering |
| **Modal** | `thinkingmachines/Inkling-2-Mini` Halo VLM LoRA SFT (2 epochs, EP1), combined r=64 PEFT LoRA adapter, & deterministic 13-task evaluation | 1× NVIDIA H200 141 GB (~2.5 GPU-h) | Prebuilt `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with 141 GB VRAM for 8192-token multi-frame MoE VLM training |
| **Hugging Face Hub** | Hosting `rohanarun/Super-Vision-Inkling2-Mini` and `rohanarun/Super-Vision-13-dataset` | Storage & Hub API | Reproducible dataset and checkpoint distribution for Halo training and competition reruns |

## Third-party materials

- **Halo:** [`whitecircle/halo`](https://github.com/whitecircle/halo) (base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- **Inkling-2-Mini:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **SAM 3:** [`unsloth/sam3.1`](https://huggingface.co/unsloth/sam3.1) / `facebook/sam3`
- **OpenImages V7:** Google OpenImages V7 human-verified image-level labels and images

## Limits

- Evaluated with deterministic greedy decoding (`temperature=0.0`, 1 seed, `max_new_tokens=512`) across all 146 held-out examples (`12` each for 8 core tasks, `10` each for 5 reasoning tasks) from `rohanarun/Super-Vision-13-dataset`.
- The 512-token generation cap can truncate verbose dense outputs (`depth_3d`, `video_tracking`, `open_vocab_seg`); increasing `max_new_tokens` and adding verifiable-reward RL are expected to improve those tasks further.
- Public writeup URL, X post, and `final_review: true` will be added before the final competition cutoff.

## Acknowledgment

- Rules read and accepted by: `@rohanarun`, 2026-12-03
