# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `modal`
- Team lead: `@rohanarun`
- Branch of the public fork that holds the final code: `ft-mistral-super-vision`

## What we did and why

Off-the-shelf `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Pixtral vision tower + Ministral-3 text backbone) rarely follows strict `[0, 1000]` spatial JSON schemas across dense vision and visual-reasoning tasks: across all 146 held-out Super-Vision examples spanning 13 tasks, its strict JSON format validity is only `4.6%` and its macro verifiable reward is `0.2713` (95% CI `[24.1%, 30.3%]`).

We built **Super-Vision** in **[Halo](https://github.com/whitecircle/halo)** (`scripts/vision/super_vision_13/` and `examples/sft/ministral3/ministral3-8b-super-vision-13.yaml`): a unified 13-task token-native `[0, 1000]` JSON vision dataset (`rohanarun/Super-Vision-13-dataset`), Halo VLM LoRA SFT recipe with targeted hard-task upsampling (`build_r2_curriculum.py`) targeting the Ministral-3 language model while keeping the Pixtral tower frozen, and deterministic 13-task verifiable evaluation harness (`modal_bench146.py`, `generate_benchmark_charts.py`). Post-training `mistralai/Ministral-3-8B-Instruct-2512-BF16` into [`rohanarun/Super-Vision-Ministral3-8B`](https://huggingface.co/rohanarun/Super-Vision-Ministral3-8B) lifts full-146 13-task macro reward from **0.2713 → 0.6208 (+34.95 pp, 2.29×; 95% bootstrap CI `[58.3%, 66.3%]`)**, strict JSON format validity from **4.6% → 91.0%**, and pass@0.7 from **6.3% → 43.2%**, improving **all 13 tasks** (reaching `1.0000` on `doc_ocr_diagram`, `0.9550` on `gui_grounding`, `0.8583` on `causal_hazard`, and `0.7466` on `counterfactual_physics`).

## Method

1. **Unified 13-Task Super-Vision Dataset (`scripts/vision/super_vision_13/merge_13task_dataset.py` → `rohanarun/Super-Vision-13-dataset`):**
   - **8 Core Dense & Spatial Vision Tasks (`scripts/vision/`):** `open_vocab_seg` (SAM 3 `unsloth/sam3.1` polygons on OpenImages V7), `referring_seg`, `pointing_count`, `pose_keypoints`, `gui_grounding`, `depth_3d`, `doc_ocr_diagram`, and 3-frame `video_tracking`.
   - **5 Visual Reasoning Tasks (`scripts/vision/reasoning/`):** `counterfactual_physics`, `meaningful_absence`, `sql_over_pixels`, `gaze_intent`, and `causal_hazard`.
   - Every example uses a uniform Arrow-compatible schema (`id, task, split, images, messages, ground_truth_json, meta_json`) with strict `[0, 1000]` integer coordinate JSON targets and deterministic programmatic verifiers.
2. **Halo VLM LoRA SFT (`scripts/training/sft.py`, `examples/sft/ministral3/ministral3-8b-super-vision-13.yaml`):**
   - Fine-tuned `mistralai/Ministral-3-8B-Instruct-2512-BF16` with language-model-only LoRA (`r=32`, `lora_alpha=64` on `.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))`), `use_liger_kernel=false`, `packing=false`, `max_length=6144`, `num_train_epochs=2.0`, `learning_rate=2e-4`, cosine schedule, `30` warmup steps, effective batch size `8`, `assistant_message_template="[/INST]"` on 1× H200 (141 GB), then merged into [`rohanarun/Super-Vision-Ministral3-8B`](https://huggingface.co/rohanarun/Super-Vision-Ministral3-8B).

## Results

Deterministic greedy decoding (`temperature=0.0`, `max_new_tokens=1024`) on **all 146 held-out examples** (`12` each for 8 core spatial/dense tasks + `10` each for 5 visual reasoning tasks) from `rohanarun/Super-Vision-13-dataset` (`bench146_ministral3.json`) on 1× H200 (141 GB), with 1,000-resample stratified bootstrap 95% confidence intervals:

| Task | `n` | Base Reward (`Ministral-3-8B`) | Tuned Reward (`rohanarun/Super-Vision-Ministral3-8B`) | Delta | Base Format Valid | Tuned Format Valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `open_vocab_seg` | 12 | 0.3739 | **0.4057** | +0.0318 | 0.0% | 66.7% |
| `referring_seg` | 12 | 0.3496 | **0.4696** | +0.1200 | 0.0% | 83.3% |
| `pointing_count` | 12 | 0.3841 | **0.6191** | +0.2350 | 0.0% | 100.0% |
| `pose_keypoints` | 12 | 0.1935 | **0.4039** | +0.2104 | 0.0% | 83.3% |
| `gui_grounding` | 12 | 0.2534 | **0.9550** | +0.7016 | 0.0% | 100.0% |
| `depth_3d` | 12 | 0.1258 | **0.4918** | +0.3660 | 0.0% | 100.0% |
| `doc_ocr_diagram` | 12 | 0.3062 | **1.0000** | +0.6938 | 0.0% | 100.0% |
| `video_tracking` | 12 | 0.2838 | **0.3381** | +0.0543 | 0.0% | 50.0% |
| `counterfactual_physics` | 10 | 0.3124 | **0.7466** | +0.4343 | 0.0% | 100.0% |
| `meaningful_absence` | 10 | 0.2611 | **0.6482** | +0.3871 | 0.0% | 100.0% |
| `sql_over_pixels` | 10 | 0.4699 | **0.6466** | +0.1767 | 10.0% | 100.0% |
| `gaze_intent` | 10 | 0.0681 | **0.4874** | +0.4193 | 0.0% | 100.0% |
| `causal_hazard` | 10 | 0.1449 | **0.8583** | +0.7134 | 50.0% | 100.0% |
| **MACRO (13 tasks)** | **146** | **0.2713** `[24.1%, 30.3%]` | **0.6208** `[58.3%, 66.3%]` | **+34.95 pp (2.29×)** | **4.6%** | **91.0%** |

- **Pass@0.7 (macro):** `6.3% → 43.2%` (+36.92 pp)
- **Micro reward (`N=146`):** `0.2726 → 0.6169` (+34.43 pp)

## How to reproduce

### 1. Deterministic Full-146 13-Task Evaluation (~21 minutes on 1× H200)

```bash
python3 scripts/vision/super_vision_13/eval_super_vision_13.py \
  --baseline-model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --model-name-or-path rohanarun/Super-Vision-Ministral3-8B \
  --eval-dataset rohanarun/Super-Vision-13-dataset \
  --split validation \
  --max-per-task 0 \
  --max-new-tokens 1024 \
  --temperature 0.0 \
  --output-json bench146_ministral3.json
```

### 2. Halo VLM SFT Training (1× H200)

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py \
  examples/sft/ministral3/ministral3-8b-super-vision-13.yaml \
  --dataset rohanarun/Super-Vision-13-dataset \
  --report_to none
```

### 3. End-to-End Modal Pipeline (`scripts/vision/super_vision_13/modal_sv13_runner.py` & `modal_bench146.py`)

```bash
modal run scripts/vision/super_vision_13/modal_sv13_runner.py \
  --stage sft --base-yaml examples/sft/ministral3/ministral3-8b-super-vision-13.yaml
modal run scripts/vision/super_vision_13/modal_bench146.py --models ministral3
python3 scripts/vision/super_vision_13/generate_benchmark_charts.py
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

- Evaluated with deterministic greedy decoding (`temperature=0.0`, 1 seed) across all 146 held-out examples (`12` each for 8 core tasks, `10` each for 5 reasoning tasks) from `rohanarun/Super-Vision-13-dataset`.
- `open_vocab_seg` (`66.7%` format validity) and 3-frame `video_tracking` (`50.0%` format validity) show the smallest reward gains despite large format-compliance improvements and would benefit from task-weighted SFT or verifiable-reward RL.
- Public writeup URL, X post, and `final_review: true` will be added before the final competition cutoff.

## Acknowledgment

- Rules read and accepted by: `@rohanarun`, 2026-12-03
