# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-9B`
- Best-use tracks: `modal`
- Team lead: `@rohanarun`
- Branch of the public fork that holds the final code: `ft-hf-super-vision`

## What we did and why

Off-the-shelf `Qwen/Qwen3.5-9B` (natively multimodal, evaluated with `enable_thinking=False` for direct structured JSON emission) rarely adheres to strict `[0, 1000]` spatial JSON schemas across dense vision and visual-reasoning tasks: across all 146 held-out Super-Vision examples spanning 13 tasks, its strict JSON format validity is only `3.8%` and its macro verifiable reward is `0.1328` (95% CI `[10.3%, 16.6%]`).

We built **Super-Vision** in **[Halo](https://github.com/whitecircle/halo)** (`scripts/vision/super_vision_13/` and `examples/sft/qwen3_5/qwen3.5-9b-vl-super-vision-13.yaml`): a unified 13-task token-native `[0, 1000]` JSON vision dataset (`rohanarun/Super-Vision-13-dataset`), two-round Halo VLM LoRA SFT recipe with targeted hard-task upsampling (`build_r2_curriculum.py`), and deterministic 13-task verifiable evaluation harness (`modal_bench146.py`, `generate_benchmark_charts.py`). Round-2 post-training of `Qwen/Qwen3.5-9B` into [`rohanarun/Super-Vision-Qwen3.5-9B`](https://huggingface.co/rohanarun/Super-Vision-Qwen3.5-9B) lifts full-146 13-task macro reward from **0.1328 → 0.7142 (+58.14 pp, 5.38×; 95% bootstrap CI `[66.8%, 75.9%]`)**, strict JSON format validity from **3.8% → 88.7%**, and pass@0.7 from **4.6% → 64.9%**, improving **every single one of the 13 tasks** (reaching `0.87–1.00` on `doc_ocr_diagram`, `gui_grounding`, `counterfactual_physics`, `meaningful_absence`, and `causal_hazard`, and lifting `referring_seg` from `0.0000 → 0.6574`).

## Method

1. **Unified 13-Task Super-Vision Dataset (`scripts/vision/super_vision_13/merge_13task_dataset.py` → `rohanarun/Super-Vision-13-dataset`):**
   - **8 Core Dense & Spatial Vision Tasks (`scripts/vision/`):** `open_vocab_seg` (SAM 3 `unsloth/sam3.1` polygons on OpenImages V7), `referring_seg`, `pointing_count`, `pose_keypoints`, `gui_grounding`, `depth_3d`, `doc_ocr_diagram`, and 3-frame `video_tracking`.
   - **5 Visual Reasoning Tasks (`scripts/vision/reasoning/`):** `counterfactual_physics`, `meaningful_absence`, `sql_over_pixels`, `gaze_intent`, and `causal_hazard`.
   - Every example uses a uniform Arrow-compatible schema (`id, task, split, images, messages, ground_truth_json, meta_json`) with strict `[0, 1000]` integer coordinate JSON targets and deterministic programmatic verifiers.
2. **Halo VLM LoRA SFT (`scripts/training/sft.py`, `examples/sft/qwen3_5/qwen3.5-9b-vl-super-vision-13.yaml`):**
   - Fine-tuned `Qwen/Qwen3.5-9B` with language-model LoRA (`r=32`, `lora_alpha=64` on `.*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)`), `attn_implementation=flash_attention_2`, `packing=false`, `max_length=6144`, `num_train_epochs=2.0`, `learning_rate=1e-4`, cosine schedule, `30` warmup steps, effective batch size `8`, `assistant_message_template="<|im_start|>assistant\n"` on 1× H200 (141 GB), then merged into [`rohanarun/Super-Vision-Qwen3.5-9B`](https://huggingface.co/rohanarun/Super-Vision-Qwen3.5-9B).

## Results

Deterministic greedy decoding (`temperature=0.0`, `max_new_tokens=1024`, `enable_thinking=False`) on **all 146 held-out examples** (`12` each for 8 core spatial/dense tasks + `10` each for 5 visual reasoning tasks) from `rohanarun/Super-Vision-13-dataset` (`bench146_qwen35.json`) on 1× H200 (141 GB), with 1,000-resample stratified bootstrap 95% confidence intervals:

| Task | `n` | Base Reward (`Qwen/Qwen3.5-9B`) | Round-2 Tuned Reward (`rohanarun/Super-Vision-Qwen3.5-9B`) | Delta | Base Format Valid | Round-2 Format Valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `open_vocab_seg` | 12 | 0.0000 | **0.3634** | +0.3634 | 0.0% | 50.0% |
| `referring_seg` | 12 | 0.0000 | **0.6574** | +0.6574 | 0.0% | 91.7% |
| `pointing_count` | 12 | 0.0000 | **0.6967** | +0.6967 | 0.0% | 100.0% |
| `pose_keypoints` | 12 | 0.0850 | **0.5576** | +0.4727 | 0.0% | 91.7% |
| `gui_grounding` | 12 | 0.0000 | **0.9970** | +0.9970 | 0.0% | 100.0% |
| `depth_3d` | 12 | 0.3057 | **0.4442** | +0.1385 | 0.0% | 100.0% |
| `doc_ocr_diagram` | 12 | 0.0000 | **1.0000** | +1.0000 | 0.0% | 100.0% |
| `video_tracking` | 12 | 0.2364 | **0.4110** | +0.1746 | 0.0% | 50.0% |
| `counterfactual_physics` | 10 | 0.2172 | **0.9943** | +0.7770 | 0.0% | 100.0% |
| `meaningful_absence` | 10 | 0.1520 | **0.9728** | +0.8208 | 0.0% | 100.0% |
| `sql_over_pixels` | 10 | 0.2701 | **0.6651** | +0.3950 | 0.0% | 80.0% |
| `gaze_intent` | 10 | 0.0798 | **0.6526** | +0.5728 | 0.0% | 100.0% |
| `causal_hazard` | 10 | 0.3800 | **0.8725** | +0.4925 | 50.0% | 90.0% |
| **MACRO (13 tasks)** | **146** | **0.1328** `[10.3%, 16.6%]` | **0.7142** `[66.8%, 75.9%]` | **+58.14 pp (5.38×)** | **3.8%** | **88.7%** |

- **Pass@0.7 (macro):** `4.6% → 64.9%` (+60.26 pp)
- **Micro reward (`N=146`):** `0.1268 → 0.7062` (+57.93 pp)

## How to reproduce

### 1. Deterministic Full-146 13-Task Evaluation (~26 minutes on 1× H200)

```bash
python3 scripts/vision/super_vision_13/eval_super_vision_13.py \
  --baseline-model Qwen/Qwen3.5-9B \
  --model-name-or-path rohanarun/Super-Vision-Qwen3.5-9B \
  --eval-dataset rohanarun/Super-Vision-13-dataset \
  --split validation \
  --max-per-task 0 \
  --max-new-tokens 1024 \
  --temperature 0.0 \
  --output-json bench146_qwen35.json
```

### 2. Halo VLM SFT Training (1× H200)

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py \
  examples/sft/qwen3_5/qwen3.5-9b-vl-super-vision-13.yaml \
  --dataset rohanarun/Super-Vision-13-dataset \
  --report_to none
```

### 3. End-to-End Modal Pipeline (`scripts/vision/super_vision_13/modal_sv13_qwen_runner.py` & `modal_bench146.py`)

```bash
modal run scripts/vision/super_vision_13/modal_sv13_qwen_runner.py --stage sft
modal run scripts/vision/super_vision_13/modal_bench146.py --models qwen35
python3 scripts/vision/super_vision_13/generate_benchmark_charts.py
```

## Platforms used

| Platform | Workload | Hardware / Usage | Why |
| --- | --- | --- | --- |
| **Modal** | OpenImages V7 manifest, parallel image download, & 13-task dataset merge | 8 vCPU, 16 GB RAM (~0.3 h) | Fast parallel dataset preparation onto persistent Modal Volume v2 (`halo-gemma4-seg`) |
| **Modal** | SAM 3 (`unsloth/sam3.1`) mask-to-polygon distillation | 1× NVIDIA H100 80 GB (~1.5 GPU-h) | High-throughput batched SAM 3 inference and round-trip IoU filtering |
| **Modal** | `Qwen/Qwen3.5-9B` Halo VLM LoRA SFT (2 epochs), LoRA merge, & deterministic 13-task evaluation | 1× NVIDIA H200 141 GB (~2.5 GPU-h) | Prebuilt `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with `flash_attention_2` and 141 GB VRAM for 6144-token multi-frame VLM batches |
| **Hugging Face Hub** | Hosting `rohanarun/Super-Vision-Qwen3.5-9B` and `rohanarun/Super-Vision-13-dataset` | Storage & Hub API | Reproducible dataset and checkpoint distribution for Halo training and competition reruns |

## Third-party materials

- **Halo:** [`whitecircle/halo`](https://github.com/whitecircle/halo) (base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- **Qwen3.5:** [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B)
- **SAM 3:** [`unsloth/sam3.1`](https://huggingface.co/unsloth/sam3.1) / `facebook/sam3`
- **OpenImages V7:** Google OpenImages V7 human-verified image-level labels and images

## Limits

- Evaluated with deterministic greedy decoding (`temperature=0.0`, 1 seed, `enable_thinking=False`) across all 146 held-out examples (`12` each for 8 core tasks, `10` each for 5 reasoning tasks) from `rohanarun/Super-Vision-13-dataset`.
- Dense polygon segmentation (`open_vocab_seg`, `50.0%` format validity) and 3-frame `video_tracking` (`50.0%` format validity) still exhibit lower format validity due to long vertex/trajectory sequences and would benefit from verifiable-reward RL/SMPO.
- Public writeup URL, X post, and `final_review: true` will be added before the final competition cutoff.

## Acknowledgment

- Rules read and accepted by: `@rohanarun`, 2026-12-03
