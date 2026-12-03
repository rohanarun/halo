# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-E4B-it
- Best-use tracks: modal
- Team lead: @rohanarun
- Branch of the public fork that holds the final code: ft-gemma-seg

## What changed and why

Added an end-to-end open-vocabulary polygon segmentation pipeline under `scripts/segmentation/` (`build_openimages_manifest.py`, `generate_sam3_seg_data.py`, `polygon_seg_reward.py`, `build_smpo_pairs.py`, `eval_segmentation.py`, and `modal_runner.py`) along with Gemma 4 VLM SFT and SMPO training configurations (`examples/sft/gemma4/gemma4-26b-a4b-seg-sft.yaml` and `examples/preference/gemma4/gemma4-26b-a4b-seg-smpo.yaml`). Synthetic masks from SAM 3 (`unsloth/sam3.1`) are converted to normalized `[0, 1000]` polygons with round-trip IoU filtering and scored with Hungarian-matched IoU + format + count rewards to train Gemma 4 to emit structured `[label, box_2d, polygon]` instances or `[]` for absent concepts.

## Result

- Smoke run on `1x H200` (`141 GB`), `google/gemma-4-E4B-it` (`5`-step LoRA smoke test, `seed=42`, `repeats=1`, `n=8` eval examples: `4` positive, `4` hard-negative): `neg_tnr = 1.0` (`neg_fpr = 0.0`) on both base (`1.0`) and 5-step SFT (`1.0`); `mIoU = 0.0` after only 5 warmup steps (full SFT/SMPO run pending).

## How to reproduce

```bash
python3 scripts/segmentation/eval_segmentation.py --model-name-or-path google/gemma-4-E4B-it --eval-dataset data/generated/sam3_seg_val_smoke.jsonl --output-json eval_smoke.json --seed 42 --max-samples 8
```

Requires `1x H200` (`141 GB`), takes under 1 minute for the smoke evaluation command.

## What it builds on

- Halo (`whitecircle/halo`, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)
- SAM 3 (`unsloth/sam3.1` / `facebook/sam3`)
- Gemma 4 (`google/gemma-4-E4B-it` / `google/gemma-4-26B-A4B-it`)
- OpenImages V7 human-verified image-level labels

## Limits

- Current reported numbers come from a 5-step smoke test (`n=8`) rather than a full multi-epoch SFT + SMPO run or 3-seed evaluation.
- Does not include trajectories, final X post, or public writeup yet (`final_review: false`).

## Acknowledgment

- Rules read and accepted by: @rohanarun, 2026-12-03
