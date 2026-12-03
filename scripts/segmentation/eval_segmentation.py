#!/usr/bin/env python3
"""
Deterministic evaluation script for Gemma 4 polygon image segmentation in Halo.

Computes standard referring/open-vocabulary segmentation metrics on RefCOCO or held-out SAM 3 splits:
  - mIoU (union-mask mean IoU across positive examples)
  - cIoU (cumulative intersection / cumulative union across positive examples)
  - hungarian_mIoU (instance-level Hungarian-matched mIoU across positive examples)
  - neg_fpr (false-positive rate on negative prompts where ground truth is [])
  - format_valid_rate, count_exact_acc, mean_reward

Designed to work directly as `finetune.eval_command` in `competition/submission.yaml`
(single-model mode or base-vs-finetuned comparison mode).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from polygon_seg_reward import (  # noqa: E402
    RewardConfig,
    compute_hungarian_iou,
    parse_and_validate_predictions,
    rasterize_polygon_grid,
    score_completion,
)

SYSTEM_PROMPT = (
    "You are a precise image segmentation assistant. "
    "Return a JSON list of all instances matching the requested concept. "
    "Each item must have keys 'label', 'box_2d' ([ymin, xmin, ymax, xmax]), "
    "and 'polygon' ([[y, x], ...]) with integer coordinates normalized to [0, 1000]. "
    "If the concept is not present, return []."
)


def union_mask_from_polygons(polygons: list[list[list[float]]], grid_size: int) -> np.ndarray:
    """Rasterize a list of [0, 1000] polygons and return their boolean union mask."""
    union = np.zeros((grid_size, grid_size), dtype=bool)
    for poly in polygons:
        union |= rasterize_polygon_grid(poly, grid_size)
    return union


def evaluate_predictions(
    predictions: list[dict[str, Any]],
    cfg: RewardConfig = RewardConfig(),
) -> dict[str, Any]:
    """
    Compute mIoU, cIoU, Hungarian mIoU, negative FPR, and auxiliary metrics from
    a list of `{id, concept, is_negative, ground_truth, prediction}` dicts.
    """
    pos_union_ious: list[float] = []
    pos_hungarian_ious: list[float] = []
    cum_inter = 0
    cum_union = 0

    neg_total = 0
    neg_fp = 0
    neg_parse_fail = 0

    format_valid = 0
    count_exact = 0
    rewards: list[float] = []
    per_example: list[dict[str, Any]] = []

    for row in predictions:
        gt_raw = row["ground_truth"]
        gt_items = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
        gt_polygons = [item["polygon"] for item in gt_items if "polygon" in item]
        is_neg = bool(row.get("is_negative", len(gt_polygons) == 0))

        pred_text = str(row["prediction"])
        pred_polygons, r_format = parse_and_validate_predictions(pred_text, cfg)
        reward_dict = score_completion(pred_text, gt_items, cfg=cfg)
        rewards.append(reward_dict["reward"])

        is_strict_valid = r_format >= 1.0 - 1e-9
        if is_strict_valid:
            format_valid += 1
        if len(pred_polygons) == len(gt_polygons) and (r_format > 0.0 or pred_polygons):
            count_exact += 1

        entry: dict[str, Any] = {
            "id": row["id"],
            "concept": row.get("concept", ""),
            "is_negative": is_neg,
            "n_gt": len(gt_polygons),
            "n_pred": len(pred_polygons),
            "r_format": round(reward_dict["r_format"], 6),
            "reward": round(reward_dict["reward"], 6),
            "prediction": pred_text[:4000],
            "pred_polygons": pred_polygons,
        }

        if is_neg:
            neg_total += 1
            if r_format == 0.0 and not pred_polygons:
                neg_parse_fail += 1
                neg_fp += 1
                entry["neg_false_positive"] = True
            elif len(pred_polygons) > 0:
                neg_fp += 1
                entry["neg_false_positive"] = True
            else:
                entry["neg_false_positive"] = False
        else:
            gt_union = union_mask_from_polygons(gt_polygons, cfg.grid_size)
            pred_union = union_mask_from_polygons(pred_polygons, cfg.grid_size)
            inter = int(np.logical_and(gt_union, pred_union).sum())
            union = int(np.logical_or(gt_union, pred_union).sum())
            u_iou = float(inter / union) if union > 0 else 0.0
            h_iou = compute_hungarian_iou(pred_polygons, gt_polygons, cfg.grid_size)

            cum_inter += inter
            cum_union += union
            pos_union_ious.append(u_iou)
            pos_hungarian_ious.append(h_iou)

            entry["union_iou"] = round(u_iou, 6)
            entry["hungarian_iou"] = round(h_iou, 6)

        per_example.append(entry)

    n_total = len(predictions)
    n_pos = len(pos_union_ious)
    miou = float(np.mean(pos_union_ious)) if n_pos > 0 else 0.0
    hungarian_miou = float(np.mean(pos_hungarian_ious)) if n_pos > 0 else 0.0
    ciou = float(cum_inter / cum_union) if cum_union > 0 else 0.0
    neg_fpr = float(neg_fp / neg_total) if neg_total > 0 else 0.0
    neg_tnr = 1.0 - neg_fpr if neg_total > 0 else 0.0

    metrics = {
        "n_total": n_total,
        "n_positive": n_pos,
        "n_negative": neg_total,
        "mIoU": round(miou, 6),
        "cIoU": round(ciou, 6),
        "hungarian_mIoU": round(hungarian_miou, 6),
        "neg_fpr": round(neg_fpr, 6),
        "neg_tnr": round(neg_tnr, 6),
        "neg_parse_fail_count": neg_parse_fail,
        "format_valid_rate": round(format_valid / n_total, 6) if n_total > 0 else 0.0,
        "count_exact_acc": round(count_exact / n_total, 6) if n_total > 0 else 0.0,
        "mean_reward": round(float(np.mean(rewards)), 6) if rewards else 0.0,
    }
    return {"metrics": metrics, "per_example": per_example}


def load_eval_examples(
    dataset_path_or_repo: str,
    split: str,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Load eval examples from a local JSONL file or a Hugging Face dataset."""
    p = Path(dataset_path_or_repo)
    examples: list[dict[str, Any]] = []

    if p.exists() and p.is_file():
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                gt = row.get("ground_truth")
                if gt is None and "ground_truth_json" in row:
                    gt = json.loads(row["ground_truth_json"])
                examples.append(
                    {
                        "id": str(row["id"]),
                        "image": row["image_path"],
                        "concept": str(row["concept"]),
                        "is_negative": bool(row.get("is_negative", len(gt or []) == 0)),
                        "ground_truth": gt if gt is not None else [],
                    }
                )
                if max_samples is not None and len(examples) >= max_samples:
                    break
        return examples

    from datasets import load_dataset

    ds = load_dataset(dataset_path_or_repo, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    for row in ds:
        img_col = row.get("images")
        img = img_col[0] if isinstance(img_col, list) and img_col else row.get("image")
        gt_raw = row.get("ground_truth_json", row.get("ground_truth", "[]"))
        gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
        examples.append(
            {
                "id": str(row["id"]),
                "image": img,
                "concept": str(row["concept"]),
                "is_negative": bool(row.get("is_negative", len(gt) == 0)),
                "ground_truth": gt,
            }
        )
    return examples


def load_vlm_model(
    model_name_or_path: str,
    adapter_path: str | None,
    device: torch.device,
    dtype: torch.dtype,
):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(model_name_or_path)
    except Exception:
        if not adapter_path:
            raise
        from peft import PeftConfig

        peft_cfg = PeftConfig.from_pretrained(adapter_path)
        processor = AutoProcessor.from_pretrained(peft_cfg.base_model_name_or_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        attn_implementation="eager" if ("E2B" in model_name_or_path or "E4B" in model_name_or_path) else "sdpa",
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    return model, processor


def generate_prediction(
    model: Any,
    processor: Any,
    pil_image: Image.Image,
    concept: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"Segment all instances of: {concept}"},
            ],
        },
    ]
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(text=[prompt_text], images=[pil_image], return_tensors="pt")
    target_device = next(model.parameters()).device
    inputs = {
        k: v.to(target_device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": processor.tokenizer.pad_token_id,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    return processor.tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True).strip()


def run_model_eval(
    model_name_or_path: str,
    adapter_path: str | None,
    examples: list[dict[str, Any]],
    cfg: RewardConfig,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, processor = load_vlm_model(model_name_or_path, adapter_path, device, dtype)

    preds: list[dict[str, Any]] = []
    for ex in tqdm(examples, desc=f"Eval {Path(model_name_or_path).name}"):
        img_obj = ex["image"]
        pil_img = (
            Image.open(img_obj).convert("RGB")
            if isinstance(img_obj, (str, Path))
            else img_obj.convert("RGB")
        )
        pred_text = generate_prediction(
            model=model,
            processor=processor,
            pil_image=pil_img,
            concept=ex["concept"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        preds.append(
            {
                "id": ex["id"],
                "concept": ex["concept"],
                "is_negative": ex["is_negative"],
                "ground_truth": ex["ground_truth"],
                "prediction": pred_text,
            }
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = evaluate_predictions(preds, cfg=cfg)
    result["model"] = model_name_or_path
    result["adapter"] = adapter_path
    result["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return result


def print_comparison_table(base_metrics: dict[str, Any], tuned_metrics: dict[str, Any]) -> None:
    keys = ["mIoU", "cIoU", "hungarian_mIoU", "neg_fpr", "format_valid_rate", "count_exact_acc", "mean_reward"]
    print("\n=== Base vs Fine-Tuned Segmentation Comparison ===")
    print(f"{'Metric':20s} | {'Base':>10s} | {'Tuned':>10s} | {'Delta':>10s}")
    print("-" * 59)
    for k in keys:
        b = float(base_metrics[k])
        t = float(tuned_metrics[k])
        print(f"{k:20s} | {b:10.4f} | {t:10.4f} | {t - b:+10.4f}")


def run_self_test() -> None:
    """Offline unit test verifying mIoU, cIoU, Hungarian mIoU, and negative FPR math."""
    gt_big = [
        {
            "label": "chair",
            "box_2d": [100, 100, 700, 700],
            "polygon": [[100, 100], [100, 700], [700, 700], [700, 100]],
        }
    ]
    gt_small = [
        {
            "label": "cup",
            "box_2d": [200, 200, 400, 400],
            "polygon": [[200, 200], [200, 400], [400, 400], [400, 200]],
        }
    ]

    base_preds = [
        {"id": "p1", "concept": "chair", "is_negative": False, "ground_truth": gt_big, "prediction": "not json"},
        {"id": "p2", "concept": "cup", "is_negative": False, "ground_truth": gt_small, "prediction": json.dumps(gt_small)},
        {"id": "n1", "concept": "dog", "is_negative": True, "ground_truth": [], "prediction": json.dumps(gt_small)},
        {"id": "n2", "concept": "cat", "is_negative": True, "ground_truth": [], "prediction": "[]"},
    ]
    tuned_preds = [
        {"id": "p1", "concept": "chair", "is_negative": False, "ground_truth": gt_big, "prediction": json.dumps(gt_big)},
        {"id": "p2", "concept": "cup", "is_negative": False, "ground_truth": gt_small, "prediction": json.dumps(gt_small)},
        {"id": "n1", "concept": "dog", "is_negative": True, "ground_truth": [], "prediction": "[]"},
        {"id": "n2", "concept": "cat", "is_negative": True, "ground_truth": [], "prediction": "[]"},
    ]

    base_res = evaluate_predictions(base_preds)
    tuned_res = evaluate_predictions(tuned_preds)

    if abs(base_res["metrics"]["mIoU"] - 0.5) > 1e-6:
        raise RuntimeError(f"Expected base mIoU=0.5, got {base_res['metrics']}")
    if not (0.05 < base_res["metrics"]["cIoU"] < 0.20):
        raise RuntimeError(f"Expected base cIoU around ~0.10, got {base_res['metrics']}")
    if abs(base_res["metrics"]["neg_fpr"] - 0.5) > 1e-6:
        raise RuntimeError(f"Expected base neg_fpr=0.5, got {base_res['metrics']}")

    if abs(tuned_res["metrics"]["mIoU"] - 1.0) > 1e-6 or abs(tuned_res["metrics"]["cIoU"] - 1.0) > 1e-6:
        raise RuntimeError(f"Expected perfect tuned IoU, got {tuned_res['metrics']}")
    if abs(tuned_res["metrics"]["neg_fpr"] - 0.0) > 1e-6:
        raise RuntimeError(f"Expected tuned neg_fpr=0.0, got {tuned_res['metrics']}")

    print("Self-test passed:")
    print_comparison_table(base_res["metrics"], tuned_res["metrics"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gemma 4 polygon segmentation (mIoU, cIoU, neg FPR)")
    parser.add_argument("--self-test", action="store_true", help="Run offline unit test and exit")
    parser.add_argument("--model-name-or-path", type=str, default=None, help="Model checkpoint or HF Hub ID")
    parser.add_argument("--adapter-path", type=str, default=None, help="Optional LoRA adapter for target model")
    parser.add_argument("--baseline-model", type=str, default=None, help="Optional base model for side-by-side eval")
    parser.add_argument("--eval-dataset", type=str, default=None, help="Local JSONL or HF dataset ID")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output-json", type=Path, default=None, help="Path to save metrics and per-example results")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 for greedy decoding")
    parser.add_argument("--grid-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.model_name_or_path or not args.eval_dataset:
        parser.error("--model-name-or-path and --eval-dataset are required.")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cfg = RewardConfig(grid_size=args.grid_size)

    examples = load_eval_examples(args.eval_dataset, args.split, args.max_samples)
    print(f"Loaded {len(examples)} eval examples from {args.eval_dataset} (seed={args.seed}).")

    report: dict[str, Any] = {
        "seed": args.seed,
        "eval_dataset": args.eval_dataset,
        "split": args.split,
        "grid_size": args.grid_size,
        "temperature": args.temperature,
    }

    if args.baseline_model:
        base_res = run_model_eval(
            model_name_or_path=args.baseline_model,
            adapter_path=None,
            examples=examples,
            cfg=cfg,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            device=device,
            dtype=dtype,
        )
        report["baseline"] = base_res

    tuned_res = run_model_eval(
        model_name_or_path=args.model_name_or_path,
        adapter_path=args.adapter_path,
        examples=examples,
        cfg=cfg,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        device=device,
        dtype=dtype,
    )
    report["target"] = tuned_res

    if args.baseline_model:
        print_comparison_table(report["baseline"]["metrics"], report["target"]["metrics"])
    else:
        print("\n=== Segmentation Evaluation Metrics ===")
        print(json.dumps(report["target"]["metrics"], indent=2))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved evaluation report to {args.output_json}")


if __name__ == "__main__":
    main()
