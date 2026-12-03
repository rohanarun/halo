#!/usr/bin/env python3
"""
Generate synthetic polygon segmentation data for Gemma 4 post-training using SAM 3.

Outputs JSONL records and optional Hugging Face datasets formatted for Halo VLM SFT
(`images_field: images`, `conversation_field: messages`) and downstream SMPO scoring
(`ground_truth_json`).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Sam3Model, Sam3Processor

SYSTEM_PROMPT = (
    "You are a precise image segmentation assistant. "
    "Return a JSON list of all instances matching the requested concept. "
    "Each item must have keys 'label', 'box_2d' ([ymin, xmin, ymax, xmax]), "
    "and 'polygon' ([[y, x], ...]) with integer coordinates normalized to [0, 1000]. "
    "If the concept is not present, return []."
)


@dataclass
class FilterConfig:
    score_threshold: float = 0.55
    mask_threshold: float = 0.50
    neg_verify_threshold: float = 0.35
    min_area_ratio: float = 0.005
    max_area_ratio: float = 0.95
    max_vertices: int = 32
    min_roundtrip_iou: float = 0.90
    max_instances_per_prompt: int = 12


def compute_binary_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter / union) if union > 0 else 0.0


def rasterize_norm_polygon(polygon: list[list[int]], height: int, width: int) -> np.ndarray:
    """Rasterize a [[y, x], ...] polygon in [0, 1000] space to a boolean (H, W) mask."""
    canvas = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(
        [[int(round(x * width / 1000.0)), int(round(y * height / 1000.0))] for y, x in polygon],
        dtype=np.int32,
    )
    if len(pts) >= 3:
        cv2.fillPoly(canvas, [pts], 1)
    return canvas.astype(bool)


def simplify_contour_to_max_vertices(
    contour: np.ndarray,
    max_vertices: int,
) -> np.ndarray:
    """Binary-search Douglas-Peucker epsilon to keep <= max_vertices with minimal distortion."""
    perimeter = cv2.arcLength(contour, closed=True)
    if perimeter <= 0:
        return contour

    approx = cv2.approxPolyDP(contour, 0.002 * perimeter, closed=True)
    if len(approx) <= max_vertices:
        return approx

    lo, hi = 0.002, 0.15
    best = cv2.approxPolyDP(contour, hi * perimeter, closed=True)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        cand = cv2.approxPolyDP(contour, mid * perimeter, closed=True)
        if len(cand) <= max_vertices:
            best = cand
            hi = mid
        else:
            lo = mid
    return best


def mask_to_filtered_polygon(
    mask_bool: np.ndarray,
    box_xyxy: list[float],
    label: str,
    score: float,
    cfg: FilterConfig,
) -> dict[str, Any] | None:
    """Convert a binary SAM 3 mask to a normalized [0, 1000] polygon with round-trip IoU filtering."""
    h, w = mask_bool.shape
    area_ratio = float(mask_bool.sum()) / float(h * w)
    if area_ratio < cfg.min_area_ratio or area_ratio > cfg.max_area_ratio:
        return None

    contours, _ = cv2.findContours(
        mask_bool.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 16:
        return None

    simplified = simplify_contour_to_max_vertices(largest, cfg.max_vertices)
    if len(simplified) < 3:
        return None

    # OpenCV (x, y) -> Gemma normalized [y, x] in [0, 1000], dropping consecutive duplicates.
    norm_poly: list[list[int]] = []
    for pt in simplified[:, 0, :]:
        x_px, y_px = float(pt[0]), float(pt[1])
        y_norm = int(np.clip(round(y_px * 1000.0 / h), 0, 1000))
        x_norm = int(np.clip(round(x_px * 1000.0 / w), 0, 1000))
        if not norm_poly or norm_poly[-1] != [y_norm, x_norm]:
            norm_poly.append([y_norm, x_norm])

    if len(norm_poly) >= 2 and norm_poly[0] == norm_poly[-1]:
        norm_poly.pop()
    if len(norm_poly) < 3:
        return None

    reconstructed = rasterize_norm_polygon(norm_poly, h, w)
    rt_iou = compute_binary_iou(mask_bool, reconstructed)
    if rt_iou < cfg.min_roundtrip_iou:
        return None

    x1, y1, x2, y2 = box_xyxy
    box_2d = [
        int(np.clip(round(y1 * 1000.0 / h), 0, 1000)),
        int(np.clip(round(x1 * 1000.0 / w), 0, 1000)),
        int(np.clip(round(y2 * 1000.0 / h), 0, 1000)),
        int(np.clip(round(x2 * 1000.0 / w), 0, 1000)),
    ]

    return {
        "label": label,
        "box_2d": box_2d,
        "polygon": norm_poly,
        "_meta": {
            "sam3_score": round(score, 4),
            "roundtrip_iou": round(rt_iou, 4),
            "area_ratio": round(area_ratio, 5),
            "num_vertices": len(norm_poly),
        },
    }


def build_training_record(
    image_id: str,
    image_path: str,
    width: int,
    height: int,
    concept: str,
    instances: list[dict[str, Any]],
    is_negative: bool,
) -> dict[str, Any]:
    """Package an example for Halo VLM SFT (`images_field: images`, `conversation_field: messages`)."""
    instances_sorted = sorted(instances, key=lambda d: (d["box_2d"][0], d["box_2d"][1]))

    target_payload = [
        {"label": inst["label"], "box_2d": inst["box_2d"], "polygon": inst["polygon"]}
        for inst in instances_sorted
    ]
    target_json = json.dumps(target_payload, separators=(",", ":"))
    user_text = f"Segment all instances of: {concept}"

    # Halo injects the `images` column into the first user turn when `images_field: images` is set.
    return {
        "id": f"{image_id}__{concept.replace(' ', '_')}",
        "image_id": image_id,
        "image_path": image_path,
        "images": [image_path],
        "width": width,
        "height": height,
        "concept": concept,
        "is_negative": is_negative,
        "num_instances": len(target_payload),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": target_json},
        ],
        "ground_truth": target_payload,
        "quality_stats": [inst["_meta"] for inst in instances_sorted],
    }


def run_sam3_batch(
    model: Sam3Model,
    processor: Sam3Processor,
    images: list[Image.Image],
    prompts: list[str],
    device: torch.device,
    dtype: torch.dtype,
    threshold: float,
    mask_threshold: float,
) -> list[dict[str, Any]]:
    inputs = processor(images=images, text=prompts, return_tensors="pt")
    target_sizes = inputs["original_sizes"].tolist()

    moved = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                moved[k] = v.to(device=device, dtype=dtype)
            else:
                moved[k] = v.to(device=device)
        else:
            moved[k] = v

    with torch.inference_mode():
        outputs = model(**moved)

    return processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=target_sizes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SAM 3 synthetic segmentation dataset generator")
    parser.add_argument("--input-manifest", type=Path, required=True, help="Input prompts JSONL")
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Output dataset JSONL")
    parser.add_argument("--model-id", type=str, default="unsloth/sam3.1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None, help="Cap prompts for smoke tests")
    parser.add_argument("--score-threshold", type=float, default=0.55)
    parser.add_argument("--min-roundtrip-iou", type=float, default=0.90)
    parser.add_argument("--max-vertices", type=int, default=32)
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Optional HF dataset repo push")
    parser.add_argument("--hf-private", action="store_true", default=True)
    args = parser.parse_args()

    cfg = FilterConfig(
        score_threshold=args.score_threshold,
        min_roundtrip_iou=args.min_roundtrip_iou,
        max_vertices=args.max_vertices,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print(f"Loading {args.model_id} on {device} ({dtype})...")
    processor = Sam3Processor.from_pretrained(args.model_id)
    model = Sam3Model.from_pretrained(args.model_id, torch_dtype=dtype).to(device)
    model.eval()

    tasks: list[dict[str, Any]] = []
    with args.input_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for p in row.get("positive_prompts", []):
                tasks.append(
                    {
                        "image_id": row["image_id"],
                        "image_path": row["image_path"],
                        "concept": p.strip(),
                        "is_negative": False,
                    }
                )
            for p in row.get("negative_prompts", [])[:1]:
                tasks.append(
                    {
                        "image_id": row["image_id"],
                        "image_path": row["image_path"],
                        "concept": p.strip(),
                        "is_negative": True,
                    }
                )

    if args.max_samples is not None:
        tasks = tasks[: args.max_samples]

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "tasks_total": len(tasks),
        "pos_kept": 0,
        "pos_dropped_no_valid_masks": 0,
        "neg_kept": 0,
        "neg_rejected_sam3_found_object": 0,
        "instances_raw": 0,
        "instances_kept": 0,
    }

    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for start in tqdm(range(0, len(tasks), args.batch_size), desc="SAM 3 inference"):
            batch = tasks[start : start + args.batch_size]
            pil_images = [Image.open(t["image_path"]).convert("RGB") for t in batch]
            prompts = [t["concept"] for t in batch]

            min_thresh = min(cfg.score_threshold, cfg.neg_verify_threshold)
            batch_results = run_sam3_batch(
                model=model,
                processor=processor,
                images=pil_images,
                prompts=prompts,
                device=device,
                dtype=dtype,
                threshold=min_thresh,
                mask_threshold=cfg.mask_threshold,
            )

            for task, img, res in zip(batch, pil_images, batch_results):
                w, h = img.size
                masks = res["masks"].detach().cpu().numpy()
                boxes = res["boxes"].detach().cpu().tolist()
                scores = res["scores"].detach().cpu().tolist()

                if task["is_negative"]:
                    if any(s >= cfg.neg_verify_threshold for s in scores):
                        stats["neg_rejected_sam3_found_object"] += 1
                        continue
                    record = build_training_record(
                        image_id=task["image_id"],
                        image_path=task["image_path"],
                        width=w,
                        height=h,
                        concept=task["concept"],
                        instances=[],
                        is_negative=True,
                    )
                    out_f.write(json.dumps(record) + "\n")
                    stats["neg_kept"] += 1
                    continue

                kept_instances: list[dict[str, Any]] = []
                for mask_arr, box, score in zip(masks, boxes, scores):
                    if score < cfg.score_threshold:
                        continue
                    stats["instances_raw"] += 1
                    poly_item = mask_to_filtered_polygon(
                        mask_bool=mask_arr.astype(bool),
                        box_xyxy=box,
                        label=task["concept"],
                        score=float(score),
                        cfg=cfg,
                    )
                    if poly_item is not None:
                        kept_instances.append(poly_item)

                if not kept_instances or len(kept_instances) > cfg.max_instances_per_prompt:
                    stats["pos_dropped_no_valid_masks"] += 1
                    continue

                stats["instances_kept"] += len(kept_instances)
                stats["pos_kept"] += 1
                record = build_training_record(
                    image_id=task["image_id"],
                    image_path=task["image_path"],
                    width=w,
                    height=h,
                    concept=task["concept"],
                    instances=kept_instances,
                    is_negative=False,
                )
                out_f.write(json.dumps(record) + "\n")

    print("\nGeneration summary:", json.dumps(stats, indent=2))

    if args.hf_repo_id:
        from datasets import Dataset, Features, Image as HFImage, Sequence, Value

        print(f"Uploading Halo VLM dataset to Hugging Face: {args.hf_repo_id} (private={args.hf_private})")
        rows = [json.loads(line) for line in args.output_jsonl.read_text(encoding="utf-8").splitlines()]
        hf_rows = [
            {
                "id": r["id"],
                "images": [r["image_path"]],
                "messages": r["messages"],
                "concept": r["concept"],
                "is_negative": r["is_negative"],
                "ground_truth_json": json.dumps(r["ground_truth"], separators=(",", ":")),
            }
            for r in rows
        ]
        ds = Dataset.from_list(
            hf_rows,
            features=Features(
                {
                    "id": Value("string"),
                    "images": Sequence(HFImage()),
                    "messages": [{"role": Value("string"), "content": Value("string")}],
                    "concept": Value("string"),
                    "is_negative": Value("bool"),
                    "ground_truth_json": Value("string"),
                }
            ),
        )
        ds.push_to_hub(args.hf_repo_id, private=args.hf_private)
        print("Upload complete.")


if __name__ == "__main__":
    main()
