#!/usr/bin/env python3
"""
Verifiable polygon segmentation reward scorer for Gemma 4 post-training in Halo.

Used to score sampled completions for SMPO preference pair construction and evaluation.
Computes a composite verifiable reward in [0.0, 1.0]:
    R_total = w_format * R_format + w_iou * R_iou + w_count * R_count
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class RewardConfig:
    w_format: float = 0.20
    w_iou: float = 0.60
    w_count: float = 0.20
    grid_size: int = 256
    max_pred_instances: int = 32
    max_vertices_per_poly: int = 64
    coord_min: int = 0
    coord_max: int = 1000
    fenced_format_discount: float = 0.50


def _extract_completion_text(completion: Any) -> str:
    """Handle plain strings or chat-formatted completions."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            content = last.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
    if isinstance(completion, dict):
        content = completion.get("content", "")
        if isinstance(content, str):
            return content
    return ""


def _parse_json_list(text: str) -> tuple[list[Any] | None, bool]:
    """Parse a JSON list from model output. Returns (parsed_list, is_strict_json)."""
    stripped = text.strip()
    if not stripped:
        return None, False

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return parsed, True
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(stripped)
    candidate = fence_match.group(1).strip() if fence_match else None
    if candidate is None:
        left, right = stripped.find("["), stripped.rfind("]")
        if left != -1 and right > left:
            candidate = stripped[left : right + 1]

    if candidate is not None:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return parsed, False
        except json.JSONDecodeError:
            pass

    return None, False


def _validate_box(box: Any, cfg: RewardConfig) -> bool:
    if not isinstance(box, list) or len(box) != 4:
        return False
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box):
        return False
    ymin, xmin, ymax, xmax = box
    if not all(cfg.coord_min <= v <= cfg.coord_max for v in box):
        return False
    return ymin < ymax and xmin < xmax


def _validate_polygon(poly: Any, cfg: RewardConfig) -> list[list[float]] | None:
    if not isinstance(poly, list) or len(poly) < 3 or len(poly) > cfg.max_vertices_per_poly:
        return None
    cleaned: list[list[float]] = []
    for pt in poly:
        if not isinstance(pt, list) or len(pt) != 2:
            return None
        y, x = pt
        if isinstance(y, bool) or isinstance(x, bool):
            return None
        if not isinstance(y, (int, float)) or not isinstance(x, (int, float)):
            return None
        if not (cfg.coord_min <= y <= cfg.coord_max and cfg.coord_min <= x <= cfg.coord_max):
            return None
        cleaned.append([float(y), float(x)])
    return cleaned


def parse_and_validate_predictions(
    text: str,
    cfg: RewardConfig,
) -> tuple[list[list[list[float]]], float]:
    """Parse model output into validated polygons and compute R_format in [0.0, 1.0]."""
    raw_items, is_strict = _parse_json_list(text)
    if raw_items is None:
        return [], 0.0

    if len(raw_items) == 0:
        return [], 1.0 if is_strict else cfg.fenced_format_discount

    truncated = len(raw_items) > cfg.max_pred_instances
    items = raw_items[: cfg.max_pred_instances]

    valid_polygons: list[list[list[float]]] = []
    valid_item_count = 0

    for item in items:
        if not isinstance(item, dict):
            continue
        has_label = isinstance(item.get("label"), str) and bool(item["label"].strip())
        has_box = _validate_box(item.get("box_2d"), cfg)
        poly = _validate_polygon(item.get("polygon"), cfg)
        if poly is not None:
            valid_polygons.append(poly)
            if has_label and has_box:
                valid_item_count += 1

    schema_ratio = valid_item_count / len(items)
    format_score = schema_ratio * (1.0 if is_strict else cfg.fenced_format_discount)
    if truncated:
        format_score *= 0.5
    return valid_polygons, float(format_score)


def rasterize_polygon_grid(polygon: list[list[float]], grid_size: int) -> np.ndarray:
    """Rasterize a [[y, x], ...] polygon in [0, 1000] space onto a (grid_size, grid_size) mask."""
    canvas = np.zeros((grid_size, grid_size), dtype=np.uint8)
    scale = (grid_size - 1) / 1000.0
    pts = np.array(
        [[int(round(x * scale)), int(round(y * scale))] for y, x in polygon],
        dtype=np.int32,
    )
    if len(pts) >= 3:
        cv2.fillPoly(canvas, [pts], 1)
    return canvas.astype(bool)


def compute_hungarian_iou(
    pred_polygons: list[list[list[float]]],
    gt_polygons: list[list[list[float]]],
    grid_size: int,
) -> float:
    """Compute Hungarian-matched mean IoU normalized by max(N_pred, N_gt)."""
    n_pred = len(pred_polygons)
    n_gt = len(gt_polygons)

    if n_gt == 0 and n_pred == 0:
        return 1.0
    if n_gt == 0 or n_pred == 0:
        return 0.0

    pred_masks = np.stack([rasterize_polygon_grid(p, grid_size) for p in pred_polygons], axis=0)
    gt_masks = np.stack([rasterize_polygon_grid(g, grid_size) for g in gt_polygons], axis=0)

    inter = np.logical_and(pred_masks[:, None, :, :], gt_masks[None, :, :, :]).sum(axis=(2, 3))
    pred_areas = pred_masks.sum(axis=(1, 2))[:, None]
    gt_areas = gt_masks.sum(axis=(1, 2))[None, :]
    union = pred_areas + gt_areas - inter

    iou_matrix = np.divide(
        inter,
        union,
        out=np.zeros((n_pred, n_gt), dtype=np.float64),
        where=union > 0,
    )
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched_iou_sum = float(iou_matrix[row_ind, col_ind].sum())

    return matched_iou_sum / float(max(n_pred, n_gt))


def compute_count_reward(n_pred: int, n_gt: int) -> float:
    """Exact count match = 1.0; smooth exponential decay for off-by-k errors."""
    diff = abs(n_pred - n_gt)
    if diff == 0:
        return 1.0
    return float(math.exp(-0.7 * diff))


def score_completion(
    completion: Any,
    ground_truth: list[dict[str, Any]] | str,
    cfg: RewardConfig = RewardConfig(),
) -> dict[str, float]:
    """Score a single model completion against a ground-truth instance list."""
    gt_items = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    gt_polygons = [item["polygon"] for item in gt_items if "polygon" in item]

    text = _extract_completion_text(completion)
    pred_polygons, r_format = parse_and_validate_predictions(text, cfg)

    if r_format == 0.0 and not pred_polygons:
        return {"reward": 0.0, "r_format": 0.0, "r_iou": 0.0, "r_count": 0.0}

    r_iou = compute_hungarian_iou(pred_polygons, gt_polygons, cfg.grid_size)
    r_count = compute_count_reward(len(pred_polygons), len(gt_polygons))
    total = cfg.w_format * r_format + cfg.w_iou * r_iou + cfg.w_count * r_count

    return {
        "reward": float(total),
        "r_format": float(r_format),
        "r_iou": float(r_iou),
        "r_count": float(r_count),
    }


def polygon_segmentation_reward(
    completions: list[Any],
    ground_truth: list[list[dict[str, Any]] | str] | None = None,
    ground_truth_json: list[str] | None = None,
    cfg: RewardConfig = RewardConfig(),
    **kwargs: Any,
) -> list[float]:
    """Batch reward callable compatible with TRL/Halo scorers and offline preference builders."""
    targets = ground_truth if ground_truth is not None else ground_truth_json
    if targets is None:
        raise ValueError("Expected `ground_truth` or `ground_truth_json` column.")

    return [
        score_completion(comp, gt, cfg=cfg)["reward"]
        for comp, gt in zip(completions, targets)
    ]


if __name__ == "__main__":
    gt_square = [
        {
            "label": "red mug",
            "box_2d": [200, 200, 600, 600],
            "polygon": [[200, 200], [200, 600], [600, 600], [600, 200]],
        }
    ]
    gt_empty: list[dict[str, Any]] = []

    cases = [
        ("exact_match", json.dumps(gt_square), gt_square),
        (
            "shifted_box",
            json.dumps(
                [
                    {
                        "label": "red mug",
                        "box_2d": [250, 250, 650, 650],
                        "polygon": [[250, 250], [250, 650], [650, 650], [650, 250]],
                    }
                ]
            ),
            gt_square,
        ),
        ("fenced_json", f"```json\n{json.dumps(gt_square)}\n```", gt_square),
        ("correct_negative", "[]", gt_empty),
        ("hallucinated_negative", json.dumps(gt_square), gt_empty),
        ("malformed_output", "The red mug is in the center.", gt_square),
    ]

    for name, pred, gt in cases:
        print(f"{name:22s} -> {score_completion(pred, gt)}")
