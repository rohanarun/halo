#!/usr/bin/env python3
"""
Grounded Document OCR & Diagram Parsing module for Gemma 4 token-native [0, 1000] JSON post-training.

Formats document regions ({"type": "table"|"figure"|"text", "polygon": [[y, x], ...], "text": "..."})
for Halo VLM SFT and scores completions with Hungarian-matched polygon IoU and ANLS
(Average Normalized Levenshtein Similarity).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

TASK_NAME = "doc_ocr_diagram"

VALID_REGION_TYPES = frozenset({"table", "figure", "text"})

SYSTEM_PROMPT = (
    "You are a grounded document OCR and diagram parsing assistant. "
    "Detect all tables, figures, and text regions in reading order and transcribe their content. "
    "Respond strictly with a JSON list of objects: "
    '[{"type": "table"|"figure"|"text", "polygon": [[y, x], ...], "text": "..."}] '
    "with integer polygon coordinates normalized to [0, 1000]."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _is_finite_num(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _clamp_int_1000(val: float) -> int:
    return max(0, min(1000, int(round(val))))


def _extract_completion_text(prediction: Any) -> str:
    if isinstance(prediction, str):
        return prediction
    if isinstance(prediction, list) and prediction:
        last = prediction[-1]
        if isinstance(last, dict) and "content" in last:
            content = last.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
        return json.dumps(prediction, separators=(",", ":"))
    if isinstance(prediction, dict):
        content = prediction.get("content", "")
        if isinstance(content, str):
            return content
    return ""


def _parse_json_list(text: str) -> tuple[list[Any] | None, bool]:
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


def _validate_polygon(poly: Any, max_vertices: int = 64) -> list[list[float]] | None:
    if not isinstance(poly, list) or len(poly) < 3 or len(poly) > max_vertices:
        return None
    cleaned: list[list[float]] = []
    for pt in poly:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return None
        y, x = pt
        if not (_is_finite_num(y) and _is_finite_num(x)):
            return None
        yf, xf = float(y), float(x)
        if not (0.0 <= yf <= 1000.0 and 0.0 <= xf <= 1000.0):
            return None
        cleaned.append([yf, xf])
    return cleaned


def _rasterize_polygon(polygon: list[list[float]], grid_size: int = 256) -> np.ndarray:
    canvas = np.zeros((grid_size, grid_size), dtype=np.uint8)
    scale = (grid_size - 1) / 1000.0
    pts = np.array(
        [[int(round(x * scale)), int(round(y * scale))] for y, x in polygon],
        dtype=np.int32,
    )
    if len(pts) >= 3:
        cv2.fillPoly(canvas, [pts], 1)
    return canvas.astype(bool)


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_levenshtein_similarity(
    pred_text: str,
    gt_text: str,
    threshold: float = 0.5,
) -> float:
    """Compute ANLS (Average Normalized Levenshtein Similarity) in [0.0, 1.0]."""
    p = _WS_RE.sub(" ", pred_text.strip().lower())
    g = _WS_RE.sub(" ", gt_text.strip().lower())
    if not p and not g:
        return 1.0
    max_len = max(len(p), len(g))
    if max_len == 0:
        return 1.0
    dist = _levenshtein_distance(p, g)
    sim = 1.0 - (dist / float(max_len))
    return float(sim) if sim >= threshold else 0.0


def normalize_doc_regions(
    regions: list[dict[str, Any]],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Convert pixel polygons or [xmin, ymin, xmax, ymax] boxes to [0, 1000] reading-order regions."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid document dimensions: width={width}, height={height}")
    out: list[dict[str, Any]] = []
    for reg in regions:
        rtype = str(reg.get("type", "text")).strip().lower()
        if rtype not in VALID_REGION_TYPES:
            raise ValueError(f"Invalid region type {rtype!r}; expected one of {sorted(VALID_REGION_TYPES)}")
        if "polygon_xy" in reg:
            poly = [
                [_clamp_int_1000(float(y) * 1000.0 / height), _clamp_int_1000(float(x) * 1000.0 / width)]
                for x, y in reg["polygon_xy"]
            ]
        elif "bbox" in reg:
            x1, y1, x2, y2 = (float(v) for v in reg["bbox"])
            ymin, xmin = _clamp_int_1000(y1 * 1000.0 / height), _clamp_int_1000(x1 * 1000.0 / width)
            ymax, xmax = _clamp_int_1000(y2 * 1000.0 / height), _clamp_int_1000(x2 * 1000.0 / width)
            poly = [[ymin, xmin], [ymin, xmax], [ymax, xmax], [ymax, xmin]]
        else:
            valid = _validate_polygon(reg.get("polygon"))
            if valid is None:
                raise ValueError(f"Invalid polygon in region: {reg}")
            poly = [[_clamp_int_1000(y), _clamp_int_1000(x)] for y, x in valid]

        out.append({"type": rtype, "polygon": poly, "text": str(reg.get("text", ""))})

    out.sort(key=lambda r: (min(p[0] for p in r["polygon"]), min(p[1] for p in r["polygon"])))
    return out


def format_sft_example(
    image_path: str,
    regions: list[dict[str, Any]],
    prompt: str | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    example_id: str | None = None,
) -> dict[str, Any]:
    """Format a grounded document OCR & diagram parsing example for Halo VLM SFT."""
    if image_width and image_height:
        cleaned = normalize_doc_regions(regions, width=image_width, height=image_height)
    else:
        cleaned = []
        for reg in regions:
            rtype = str(reg.get("type", "text")).strip().lower()
            if rtype not in VALID_REGION_TYPES:
                raise ValueError(f"Invalid region type: {rtype!r}")
            poly = _validate_polygon(reg.get("polygon"))
            if poly is None:
                raise ValueError(f"Invalid normalized polygon: {reg.get('polygon')}")
            cleaned.append(
                {
                    "type": rtype,
                    "polygon": [[_clamp_int_1000(y), _clamp_int_1000(x)] for y, x in poly],
                    "text": str(reg.get("text", "")),
                }
            )
        cleaned.sort(key=lambda r: (min(p[0] for p in r["polygon"]), min(p[1] for p in r["polygon"])))

    target_json = json.dumps(cleaned, separators=(",", ":"))
    user_text = prompt or "Parse all tables, figures, and text regions in this document with grounded polygons and text."

    if example_id is None:
        digest = hashlib.sha1(f"{image_path}|{user_text}|{target_json}".encode("utf-8")).hexdigest()[:12]
        example_id = f"{TASK_NAME}_{digest}"

    return {
        "id": example_id,
        "task": TASK_NAME,
        "images": [image_path],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": target_json},
        ],
        "ground_truth": cleaned,
        "ground_truth_json": target_json,
    }


def score_completion(
    prediction: Any,
    ground_truth: list[dict[str, Any]] | str,
    grid_size: int = 256,
) -> dict[str, float]:
    """Score grounded document OCR & diagram parsing. Returns dict with 'reward' in [0, 1]."""
    gt_items = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    if not isinstance(gt_items, list):
        return {"reward": 0.0, "r_format": 0.0, "r_poly_iou": 0.0, "r_anls": 0.0, "r_type": 0.0}

    gt_valid = []
    for item in gt_items:
        if isinstance(item, dict):
            poly = _validate_polygon(item.get("polygon"))
            if poly is not None:
                gt_valid.append(
                    {
                        "type": str(item.get("type", "text")).strip().lower(),
                        "polygon": poly,
                        "text": str(item.get("text", "")),
                    }
                )

    text = _extract_completion_text(prediction)
    raw_items, is_strict = _parse_json_list(text)
    if raw_items is None:
        return {"reward": 0.0, "r_format": 0.0, "r_poly_iou": 0.0, "r_anls": 0.0, "r_type": 0.0}

    if len(raw_items) == 0:
        r_fmt = 1.0 if is_strict else 0.5
        if len(gt_valid) == 0:
            return {
                "reward": float(0.15 * r_fmt + 0.85),
                "r_format": float(r_fmt),
                "r_poly_iou": 1.0,
                "r_anls": 1.0,
                "r_type": 1.0,
            }
        return {"reward": float(0.15 * r_fmt), "r_format": float(r_fmt), "r_poly_iou": 0.0, "r_anls": 0.0, "r_type": 0.0}

    pred_valid: list[dict[str, Any]] = []
    valid_schema_count = 0
    for item in raw_items[:64]:
        if not isinstance(item, dict):
            continue
        rtype = item.get("type")
        poly = _validate_polygon(item.get("polygon"))
        txt = item.get("text")
        type_ok = isinstance(rtype, str) and rtype.strip().lower() in VALID_REGION_TYPES
        text_ok = isinstance(txt, str)
        if poly is not None and text_ok:
            pred_valid.append(
                {
                    "type": rtype.strip().lower() if isinstance(rtype, str) else "",
                    "polygon": poly,
                    "text": txt,
                }
            )
            if type_ok:
                valid_schema_count += 1

    if not pred_valid:
        return {"reward": 0.0, "r_format": 0.0, "r_poly_iou": 0.0, "r_anls": 0.0, "r_type": 0.0}

    r_format = float((valid_schema_count / len(raw_items)) * (1.0 if is_strict else 0.5))
    if not gt_valid:
        return {"reward": float(0.15 * r_format), "r_format": r_format, "r_poly_iou": 0.0, "r_anls": 0.0, "r_type": 0.0}

    n_p, n_g = len(pred_valid), len(gt_valid)
    pred_masks = np.stack([_rasterize_polygon(p["polygon"], grid_size) for p in pred_valid], axis=0)
    gt_masks = np.stack([_rasterize_polygon(g["polygon"], grid_size) for g in gt_valid], axis=0)

    inter = np.logical_and(pred_masks[:, None, :, :], gt_masks[None, :, :, :]).sum(axis=(2, 3))
    union = pred_masks.sum(axis=(1, 2))[:, None] + gt_masks.sum(axis=(1, 2))[None, :] - inter
    iou_mat = np.divide(inter, union, out=np.zeros((n_p, n_g), dtype=np.float64), where=union > 0)

    anls_mat = np.zeros((n_p, n_g), dtype=np.float64)
    type_mat = np.zeros((n_p, n_g), dtype=np.float64)
    for i, p in enumerate(pred_valid):
        for j, g in enumerate(gt_valid):
            anls_mat[i, j] = normalized_levenshtein_similarity(p["text"], g["text"])
            type_mat[i, j] = 1.0 if p["type"] == g["type"] else 0.0

    combined = 0.55 * iou_mat + 0.35 * anls_mat + 0.10 * type_mat
    row_ind, col_ind = linear_sum_assignment(-combined)
    denom = float(max(n_p, n_g))

    r_poly_iou = float(iou_mat[row_ind, col_ind].sum() / denom)
    r_anls = float(anls_mat[row_ind, col_ind].sum() / denom)
    r_type = float(type_mat[row_ind, col_ind].sum() / denom)

    reward = 0.15 * r_format + 0.40 * r_poly_iou + 0.35 * r_anls + 0.10 * r_type
    reward = max(0.0, min(1.0, float(reward)))

    return {
        "reward": reward,
        "r_format": float(r_format),
        "r_poly_iou": float(r_poly_iou),
        "r_anls": float(r_anls),
        "r_type": float(r_type),
    }


def run_self_test() -> None:
    """Offline self-test covering region normalization, ANLS, polygon IoU, and edge cases."""
    raw_regions = [
        {"type": "table", "bbox": [100, 400, 900, 800], "text": "Model | Score\nGemma4 | 0.92"},
        {"type": "text", "bbox": [100, 100, 900, 250], "text": "Quarterly Results Summary"},
        {"type": "figure", "polygon_xy": [[100, 850], [500, 850], [500, 950], [100, 950]], "text": "Bar chart of revenue"},
    ]
    example = format_sft_example(
        image_path="/tmp/report_p1.png",
        regions=raw_regions,
        image_width=1000,
        image_height=1000,
    )
    assert example["task"] == TASK_NAME
    gt = example["ground_truth"]
    # Reading order puts y=100 text before y=400 table
    assert gt[0]["type"] == "text" and gt[1]["type"] == "table" and gt[2]["type"] == "figure"

    # 1. Exact match
    s_exact = score_completion(example["ground_truth_json"], gt)
    assert abs(s_exact["reward"] - 1.0) < 1e-6, f"Expected 1.0, got {s_exact}"

    # 2. Minor OCR typo (ANLS stays > 0.5)
    typo_pred = json.loads(example["ground_truth_json"])
    typo_pred[0]["text"] = "Quarterly Result Summary"
    s_typo = score_completion(json.dumps(typo_pred), gt)
    assert 0.95 < s_typo["r_anls"] < 1.0 and s_typo["reward"] > 0.95, f"Unexpected typo score: {s_typo}"

    # 3. Severe OCR hallucination falls below 0.5 ANLS threshold -> 0 for that region
    assert normalized_levenshtein_similarity("completely wrong words", "Quarterly Results Summary") == 0.0

    # 4. Empty document negative match
    s_empty = score_completion("[]", [])
    assert abs(s_empty["reward"] - 1.0) < 1e-6, f"Expected 1.0 for empty match, got {s_empty}"

    # 5. Edge cases: out-of-range coords, malformed JSON
    bad_poly = json.dumps([{"type": "text", "polygon": [[0, 0], [0, 1200], [100, 100]], "text": "hi"}])
    assert score_completion(bad_poly, gt)["reward"] == 0.0
    for bad in ("", "Table 1 shows...", "[{invalid"):
        assert score_completion(bad, gt)["reward"] == 0.0

    print(f"[{TASK_NAME}] self-test passed: exact={s_exact['reward']:.3f}, typo={s_typo['reward']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounded Document OCR & Diagram Parsing vision task module")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
