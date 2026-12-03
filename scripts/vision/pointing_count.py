#!/usr/bin/env python3
"""
Pointing & Object Counting (Molmo-style) module for Gemma 4 token-native [0, 1000] JSON post-training.

Features:
- Molmo-style reading-order point formatter (`format_sft_example`) emitting
  {"label": str, "points": [[y, x], ...], "count": int} in [0, 1000].
- Helper `points_from_instances` to derive interior/centroid points from polygons or boxes.
- Verifiable Hungarian L2 point-distance & exact-count reward (`score_completion`) in [0.0, 1.0].
- Offline `--self-test` CLI requiring zero GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

TASK_NAME = "pointing_count"

SYSTEM_PROMPT = (
    "You are a precise object pointing and counting assistant. "
    "Locate every instance of the requested concept by pointing to its center in reading order "
    "(top-to-bottom, then left-to-right). Return a single JSON object with keys 'label' (string), "
    "'points' ([[y, x], ...] with integer coordinates normalized to [0, 1000]), and 'count' "
    "(integer equal to the number of points). If no instances are present, return "
    '{"label": "<concept>", "points": [], "count": 0}.'
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _is_finite_num(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _clamp_int_1000(val: float) -> int:
    return int(max(0, min(1000, round(val))))


def _extract_completion_text(completion: Any) -> str:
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


def _parse_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse a JSON object from model output. Returns (parsed_dict, is_strict_json)."""
    stripped = text.strip()
    if not stripped:
        return None, False

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed, True
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(stripped)
    candidate = fence_match.group(1).strip() if fence_match else None
    if candidate is None:
        left, right = stripped.find("{"), stripped.rfind("}")
        if left != -1 and right > left:
            candidate = stripped[left : right + 1]

    if candidate is not None:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed, False
        except json.JSONDecodeError:
            pass

    return None, False


def _validate_point(pt: Any) -> list[float] | None:
    if not isinstance(pt, list) or len(pt) != 2:
        return None
    y, x = pt
    if not (_is_finite_num(y) and _is_finite_num(x)):
        return None
    yf, xf = float(y), float(x)
    if not (0.0 <= yf <= 1000.0 and 0.0 <= xf <= 1000.0):
        return None
    return [yf, xf]


def points_from_instances(instances: list[dict[str, Any]]) -> list[list[int]]:
    """Derive [y, x] centroid points in [0, 1000] from polygon or box_2d annotations."""
    pts: list[list[int]] = []
    for inst in instances:
        poly = inst.get("polygon")
        if isinstance(poly, list) and len(poly) >= 3:
            ys = [float(p[0]) for p in poly]
            xs = [float(p[1]) for p in poly]
            pts.append([_clamp_int_1000(sum(ys) / len(ys)), _clamp_int_1000(sum(xs) / len(xs))])
            continue
        box = inst.get("box_2d")
        if isinstance(box, list) and len(box) == 4:
            ymin, xmin, ymax, xmax = [float(v) for v in box]
            pts.append([_clamp_int_1000(0.5 * (ymin + ymax)), _clamp_int_1000(0.5 * (xmin + xmax))])
    pts.sort(key=lambda p: (p[0], p[1]))
    return pts


def format_sft_example(
    image_path: str,
    label: str,
    points: list[list[float | int]],
    *,
    prompt: str | None = None,
    image_id: str | None = None,
    width: int | None = None,
    height: int | None = None,
    coords_in_pixels: bool = False,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Format a Molmo-style pointing & counting example for Halo VLM SFT."""
    clean_label = label.strip()
    if not clean_label:
        raise ValueError("label must be a non-empty string.")

    norm_points: list[list[int]] = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Invalid point: {pt!r}")
        y, x = pt
        if not (_is_finite_num(y) and _is_finite_num(x)):
            raise ValueError(f"Non-finite point: {pt!r}")
        yf, xf = float(y), float(x)
        if coords_in_pixels:
            if not width or not height or width <= 0 or height <= 0:
                raise ValueError("Positive width and height are required when coords_in_pixels=True.")
            yf = yf * 1000.0 / float(height)
            xf = xf * 1000.0 / float(width)
        norm_points.append([_clamp_int_1000(yf), _clamp_int_1000(xf)])

    # Molmo-style deterministic reading-order sort (top-to-bottom, left-to-right).
    norm_points.sort(key=lambda p: (p[0], p[1]))

    target_payload: dict[str, Any] = {
        "label": clean_label,
        "points": norm_points,
        "count": len(norm_points),
    }
    target_json = json.dumps(target_payload, separators=(",", ":"))
    user_text = (
        prompt.strip()
        if prompt is not None and prompt.strip()
        else f"Point to and count all instances of: {clean_label}"
    )

    record: dict[str, Any] = {
        "task": TASK_NAME,
        "id": f"{image_id or Path(image_path).stem}__{clean_label.replace(' ', '_')}__{TASK_NAME}",
        "image_id": image_id or Path(image_path).stem,
        "image_path": image_path,
        "images": [image_path],
        "label": clean_label,
        "count": len(norm_points),
        "is_negative": len(norm_points) == 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": target_json},
        ],
        "ground_truth": target_payload,
        "ground_truth_json": target_json,
    }
    if width is not None:
        record["width"] = width
    if height is not None:
        record["height"] = height
    if meta:
        record["meta"] = meta
    return record


def compute_hungarian_point_similarity(
    pred_points: list[list[float]],
    gt_points: list[list[float]],
    distance_sigma: float = 50.0,
) -> float:
    """
    Hungarian-matched L2 point similarity in [0, 1000] space normalized by max(N_pred, N_gt).

    Per-pair similarity = exp(-L2_dist / distance_sigma).
    """
    n_pred = len(pred_points)
    n_gt = len(gt_points)
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0

    pred_arr = np.asarray(pred_points, dtype=np.float64)
    gt_arr = np.asarray(gt_points, dtype=np.float64)
    diff = pred_arr[:, None, :] - gt_arr[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    sigma = max(1e-6, float(distance_sigma))
    sim_matrix = np.exp(-dists / sigma)

    row_ind, col_ind = linear_sum_assignment(-sim_matrix)
    matched_sim = float(sim_matrix[row_ind, col_ind].sum())
    return matched_sim / float(max(n_pred, n_gt))


def score_completion(
    prediction: Any,
    ground_truth: dict[str, Any] | str,
    *,
    distance_sigma: float = 50.0,
    max_points: int = 128,
) -> dict[str, float]:
    """
    Score a pointing & counting completion.

    Returns dict with keys in [0.0, 1.0]:
        {"reward", "r_format", "r_point", "r_count", "exact_count_match"}
    """
    zero = {
        "reward": 0.0,
        "r_format": 0.0,
        "r_point": 0.0,
        "r_count": 0.0,
        "exact_count_match": 0.0,
    }
    try:
        gt_obj = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except (json.JSONDecodeError, TypeError):
        return zero
    if not isinstance(gt_obj, dict):
        return zero

    gt_points_raw = gt_obj.get("points", [])
    if not isinstance(gt_points_raw, list):
        return zero
    gt_points = [pt for p in gt_points_raw if (pt := _validate_point(p)) is not None]
    gt_count = int(gt_obj.get("count", len(gt_points)))

    text = _extract_completion_text(prediction)
    parsed, is_strict = _parse_json_object(text)
    if parsed is None:
        return zero

    has_label = isinstance(parsed.get("label"), str) and bool(parsed["label"].strip())
    raw_points = parsed.get("points")
    raw_count = parsed.get("count")
    has_valid_count = isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 0

    if not isinstance(raw_points, list):
        return zero

    truncated = len(raw_points) > max_points
    capped_points = raw_points[:max_points]

    valid_points: list[list[float]] = []
    for p in capped_points:
        vp = _validate_point(p)
        if vp is not None:
            valid_points.append(vp)

    # Reject completely invalid coordinate lists when points were emitted.
    if len(capped_points) > 0 and len(valid_points) == 0:
        return zero

    point_validity_ratio = (
        1.0 if len(capped_points) == 0 else float(len(valid_points)) / float(len(capped_points))
    )
    count_consistent = has_valid_count and raw_count == len(raw_points)

    schema_parts = (
        (0.25 if has_label else 0.0)
        + (0.50 * point_validity_ratio)
        + (0.25 if count_consistent else (0.10 if has_valid_count else 0.0))
    )
    r_format = schema_parts * (1.0 if is_strict else 0.5)
    if truncated:
        r_format *= 0.5

    r_point = compute_hungarian_point_similarity(
        valid_points, gt_points, distance_sigma=distance_sigma
    )

    pred_count = int(raw_count) if has_valid_count else len(valid_points)
    count_diff = abs(pred_count - gt_count)
    r_count = 1.0 if count_diff == 0 else float(math.exp(-0.7 * count_diff))
    if not count_consistent:
        r_count *= 0.5

    exact_match = 1.0 if (pred_count == gt_count and len(valid_points) == gt_count) else 0.0
    reward = 0.20 * r_format + 0.50 * r_point + 0.30 * r_count

    return {
        "reward": float(max(0.0, min(1.0, reward))),
        "r_format": float(max(0.0, min(1.0, r_format))),
        "r_point": float(max(0.0, min(1.0, r_point))),
        "r_count": float(max(0.0, min(1.0, r_count))),
        "exact_count_match": float(exact_match),
    }


def _run_self_test() -> None:
    pts = [[400, 600], [150, 200], [150, 800]]
    sft = format_sft_example("images/apples.jpg", "apple", pts)
    assert sft["task"] == TASK_NAME
    assert sft["ground_truth"]["points"] == [[150, 200], [150, 800], [400, 600]]
    assert sft["ground_truth"]["count"] == 3
    assert len(sft["messages"]) == 3

    # Derive points from boxes/polygons helper
    derived = points_from_instances(
        [
            {"box_2d": [100, 100, 200, 300]},
            {"polygon": [[300, 500], [300, 700], [500, 700], [500, 500]]},
        ]
    )
    assert derived == [[150, 200], [400, 600]], f"Unexpected derived points: {derived}"

    gt = sft["ground_truth"]
    exact = score_completion(json.dumps(gt), gt)
    assert exact["reward"] > 0.999 and exact["exact_count_match"] == 1.0, exact

    # Slight jitter (10 units = 1% of image)
    jittered = {
        "label": "apple",
        "points": [[155, 205], [148, 795], [408, 596]],
        "count": 3,
    }
    jit_res = score_completion(json.dumps(jittered), gt)
    assert 0.85 < jit_res["reward"] < 1.0 and jit_res["exact_count_match"] == 1.0, jit_res

    # Off-by-one count
    missing_one = {"label": "apple", "points": [[150, 200], [150, 800]], "count": 2}
    miss_res = score_completion(json.dumps(missing_one), gt)
    assert miss_res["reward"] < jit_res["reward"] and miss_res["exact_count_match"] == 0.0, miss_res

    # Empty negative example
    gt_empty = {"label": "banana", "points": [], "count": 0}
    neg_ok = score_completion(json.dumps(gt_empty), gt_empty)
    assert neg_ok["reward"] == 1.0 and neg_ok["exact_count_match"] == 1.0, neg_ok

    # Out-of-range coordinates
    oob = {"label": "apple", "points": [[-10, 200], [150, 1050]], "count": 2}
    oob_res = score_completion(json.dumps(oob), gt)
    assert oob_res["reward"] == 0.0, oob_res

    # Malformed JSON
    bad = score_completion("There are 3 apples.", gt)
    assert bad["reward"] == 0.0, bad

    # Count / len(points) mismatch penalty
    inconsistent = {"label": "apple", "points": [[150, 200], [150, 800]], "count": 3}
    inc_res = score_completion(json.dumps(inconsistent), gt)
    assert inc_res["r_format"] < 1.0 and inc_res["r_count"] < 1.0, inc_res

    print(
        f"[{TASK_NAME}] self-test PASSED "
        f"(exact={exact['reward']:.3f}, jittered={jit_res['reward']:.3f}, missing_one={miss_res['reward']:.3f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pointing & Object Counting module")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
