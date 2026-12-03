#!/usr/bin/env python3
"""
GUI & Screen Grounding module for Gemma 4 token-native [0, 1000] JSON vision post-training.

Formats accessibility trees / OmniParser UI detections into Halo VLM SFT examples and
scores predictions with verifiable point-in-box hit rate, 2D box IoU, and point proximity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from typing import Any

TASK_NAME = "gui_grounding"

SYSTEM_PROMPT = (
    "You are a precise GUI grounding assistant. "
    "Locate the UI element matching the user's instruction and respond strictly with a JSON object: "
    '{"element": "<description>", "point": [y, x], "box_2d": [ymin, xmin, ymax, xmax]} '
    "with integer coordinates normalized to [0, 1000] (y is vertical, x is horizontal)."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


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
        if isinstance(last, dict):
            content = last.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
    if isinstance(prediction, dict):
        if "element" in prediction or "point" in prediction or "box_2d" in prediction:
            return json.dumps(prediction, separators=(",", ":"))
        content = prediction.get("content", "")
        if isinstance(content, str):
            return content
    return ""


def _parse_json_obj(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse a JSON object (or 1-element list of object) from model output."""
    stripped = text.strip()
    if not stripped:
        return None, False

    def _unwrap(parsed: Any) -> dict[str, Any] | None:
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
            return parsed[0]
        return None

    try:
        obj = _unwrap(json.loads(stripped))
        if obj is not None:
            return obj, True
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
            obj = _unwrap(json.loads(candidate))
            if obj is not None:
                return obj, False
        except json.JSONDecodeError:
            pass

    return None, False


def _validate_point(pt: Any) -> list[float] | None:
    if not isinstance(pt, (list, tuple)) or len(pt) != 2:
        return None
    y, x = pt
    if not (_is_finite_num(y) and _is_finite_num(x)):
        return None
    yf, xf = float(y), float(x)
    if not (0.0 <= yf <= 1000.0 and 0.0 <= xf <= 1000.0):
        return None
    return [yf, xf]


def _validate_box(box: Any) -> list[float] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(_is_finite_num(v) for v in box):
        return None
    ymin, xmin, ymax, xmax = (float(v) for v in box)
    if not all(0.0 <= v <= 1000.0 for v in (ymin, xmin, ymax, xmax)):
        return None
    if ymin >= ymax or xmin >= xmax:
        return None
    return [ymin, xmin, ymax, xmax]


def normalize_gui_box(
    box_xyxy: list[float] | tuple[float, float, float, float],
    width: int,
    height: int,
) -> list[int]:
    """Convert pixel [xmin, ymin, xmax, ymax] box into normalized [ymin, xmin, ymax, xmax] in [0, 1000]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: width={width}, height={height}")
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    ymin = _clamp_int_1000(min(y1, y2) * 1000.0 / float(height))
    xmin = _clamp_int_1000(min(x1, x2) * 1000.0 / float(width))
    ymax = _clamp_int_1000(max(y1, y2) * 1000.0 / float(height))
    xmax = _clamp_int_1000(max(x1, x2) * 1000.0 / float(width))
    if ymax <= ymin:
        ymax = min(1000, ymin + 1)
    if xmax <= xmin:
        xmax = min(1000, xmin + 1)
    return [ymin, xmin, ymax, xmax]


def extract_elements_from_a11y_tree(
    a11y_tree: dict[str, Any] | list[dict[str, Any]],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Extract normalized [0, 1000] UI elements from an accessibility tree or OmniParser list."""
    elements: list[dict[str, Any]] = []

    def _visit(node: Any) -> None:
        if isinstance(node, list):
            for child in node:
                _visit(child)
            return
        if not isinstance(node, dict):
            return

        label = (
            node.get("element")
            or node.get("name")
            or node.get("content")
            or node.get("text")
            or node.get("aria_label")
            or node.get("role")
        )
        raw_box = node.get("bbox") or node.get("box_xyxy") or node.get("bounds")
        norm_box: list[int] | None = None

        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4 and all(_is_finite_num(v) for v in raw_box):
            vals = [float(v) for v in raw_box]
            # Support normalized [0, 1] OmniParser boxes as well as pixel boxes.
            if all(0.0 <= v <= 1.0 for v in vals):
                vals = [vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height]
            norm_box = normalize_gui_box(vals, width=width, height=height)
        elif isinstance(raw_box, dict) and all(k in raw_box for k in ("x", "y", "width", "height")):
            x, y = float(raw_box["x"]), float(raw_box["y"])
            w, h = float(raw_box["width"]), float(raw_box["height"])
            if w > 0 and h > 0:
                norm_box = normalize_gui_box([x, y, x + w, y + h], width=width, height=height)

        if label and isinstance(label, str) and label.strip() and norm_box is not None:
            ymin, xmin, ymax, xmax = norm_box
            point = [int(round(0.5 * (ymin + ymax))), int(round(0.5 * (xmin + xmax)))]
            elements.append(
                {
                    "element": label.strip(),
                    "point": point,
                    "box_2d": norm_box,
                }
            )

        for child in node.get("children", []) or []:
            _visit(child)

    _visit(a11y_tree)
    return elements


def format_sft_example(
    image_path: str,
    instruction: str,
    target_element: dict[str, Any],
    image_width: int | None = None,
    image_height: int | None = None,
    example_id: str | None = None,
) -> dict[str, Any]:
    """Format a single GUI grounding example for Halo VLM SFT."""
    label = str(target_element.get("element") or target_element.get("label") or instruction).strip()

    if "box_2d" in target_element:
        box = _validate_box(target_element["box_2d"])
        if box is None:
            raise ValueError(f"Invalid normalized box_2d: {target_element['box_2d']}")
        box_int = [_clamp_int_1000(v) for v in box]
    elif ("bbox" in target_element or "box_xyxy" in target_element) and image_width and image_height:
        raw_box = target_element.get("bbox", target_element.get("box_xyxy"))
        box_int = normalize_gui_box(raw_box, width=image_width, height=image_height)
    else:
        raise ValueError("target_element must contain normalized 'box_2d' or pixel 'bbox' with image_width/height")

    if "point" in target_element:
        pt = _validate_point(target_element["point"])
        if pt is None:
            raise ValueError(f"Invalid normalized point: {target_element['point']}")
        pt_int = [_clamp_int_1000(pt[0]), _clamp_int_1000(pt[1])]
    else:
        ymin, xmin, ymax, xmax = box_int
        pt_int = [int(round(0.5 * (ymin + ymax))), int(round(0.5 * (xmin + xmax)))]

    ground_truth = {
        "element": label,
        "point": pt_int,
        "box_2d": box_int,
    }
    target_json = json.dumps(ground_truth, separators=(",", ":"))
    user_text = f"Ground the UI element for the instruction: {instruction.strip()}"

    if example_id is None:
        digest = hashlib.sha1(f"{image_path}|{instruction}|{target_json}".encode("utf-8")).hexdigest()[:12]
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
        "ground_truth": ground_truth,
        "ground_truth_json": target_json,
    }


def compute_box_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute 2D IoU for [ymin, xmin, ymax, xmax] boxes."""
    inter_ymin = max(box_a[0], box_b[0])
    inter_xmin = max(box_a[1], box_b[1])
    inter_ymax = min(box_a[2], box_b[2])
    inter_xmax = min(box_a[3], box_b[3])

    inter_h = max(0.0, inter_ymax - inter_ymin)
    inter_w = max(0.0, inter_xmax - inter_xmin)
    inter_area = inter_h * inter_w

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0.0 else 0.0


def score_completion(
    prediction: Any,
    ground_truth: dict[str, Any] | list[dict[str, Any]] | str,
) -> dict[str, float]:
    """Score a GUI grounding prediction against ground truth. Returns dict with 'reward' in [0, 1]."""
    gt_raw = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    if isinstance(gt_raw, list) and gt_raw:
        gt_raw = gt_raw[0]
    if not isinstance(gt_raw, dict):
        return {"reward": 0.0, "r_format": 0.0, "r_hit": 0.0, "r_box_iou": 0.0, "r_point_dist": 0.0}

    gt_box = _validate_box(gt_raw.get("box_2d"))
    gt_point = _validate_point(gt_raw.get("point"))
    if gt_box is None:
        return {"reward": 0.0, "r_format": 0.0, "r_hit": 0.0, "r_box_iou": 0.0, "r_point_dist": 0.0}
    if gt_point is None:
        gt_point = [0.5 * (gt_box[0] + gt_box[2]), 0.5 * (gt_box[1] + gt_box[3])]

    text = _extract_completion_text(prediction)
    pred_obj, is_strict = _parse_json_obj(text)
    if pred_obj is None:
        return {"reward": 0.0, "r_format": 0.0, "r_hit": 0.0, "r_box_iou": 0.0, "r_point_dist": 0.0}

    has_element = isinstance(pred_obj.get("element"), str) and bool(pred_obj["element"].strip())
    pred_point = _validate_point(pred_obj.get("point"))
    pred_box = _validate_box(pred_obj.get("box_2d"))

    valid_fields = int(has_element) + int(pred_point is not None) + int(pred_box is not None)
    if pred_point is None and pred_box is None:
        return {"reward": 0.0, "r_format": 0.0, "r_hit": 0.0, "r_box_iou": 0.0, "r_point_dist": 0.0}

    r_format = (valid_fields / 3.0) * (1.0 if is_strict else 0.5)

    if pred_point is None and pred_box is not None:
        pred_point = [0.5 * (pred_box[0] + pred_box[2]), 0.5 * (pred_box[1] + pred_box[3])]

    assert pred_point is not None
    r_hit = (
        1.0
        if (gt_box[0] <= pred_point[0] <= gt_box[2] and gt_box[1] <= pred_point[1] <= gt_box[3])
        else 0.0
    )
    r_box_iou = compute_box_iou(pred_box, gt_box) if pred_box is not None else 0.0

    dist_norm = math.hypot(pred_point[0] - gt_point[0], pred_point[1] - gt_point[1]) / 1000.0
    r_point_dist = float(math.exp(-dist_norm / 0.15))

    reward = 0.15 * r_format + 0.45 * r_hit + 0.25 * r_box_iou + 0.15 * r_point_dist
    reward = max(0.0, min(1.0, float(reward)))

    return {
        "reward": reward,
        "r_format": float(r_format),
        "r_hit": float(r_hit),
        "r_box_iou": float(r_box_iou),
        "r_point_dist": float(r_point_dist),
    }


def run_self_test() -> None:
    """Offline self-test covering formatting, A11y extraction, scoring, and edge cases."""
    a11y_sample = {
        "role": "window",
        "name": "Settings",
        "children": [
            {"role": "button", "name": "Save Changes", "bbox": [960, 810, 1152, 864]},
            {"role": "textbox", "aria_label": "Search settings", "bounds": {"x": 192, "y": 54, "width": 576, "height": 54}},
        ],
    }
    extracted = extract_elements_from_a11y_tree(a11y_sample, width=1920, height=1080)
    assert len(extracted) == 2, f"Expected 2 elements, got {len(extracted)}"
    assert extracted[0]["element"] == "Save Changes"
    assert extracted[0]["box_2d"] == [750, 500, 800, 600]
    assert extracted[0]["point"] == [775, 550]

    example = format_sft_example(
        image_path="/tmp/screen.png",
        instruction="Click the Save Changes button",
        target_element=extracted[0],
    )
    assert example["task"] == TASK_NAME
    assert len(example["messages"]) == 3
    gt = example["ground_truth"]

    # 1. Exact match
    s_exact = score_completion(example["ground_truth_json"], gt)
    assert abs(s_exact["reward"] - 1.0) < 1e-6, f"Expected 1.0, got {s_exact}"

    # 2. Point hits GT box, box slightly shifted
    pred_hit = json.dumps({"element": "Save Changes", "point": [770, 540], "box_2d": [745, 495, 805, 605]})
    s_hit = score_completion(pred_hit, gt)
    assert s_hit["r_hit"] == 1.0 and 0.7 < s_hit["reward"] < 1.0, f"Unexpected hit score: {s_hit}"

    # 3. Point misses GT box completely
    pred_miss = json.dumps({"element": "Cancel", "point": [100, 100], "box_2d": [80, 80, 120, 140]})
    s_miss = score_completion(pred_miss, gt)
    assert s_miss["r_hit"] == 0.0 and s_miss["r_box_iou"] == 0.0 and s_miss["reward"] < 0.3, f"Unexpected miss score: {s_miss}"

    # 4. Fenced JSON discounted
    s_fenced = score_completion(f"```json\n{example['ground_truth_json']}\n```", gt)
    assert s_fenced["r_format"] == 0.5 and s_fenced["reward"] < s_exact["reward"], f"Unexpected fenced score: {s_fenced}"

    # 5. Edge cases: out-of-range, malformed, empty
    s_oor = score_completion(json.dumps({"element": "Save", "point": [1200, -5], "box_2d": [900, 900, 1100, 1200]}), gt)
    assert s_oor["reward"] == 0.0, f"Out-of-range should be 0.0, got {s_oor}"

    for bad in ("", "Click Save at top right", "{bad json", "[]"):
        s_bad = score_completion(bad, gt)
        assert s_bad["reward"] == 0.0, f"Malformed {bad!r} should be 0.0, got {s_bad}"

    print(f"[{TASK_NAME}] self-test passed: exact={s_exact['reward']:.3f}, hit={s_hit['reward']:.3f}, miss={s_miss['reward']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GUI Grounding vision task module")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
