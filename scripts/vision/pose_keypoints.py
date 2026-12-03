#!/usr/bin/env python3
"""
Human / Hand / Object Pose & Keypoints module for Gemma 4 token-native [0, 1000] JSON post-training.

Features:
- Distillation formatters for ViTPose / DWPose (`from_vitpose_prediction`) and MediaPipe
  (`from_mediapipe_landmarks`) into Gemma [0, 1000] {"label", "box_2d", "keypoints"} JSON.
- Halo VLM SFT formatter (`format_sft_example`).
- Standard COCO-style Object Keypoint Similarity (OKS) + box IoU Hungarian-matched reward
  (`score_completion`) in [0.0, 1.0].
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

TASK_NAME = "pose_keypoints"

SYSTEM_PROMPT = (
    "You are a precise pose and keypoint estimation assistant. "
    "Return a JSON list of all detected instances. Each item must have keys 'label' (string), "
    "'box_2d' ([ymin, xmin, ymax, xmax]), and 'keypoints' (a JSON object mapping each visible "
    "keypoint name to [y, x]) with integer coordinates normalized to [0, 1000]. "
    "Omit occluded or invisible keypoints. If no matching instances are present, return []."
)

COCO_BODY_KEYPOINTS: list[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# Official COCO per-keypoint OKS sigmas (kappa_i = 2 * sigma_i).
COCO_OKS_SIGMAS: dict[str, float] = {
    "nose": 0.026,
    "left_eye": 0.025,
    "right_eye": 0.025,
    "left_ear": 0.035,
    "right_ear": 0.035,
    "left_shoulder": 0.079,
    "right_shoulder": 0.079,
    "left_elbow": 0.072,
    "right_elbow": 0.072,
    "left_wrist": 0.062,
    "right_wrist": 0.062,
    "left_hip": 0.107,
    "right_hip": 0.107,
    "left_knee": 0.087,
    "right_knee": 0.087,
    "left_ankle": 0.089,
    "right_ankle": 0.089,
}

MEDIAPIPE_HAND_KEYPOINTS: list[str] = [
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
]

HAND_OKS_SIGMAS: dict[str, float] = {name: 0.035 for name in MEDIAPIPE_HAND_KEYPOINTS}

DEFAULT_OKS_SIGMAS: dict[str, float] = {**COCO_OKS_SIGMAS, **HAND_OKS_SIGMAS}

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


def _validate_box(box: Any) -> list[float] | None:
    if not isinstance(box, list) or len(box) != 4:
        return None
    if not all(_is_finite_num(v) for v in box):
        return None
    ymin, xmin, ymax, xmax = [float(v) for v in box]
    if not all(0.0 <= v <= 1000.0 for v in (ymin, xmin, ymax, xmax)):
        return None
    if not (ymin < ymax and xmin < xmax):
        return None
    return [ymin, xmin, ymax, xmax]


def _validate_keypoints(kps: Any) -> dict[str, list[float]] | None:
    if not isinstance(kps, dict):
        return None
    cleaned: dict[str, list[float]] = {}
    for name, pt in kps.items():
        if not isinstance(name, str) or not name.strip():
            return None
        if not isinstance(pt, list) or len(pt) != 2:
            return None
        y, x = pt
        if not (_is_finite_num(y) and _is_finite_num(x)):
            return None
        yf, xf = float(y), float(x)
        if not (0.0 <= yf <= 1000.0 and 0.0 <= xf <= 1000.0):
            return None
        cleaned[name.strip()] = [yf, xf]
    return cleaned


def _normalize_box(
    box: list[float | int],
    *,
    width: int | None = None,
    height: int | None = None,
    coords_in_pixels: bool = False,
) -> list[int]:
    if len(box) != 4 or not all(_is_finite_num(v) for v in box):
        raise ValueError(f"Invalid box_2d: {box!r}")
    ymin, xmin, ymax, xmax = [float(v) for v in box]
    if coords_in_pixels:
        if not width or not height or width <= 0 or height <= 0:
            raise ValueError("Positive width and height are required when coords_in_pixels=True.")
        ymin = ymin * 1000.0 / float(height)
        ymax = ymax * 1000.0 / float(height)
        xmin = xmin * 1000.0 / float(width)
        xmax = xmax * 1000.0 / float(width)
    y0, x0, y1, x1 = (
        _clamp_int_1000(ymin),
        _clamp_int_1000(xmin),
        _clamp_int_1000(ymax),
        _clamp_int_1000(xmax),
    )
    if y1 <= y0:
        y1 = min(1000, y0 + 1)
        if y1 <= y0:
            y0 = max(0, y1 - 1)
    if x1 <= x0:
        x1 = min(1000, x0 + 1)
        if x1 <= x0:
            x0 = max(0, x1 - 1)
    return [y0, x0, y1, x1]


def from_vitpose_prediction(
    predictions: list[dict[str, Any]],
    width: int,
    height: int,
    *,
    score_threshold: float = 0.3,
    keypoint_names: list[str] | None = None,
    label: str = "person",
) -> list[dict[str, Any]]:
    """
    Distill ViTPose / DWPose predictions into Gemma [0, 1000] pose instances.

    Expected input per item:
        {"bbox": [x1, y1, x2, y2], "keypoints": [[x, y, score], ...], "label": optional}
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive.")
    names = keypoint_names or COCO_BODY_KEYPOINTS
    instances: list[dict[str, Any]] = []

    for pred in predictions:
        raw_kps = pred.get("keypoints", [])
        kp_dict: dict[str, list[int]] = {}
        for idx, kp in enumerate(raw_kps):
            if idx >= len(names) or len(kp) < 2:
                continue
            x, y = float(kp[0]), float(kp[1])
            conf = float(kp[2]) if len(kp) >= 3 else 1.0
            if conf < score_threshold:
                continue
            kp_dict[names[idx]] = [
                _clamp_int_1000(y * 1000.0 / float(height)),
                _clamp_int_1000(x * 1000.0 / float(width)),
            ]
        if not kp_dict:
            continue

        if "bbox" in pred and len(pred["bbox"]) == 4:
            x1, y1, x2, y2 = [float(v) for v in pred["bbox"]]
            box_2d = _normalize_box([y1, x1, y2, x2], width=width, height=height, coords_in_pixels=True)
        else:
            ys = [pt[0] for pt in kp_dict.values()]
            xs = [pt[1] for pt in kp_dict.values()]
            box_2d = _normalize_box([min(ys), min(xs), max(ys), max(xs)])

        instances.append(
            {
                "label": str(pred.get("label", label)).strip() or label,
                "box_2d": box_2d,
                "keypoints": kp_dict,
            }
        )

    instances.sort(key=lambda d: (d["box_2d"][0], d["box_2d"][1]))
    return instances


def from_mediapipe_landmarks(
    landmarks: list[dict[str, float]],
    *,
    label: str = "hand",
    keypoint_names: list[str] | None = None,
    visibility_threshold: float = 0.5,
    box_padding: int = 15,
) -> dict[str, Any] | None:
    """
    Distill MediaPipe normalized [0, 1] landmarks ({x, y, visibility?}) into a Gemma [0, 1000] instance.
    """
    names = keypoint_names or MEDIAPIPE_HAND_KEYPOINTS
    kp_dict: dict[str, list[int]] = {}
    for idx, lm in enumerate(landmarks):
        if idx >= len(names):
            break
        vis = float(lm.get("visibility", 1.0))
        if vis < visibility_threshold:
            continue
        x = float(lm["x"]) * 1000.0
        y = float(lm["y"]) * 1000.0
        kp_dict[names[idx]] = [_clamp_int_1000(y), _clamp_int_1000(x)]

    if not kp_dict:
        return None

    ys = [pt[0] for pt in kp_dict.values()]
    xs = [pt[1] for pt in kp_dict.values()]
    box_2d = _normalize_box(
        [
            min(ys) - box_padding,
            min(xs) - box_padding,
            max(ys) + box_padding,
            max(xs) + box_padding,
        ]
    )
    return {"label": label, "box_2d": box_2d, "keypoints": kp_dict}


def format_sft_example(
    image_path: str,
    instances: list[dict[str, Any]],
    *,
    label: str = "person",
    keypoint_names: list[str] | None = None,
    prompt: str | None = None,
    image_id: str | None = None,
    width: int | None = None,
    height: int | None = None,
    coords_in_pixels: bool = False,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Format a pose & keypoints example for Halo VLM SFT."""
    cleaned: list[dict[str, Any]] = []
    inferred_names: list[str] = []

    for inst in instances:
        inst_label = str(inst.get("label", label)).strip() or label
        box_2d = _normalize_box(
            inst["box_2d"],
            width=width,
            height=height,
            coords_in_pixels=coords_in_pixels,
        )
        raw_kps = inst.get("keypoints", {})
        if not isinstance(raw_kps, dict):
            raise ValueError("keypoints must be a dict mapping keypoint name -> [y, x].")
        norm_kps: dict[str, list[int]] = {}
        for k_name, pt in raw_kps.items():
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"Invalid keypoint {k_name!r}: {pt!r}")
            y, x = pt
            if not (_is_finite_num(y) and _is_finite_num(x)):
                raise ValueError(f"Non-finite keypoint {k_name!r}: {pt!r}")
            yf, xf = float(y), float(x)
            if coords_in_pixels:
                if not width or not height or width <= 0 or height <= 0:
                    raise ValueError("Positive width and height are required when coords_in_pixels=True.")
                yf = yf * 1000.0 / float(height)
                xf = xf * 1000.0 / float(width)
            norm_kps[str(k_name).strip()] = [_clamp_int_1000(yf), _clamp_int_1000(xf)]
            if str(k_name).strip() not in inferred_names:
                inferred_names.append(str(k_name).strip())
        cleaned.append({"label": inst_label, "box_2d": box_2d, "keypoints": norm_kps})

    cleaned.sort(key=lambda d: (d["box_2d"][0], d["box_2d"][1]))
    kp_list = keypoint_names or inferred_names or COCO_BODY_KEYPOINTS
    target_json = json.dumps(cleaned, separators=(",", ":"))
    user_text = (
        prompt.strip()
        if prompt is not None and prompt.strip()
        else f"Detect bounding boxes and keypoints ({', '.join(kp_list)}) for all instances of: {label}"
    )

    record: dict[str, Any] = {
        "task": TASK_NAME,
        "id": f"{image_id or Path(image_path).stem}__{label.replace(' ', '_')}__{TASK_NAME}",
        "image_id": image_id or Path(image_path).stem,
        "image_path": image_path,
        "images": [image_path],
        "label": label,
        "keypoint_names": kp_list,
        "num_instances": len(cleaned),
        "is_negative": len(cleaned) == 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": target_json},
        ],
        "ground_truth": cleaned,
        "ground_truth_json": target_json,
    }
    if width is not None:
        record["width"] = width
    if height is not None:
        record["height"] = height
    if meta:
        record["meta"] = meta
    return record


def compute_box_iou(box_a: list[float], box_b: list[float]) -> float:
    ay0, ax0, ay1, ax1 = box_a
    by0, bx0, by1, bx1 = box_b
    iy0, ix0 = max(ay0, by0), max(ax0, bx0)
    iy1, ix1 = min(ay1, by1), min(ax1, bx1)
    inter = max(0.0, iy1 - iy0) * max(0.0, ix1 - ix0)
    area_a = max(0.0, ay1 - ay0) * max(0.0, ax1 - ax0)
    area_b = max(0.0, by1 - by0) * max(0.0, bx1 - bx0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_instance_oks(
    pred_kps: dict[str, list[float]],
    gt_kps: dict[str, list[float]],
    gt_box: list[float],
    *,
    sigmas: dict[str, float] | None = None,
    default_sigma: float = 0.05,
) -> float:
    """
    Compute standard COCO Object Keypoint Similarity (OKS) between one predicted and one GT instance.

    OKS = mean_{k in gt_kps} [ 1(k in pred_kps) * exp(-d_k^2 / (2 * area * (2 * sigma_k)^2)) ]
    """
    if not gt_kps:
        return 1.0 if not pred_kps else 0.0

    sigma_map = sigmas if sigmas is not None else DEFAULT_OKS_SIGMAS
    ymin, xmin, ymax, xmax = gt_box
    area = max(1.0, (ymax - ymin) * (xmax - xmin))

    total = 0.0
    for name, gt_pt in gt_kps.items():
        pred_pt = pred_kps.get(name)
        if pred_pt is None:
            continue
        dy = pred_pt[0] - gt_pt[0]
        dx = pred_pt[1] - gt_pt[1]
        d_sq = dy * dy + dx * dx
        kappa = 2.0 * float(sigma_map.get(name, default_sigma))
        denom = 2.0 * area * (kappa * kappa)
        total += math.exp(-d_sq / max(1e-9, denom))

    return float(total / len(gt_kps))


def score_completion(
    prediction: Any,
    ground_truth: list[dict[str, Any]] | str,
    *,
    sigmas: dict[str, float] | None = None,
    default_sigma: float = 0.05,
    max_pred_instances: int = 32,
) -> dict[str, float]:
    """
    Score a pose & keypoints completion with Hungarian-matched OKS + box IoU.

    Returns dict with keys in [0.0, 1.0]:
        {"reward", "r_format", "r_oks", "r_box_iou", "r_count"}
    """
    zero = {
        "reward": 0.0,
        "r_format": 0.0,
        "r_oks": 0.0,
        "r_box_iou": 0.0,
        "r_count": 0.0,
    }
    try:
        gt_raw = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except (json.JSONDecodeError, TypeError):
        return zero
    if not isinstance(gt_raw, list):
        return zero

    gt_instances: list[dict[str, Any]] = []
    for item in gt_raw:
        if not isinstance(item, dict):
            continue
        box = _validate_box(item.get("box_2d"))
        kps = _validate_keypoints(item.get("keypoints", {}))
        if box is not None and kps is not None:
            gt_instances.append({"box_2d": box, "keypoints": kps})

    text = _extract_completion_text(prediction)
    raw_items, is_strict = _parse_json_list(text)
    if raw_items is None:
        return zero

    if len(raw_items) == 0:
        r_format = 1.0 if is_strict else 0.5
        if len(gt_instances) == 0:
            reward = 0.15 * r_format + 0.60 * 1.0 + 0.15 * 1.0 + 0.10 * 1.0
            return {
                "reward": float(reward),
                "r_format": float(r_format),
                "r_oks": 1.0,
                "r_box_iou": 1.0,
                "r_count": 1.0,
            }
        r_count = float(math.exp(-0.7 * len(gt_instances)))
        reward = 0.15 * r_format + 0.10 * r_count
        return {
            "reward": float(reward),
            "r_format": float(r_format),
            "r_oks": 0.0,
            "r_box_iou": 0.0,
            "r_count": float(r_count),
        }

    truncated = len(raw_items) > max_pred_instances
    items = raw_items[:max_pred_instances]

    pred_instances: list[dict[str, Any]] = []
    valid_item_count = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        has_label = isinstance(item.get("label"), str) and bool(item["label"].strip())
        box = _validate_box(item.get("box_2d"))
        kps = _validate_keypoints(item.get("keypoints"))
        if box is not None and kps is not None:
            pred_instances.append({"box_2d": box, "keypoints": kps})
            if has_label:
                valid_item_count += 1

    if not pred_instances:
        return zero

    schema_ratio = float(valid_item_count) / float(len(items))
    r_format = schema_ratio * (1.0 if is_strict else 0.5)
    if truncated:
        r_format *= 0.5

    n_pred = len(pred_instances)
    n_gt = len(gt_instances)
    if n_gt == 0:
        r_oks = 0.0
        r_box_iou = 0.0
    else:
        oks_mat = np.zeros((n_pred, n_gt), dtype=np.float64)
        iou_mat = np.zeros((n_pred, n_gt), dtype=np.float64)
        for i, pred in enumerate(pred_instances):
            for j, gt in enumerate(gt_instances):
                oks_mat[i, j] = compute_instance_oks(
                    pred["keypoints"],
                    gt["keypoints"],
                    gt["box_2d"],
                    sigmas=sigmas,
                    default_sigma=default_sigma,
                )
                iou_mat[i, j] = compute_box_iou(pred["box_2d"], gt["box_2d"])
        # Match primarily by OKS with box IoU tie-breaking.
        combined = 0.85 * oks_mat + 0.15 * iou_mat
        row_ind, col_ind = linear_sum_assignment(-combined)
        denom = float(max(n_pred, n_gt))
        r_oks = float(oks_mat[row_ind, col_ind].sum()) / denom
        r_box_iou = float(iou_mat[row_ind, col_ind].sum()) / denom

    count_diff = abs(n_pred - n_gt)
    r_count = 1.0 if count_diff == 0 else float(math.exp(-0.7 * count_diff))
    reward = 0.15 * r_format + 0.60 * r_oks + 0.15 * r_box_iou + 0.10 * r_count

    return {
        "reward": float(max(0.0, min(1.0, reward))),
        "r_format": float(max(0.0, min(1.0, r_format))),
        "r_oks": float(max(0.0, min(1.0, r_oks))),
        "r_box_iou": float(max(0.0, min(1.0, r_box_iou))),
        "r_count": float(max(0.0, min(1.0, r_count))),
    }


def _run_self_test() -> None:
    # 1. ViTPose distillation test
    vitpose_raw = [
        {
            "bbox": [100, 50, 400, 450],  # x1, y1, x2, y2 in 1000x500 image
            "keypoints": [
                [250, 100, 0.95],  # nose
                [230, 90, 0.90],   # left_eye
                [270, 90, 0.10],   # right_eye (below threshold -> omitted)
                [210, 95, 0.80],   # left_ear
                [290, 95, 0.80],   # right_ear
                [180, 180, 0.92],  # left_shoulder
                [320, 180, 0.91],  # right_shoulder
            ],
        }
    ]
    distilled_body = from_vitpose_prediction(vitpose_raw, width=1000, height=500, score_threshold=0.3)
    assert len(distilled_body) == 1
    assert distilled_body[0]["box_2d"] == [100, 100, 900, 400]
    assert "right_eye" not in distilled_body[0]["keypoints"]
    assert distilled_body[0]["keypoints"]["nose"] == [200, 250]

    # 2. MediaPipe hand distillation test
    mp_hand = [
        {"x": 0.50, "y": 0.80, "visibility": 0.99},  # wrist
        {"x": 0.45, "y": 0.72, "visibility": 0.95},  # thumb_cmc
        {"x": 0.40, "y": 0.64, "visibility": 0.95},  # thumb_mcp
        {"x": 0.36, "y": 0.56, "visibility": 0.95},  # thumb_ip
        {"x": 0.33, "y": 0.48, "visibility": 0.95},  # thumb_tip
    ]
    hand_inst = from_mediapipe_landmarks(mp_hand, label="hand")
    assert hand_inst is not None
    assert hand_inst["keypoints"]["wrist"] == [800, 500]
    assert hand_inst["keypoints"]["thumb_tip"] == [480, 330]

    # 3. SFT formatting
    sft = format_sft_example("images/person.jpg", distilled_body, label="person")
    assert sft["task"] == TASK_NAME
    assert len(sft["messages"]) == 3
    assert sft["ground_truth_json"] == sft["messages"][2]["content"]

    # 4. Reward scoring tests
    gt = sft["ground_truth"]
    exact = score_completion(json.dumps(gt), gt)
    assert exact["reward"] > 0.999 and exact["r_oks"] > 0.999, exact

    # Slightly noisy keypoints
    noisy = [
        {
            "label": "person",
            "box_2d": gt[0]["box_2d"],
            "keypoints": {
                k: [min(1000, v[0] + 12), min(1000, v[1] + 12)]
                for k, v in gt[0]["keypoints"].items()
            },
        }
    ]
    noisy_res = score_completion(json.dumps(noisy), gt)
    assert 0.7 < noisy_res["reward"] < exact["reward"], noisy_res

    # Missing half the keypoints
    partial_kps = dict(list(gt[0]["keypoints"].items())[:3])
    partial = [{"label": "person", "box_2d": gt[0]["box_2d"], "keypoints": partial_kps}]
    partial_res = score_completion(json.dumps(partial), gt)
    assert partial_res["r_oks"] < 0.6 and partial_res["reward"] < noisy_res["reward"], partial_res

    # Empty negative example
    neg_ok = score_completion("[]", [])
    assert neg_ok["reward"] == 1.0, neg_ok

    # Out-of-range coordinates
    oob = [
        {
            "label": "person",
            "box_2d": [100, 100, 1200, 400],
            "keypoints": {"nose": [-5, 250]},
        }
    ]
    oob_res = score_completion(json.dumps(oob), gt)
    assert oob_res["reward"] == 0.0, oob_res

    # Malformed output
    bad_res = score_completion("Person standing in the middle", gt)
    assert bad_res["reward"] == 0.0, bad_res

    print(
        f"[{TASK_NAME}] self-test PASSED "
        f"(exact={exact['reward']:.3f}, noisy={noisy_res['reward']:.3f}, partial={partial_res['reward']:.3f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose & Keypoints module")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
