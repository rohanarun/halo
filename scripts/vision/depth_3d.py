#!/usr/bin/env python3
"""
Relative Depth & 3D Oriented Boxes module for Gemma 4 token-native JSON vision post-training.

Distills depth-ordered instance lists (with metric depth_m, pairwise front/behind relations,
and 3D oriented boxes [x, y, z, w, h, d, yaw]) from Depth Anything V2 / UniDepth maps,
and scores predictions with Kendall/pairwise depth rank concordance and 3D oriented IoU.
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

TASK_NAME = "depth_3d"

SYSTEM_PROMPT = (
    "You are a 3D spatial perception assistant. "
    "Order the requested objects from nearest to farthest and estimate their 3D oriented boxes. "
    "Respond strictly with a JSON object: "
    '{"objects": [{"label": str, "depth_m": float, "box_2d": [ymin, xmin, ymax, xmax], '
    '"box_3d": [x, y, z, w, h, d, yaw]}], '
    '"relations": [{"front": str, "behind": str}]} '
    "where box_2d is in [0, 1000] and box_3d is in meters with yaw in radians."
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
        return json.dumps(prediction, separators=(",", ":"))
    if isinstance(prediction, dict):
        if "objects" in prediction or "box_3d" in prediction or "depth_m" in prediction:
            return json.dumps(prediction, separators=(",", ":"))
        content = prediction.get("content", "")
        if isinstance(content, str):
            return content
    return ""


def _parse_json_any(text: str) -> tuple[Any | None, bool]:
    stripped = text.strip()
    if not stripped:
        return None, False

    try:
        return json.loads(stripped), True
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(stripped)
    candidate = fence_match.group(1).strip() if fence_match else None
    if candidate is None:
        spans = []
        for lch, rch in (("{", "}"), ("[", "]")):
            l_idx, r_idx = stripped.find(lch), stripped.rfind(rch)
            if l_idx != -1 and r_idx > l_idx:
                spans.append((l_idx, r_idx + 1))
        if spans:
            spans.sort(key=lambda s: s[1] - s[0], reverse=True)
            candidate = stripped[spans[0][0] : spans[0][1]]

    if candidate is not None:
        try:
            return json.loads(candidate), False
        except json.JSONDecodeError:
            pass

    return None, False


def _validate_box_2d(box: Any) -> list[float] | None:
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


def _validate_box_3d(box: Any) -> list[float] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 7:
        return None
    if not all(_is_finite_num(v) for v in box):
        return None
    x, y, z, w, h, d, yaw = (float(v) for v in box)
    if w <= 0.0 or h <= 0.0 or d <= 0.0:
        return None
    if abs(x) > 500.0 or abs(y) > 500.0 or z < -10.0 or z > 500.0:
        return None
    if w > 200.0 or h > 200.0 or d > 200.0:
        return None
    return [x, y, z, w, h, d, yaw]


def distill_from_depth_map(
    instances: list[dict[str, Any]],
    depth_map: np.ndarray,
    intrinsics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Distill depth-ordered objects, 3D boxes, and front/behind relations from Depth Anything V2 / UniDepth."""
    if depth_map.ndim != 2:
        raise ValueError(f"depth_map must be 2D (H, W), got shape {depth_map.shape}")
    height, width = depth_map.shape
    fx = float((intrinsics or {}).get("fx", max(width, height)))
    fy = float((intrinsics or {}).get("fy", fx))
    cx = float((intrinsics or {}).get("cx", width * 0.5))
    cy = float((intrinsics or {}).get("cy", height * 0.5))

    objects: list[dict[str, Any]] = []
    for inst in instances:
        label = str(inst.get("label", "object")).strip()
        if "box_2d" in inst:
            ymin, xmin, ymax, xmax = inst["box_2d"]
            py1 = max(0, min(height - 1, int(round(ymin * height / 1000.0))))
            px1 = max(0, min(width - 1, int(round(xmin * width / 1000.0))))
            py2 = max(py1 + 1, min(height, int(round(ymax * height / 1000.0))))
            px2 = max(px1 + 1, min(width, int(round(xmax * width / 1000.0))))
            box_2d = [_clamp_int_1000(v) for v in (ymin, xmin, ymax, xmax)]
        else:
            px1, py1, px2, py2 = (int(round(v)) for v in inst["box_xyxy"])
            px1, py1 = max(0, px1), max(0, py1)
            px2, py2 = min(width, max(px1 + 1, px2)), min(height, max(py1 + 1, py2))
            box_2d = [
                _clamp_int_1000(py1 * 1000.0 / height),
                _clamp_int_1000(px1 * 1000.0 / width),
                _clamp_int_1000(py2 * 1000.0 / height),
                _clamp_int_1000(px2 * 1000.0 / width),
            ]

        patch = depth_map[py1:py2, px1:px2]
        valid_depths = patch[np.isfinite(patch) & (patch > 0)]
        if valid_depths.size == 0:
            continue

        z_med = float(np.median(valid_depths))
        z_low, z_high = float(np.percentile(valid_depths, 15)), float(np.percentile(valid_depths, 85))
        u_c = 0.5 * (px1 + px2)
        v_c = 0.5 * (py1 + py2)

        x_3d = (u_c - cx) * z_med / fx
        y_3d = (v_c - cy) * z_med / fy
        w_3d = max(0.05, (px2 - px1) * z_med / fx)
        h_3d = max(0.05, (py2 - py1) * z_med / fy)
        d_3d = max(0.05, z_high - z_low, 0.35 * min(w_3d, h_3d))
        yaw = float(inst.get("yaw", 0.0))

        objects.append(
            {
                "label": label,
                "depth_m": round(z_med, 2),
                "box_2d": box_2d,
                "box_3d": [
                    round(x_3d, 2),
                    round(y_3d, 2),
                    round(z_med, 2),
                    round(w_3d, 2),
                    round(h_3d, 2),
                    round(d_3d, 2),
                    round(yaw, 3),
                ],
            }
        )

    objects.sort(key=lambda o: o["depth_m"])
    relations = _derive_front_behind_relations(objects)
    return {"objects": objects, "relations": relations}


def _derive_front_behind_relations(
    objects: list[dict[str, Any]],
    min_margin_m: float = 0.15,
) -> list[dict[str, str]]:
    rels: list[dict[str, str]] = []
    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            if float(objects[j]["depth_m"]) - float(objects[i]["depth_m"]) >= min_margin_m:
                rels.append({"front": str(objects[i]["label"]), "behind": str(objects[j]["label"])})
    return rels


def format_sft_example(
    image_path: str,
    objects: list[dict[str, Any]],
    prompt: str | None = None,
    relations: list[dict[str, Any]] | None = None,
    example_id: str | None = None,
) -> dict[str, Any]:
    """Format a relative depth & 3D oriented box example for Halo VLM SFT."""
    cleaned_objs: list[dict[str, Any]] = []
    for obj in objects:
        label = str(obj["label"]).strip()
        depth_m = round(float(obj["depth_m"]), 2)
        item: dict[str, Any] = {"label": label, "depth_m": depth_m}
        if "box_2d" in obj:
            b2 = _validate_box_2d(obj["box_2d"])
            if b2 is None:
                raise ValueError(f"Invalid box_2d in depth_3d: {obj['box_2d']}")
            item["box_2d"] = [_clamp_int_1000(v) for v in b2]
        if "box_3d" in obj:
            b3 = _validate_box_3d(obj["box_3d"])
            if b3 is None:
                raise ValueError(f"Invalid box_3d in depth_3d: {obj['box_3d']}")
            item["box_3d"] = [round(v, 3) for v in b3]
        cleaned_objs.append(item)

    cleaned_objs.sort(key=lambda o: o["depth_m"])
    rels = (
        [{"front": str(r["front"]).strip(), "behind": str(r["behind"]).strip()} for r in relations]
        if relations is not None
        else _derive_front_behind_relations(cleaned_objs)
    )

    ground_truth = {"objects": cleaned_objs, "relations": rels}
    target_json = json.dumps(ground_truth, separators=(",", ":"))
    if prompt is None:
        labels = ", ".join(o["label"] for o in cleaned_objs) if cleaned_objs else "objects"
        prompt = f"Estimate relative depth ordering and 3D oriented bounding boxes for: {labels}."

    if example_id is None:
        digest = hashlib.sha1(f"{image_path}|{prompt}|{target_json}".encode("utf-8")).hexdigest()[:12]
        example_id = f"{TASK_NAME}_{digest}"

    return {
        "id": example_id,
        "task": TASK_NAME,
        "images": [image_path],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": target_json},
        ],
        "ground_truth": ground_truth,
        "ground_truth_json": target_json,
    }


def compute_3d_oriented_iou(box_a: list[float], box_b: list[float]) -> float:
    """Exact 3D oriented IoU for [x, y, z, w, h, d, yaw] (yaw rotates in the x-z ground plane)."""
    xa, ya, za, wa, ha, da, yawa = box_a
    xb, yb, zb, wb, hb, db, yawb = box_b

    # Vertical (y-axis) overlap
    y_min = max(ya - 0.5 * ha, yb - 0.5 * hb)
    y_max = min(ya + 0.5 * ha, yb + 0.5 * hb)
    h_inter = max(0.0, y_max - y_min)
    if h_inter <= 0.0:
        return 0.0

    # Bird's-eye-view (x-z plane) rotated rectangle intersection via OpenCV
    rect_a = ((float(xa), float(za)), (float(wa), float(da)), float(math.degrees(yawa)))
    rect_b = ((float(xb), float(zb)), (float(wb), float(db)), float(math.degrees(yawb)))
    inter_type, pts = cv2.rotatedRectangleIntersection(rect_a, rect_b)
    if inter_type == cv2.INTERSECT_NONE or pts is None or len(pts) < 3:
        return 0.0

    hull = cv2.convexHull(pts.astype(np.float32))
    bev_inter = float(cv2.contourArea(hull))
    if bev_inter <= 0.0:
        return 0.0

    vol_inter = bev_inter * h_inter
    vol_a = wa * ha * da
    vol_b = wb * hb * db
    union = vol_a + vol_b - vol_inter
    return float(max(0.0, min(1.0, vol_inter / union))) if union > 0.0 else 0.0


def _compute_kendall_concordance(pred_depths: list[float], gt_depths: list[float]) -> float:
    """Normalized Kendall rank concordance in [0, 1] (1.0 = perfect order, 0.0 = reversed)."""
    n = len(pred_depths)
    if n <= 1:
        return 1.0
    concordant = 0
    total_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            gt_diff = gt_depths[j] - gt_depths[i]
            if abs(gt_diff) < 1e-6:
                continue
            total_pairs += 1
            pred_diff = pred_depths[j] - pred_depths[i]
            if gt_diff * pred_diff > 0:
                concordant += 1
            elif abs(pred_diff) < 1e-6:
                concordant += 0.5
    if total_pairs == 0:
        return 1.0
    return float(concordant / total_pairs)


def _extract_objects_and_relations(raw: Any) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]]]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)], []
    if isinstance(raw, dict):
        objs = raw.get("objects")
        rels = raw.get("relations", [])
        if isinstance(objs, list):
            return [x for x in objs if isinstance(x, dict)], (rels if isinstance(rels, list) else [])
    return None, []


def score_completion(
    prediction: Any,
    ground_truth: dict[str, Any] | list[dict[str, Any]] | str,
) -> dict[str, float]:
    """Score depth ranking, pairwise front/behind relations, and 3D oriented IoU. Reward in [0, 1]."""
    gt_raw = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    gt_objs, gt_rels = _extract_objects_and_relations(gt_raw)
    if gt_objs is None:
        return {"reward": 0.0, "r_format": 0.0, "r_depth_rank": 0.0, "r_3d_iou": 0.0, "r_relations": 0.0}

    text = _extract_completion_text(prediction)
    parsed, is_strict = _parse_json_any(text)
    pred_objs_raw, pred_rels = _extract_objects_and_relations(parsed)
    if pred_objs_raw is None:
        return {"reward": 0.0, "r_format": 0.0, "r_depth_rank": 0.0, "r_3d_iou": 0.0, "r_relations": 0.0}

    if len(pred_objs_raw) == 0 and len(gt_objs) == 0:
        r_fmt = 1.0 if is_strict else 0.5
        return {
            "reward": float(0.20 * r_fmt + 0.80),
            "r_format": float(r_fmt),
            "r_depth_rank": 1.0,
            "r_3d_iou": 1.0,
            "r_relations": 1.0,
        }

    valid_preds: list[dict[str, Any]] = []
    valid_count = 0
    for item in pred_objs_raw:
        label = item.get("label")
        depth = item.get("depth_m")
        box_3d = _validate_box_3d(item.get("box_3d")) if "box_3d" in item else None
        box_2d_ok = True if "box_2d" not in item else (_validate_box_2d(item.get("box_2d")) is not None)
        has_label = isinstance(label, str) and bool(label.strip())
        has_depth = _is_finite_num(depth) and 0.0 < float(depth) <= 500.0
        if has_label and has_depth and box_2d_ok and ("box_3d" not in item or box_3d is not None):
            valid_count += 1
            valid_preds.append(
                {
                    "label": label.strip(),
                    "depth_m": float(depth),
                    "box_3d": box_3d,
                }
            )

    if not valid_preds:
        return {"reward": 0.0, "r_format": 0.0, "r_depth_rank": 0.0, "r_3d_iou": 0.0, "r_relations": 0.0}

    schema_ratio = valid_count / max(1, len(pred_objs_raw))
    r_format = float(schema_ratio * (1.0 if is_strict else 0.5))

    if not gt_objs:
        return {"reward": float(0.20 * r_format), "r_format": r_format, "r_depth_rank": 0.0, "r_3d_iou": 0.0, "r_relations": 0.0}

    # Build Hungarian similarity matrix combining label match, 3D IoU, and depth proximity
    n_p, n_g = len(valid_preds), len(gt_objs)
    sim = np.zeros((n_p, n_g), dtype=np.float64)
    iou_mat = np.zeros((n_p, n_g), dtype=np.float64)

    for i, po in enumerate(valid_preds):
        for j, go in enumerate(gt_objs):
            lbl_match = 1.0 if po["label"].lower() == str(go.get("label", "")).strip().lower() else 0.0
            gt_b3 = _validate_box_3d(go.get("box_3d")) if "box_3d" in go else None
            iou = compute_3d_oriented_iou(po["box_3d"], gt_b3) if (po["box_3d"] is not None and gt_b3 is not None) else 0.0
            iou_mat[i, j] = iou
            gt_d = float(go.get("depth_m", po["depth_m"]))
            depth_sim = math.exp(-abs(po["depth_m"] - gt_d) / max(1.0, 0.25 * max(gt_d, 1.0)))
            sim[i, j] = 0.50 * iou + 0.35 * lbl_match + 0.15 * depth_sim

    row_ind, col_ind = linear_sum_assignment(-sim)
    denom = float(max(n_p, n_g))

    has_gt_3d = any("box_3d" in g for g in gt_objs)
    r_3d_iou = float(iou_mat[row_ind, col_ind].sum() / denom) if has_gt_3d else 1.0

    matched_pred_depths = [valid_preds[r]["depth_m"] for r in row_ind]
    matched_gt_depths = [float(gt_objs[c]["depth_m"]) for c in col_ind]
    # Scale depth rank by coverage ratio so dropping objects cannot game Kendall tau
    coverage = len(row_ind) / denom
    r_depth_rank = float(_compute_kendall_concordance(matched_pred_depths, matched_gt_depths) * coverage)

    # Pairwise front/behind relations accuracy
    if gt_rels:
        gt_rel_set = {
            (str(r["front"]).strip().lower(), str(r["behind"]).strip().lower())
            for r in gt_rels
            if isinstance(r, dict) and "front" in r and "behind" in r
        }
        if pred_rels:
            pred_rel_set = {
                (str(r["front"]).strip().lower(), str(r["behind"]).strip().lower())
                for r in pred_rels
                if isinstance(r, dict) and "front" in r and "behind" in r
            }
        else:
            # Implicitly derive relations from predicted depth_m ordering if omitted
            derived = _derive_front_behind_relations(sorted(valid_preds, key=lambda o: o["depth_m"]))
            pred_rel_set = {(r["front"].lower(), r["behind"].lower()) for r in derived}

        inter_rels = len(gt_rel_set & pred_rel_set)
        union_rels = len(gt_rel_set | pred_rel_set)
        r_relations = float(inter_rels / union_rels) if union_rels > 0 else 1.0
    else:
        r_relations = 1.0

    reward = 0.15 * r_format + 0.30 * r_depth_rank + 0.40 * r_3d_iou + 0.15 * r_relations
    reward = max(0.0, min(1.0, float(reward)))

    return {
        "reward": reward,
        "r_format": float(r_format),
        "r_depth_rank": float(r_depth_rank),
        "r_3d_iou": float(r_3d_iou),
        "r_relations": float(r_relations),
    }


def run_self_test() -> None:
    """Offline self-test covering depth distillation, 3D oriented IoU, Kendall rank, and edge cases."""
    depth_map = np.full((100, 100), 6.0, dtype=np.float32)
    depth_map[40:80, 10:40] = 2.0  # near chair
    depth_map[20:70, 50:90] = 4.5  # far table
    distilled = distill_from_depth_map(
        instances=[
            {"label": "table", "box_2d": [200, 500, 700, 900], "yaw": 0.2},
            {"label": "chair", "box_2d": [400, 100, 800, 400], "yaw": 0.0},
        ],
        depth_map=depth_map,
    )
    assert distilled["objects"][0]["label"] == "chair"
    assert distilled["objects"][1]["label"] == "table"
    assert distilled["relations"] == [{"front": "chair", "behind": "table"}]

    example = format_sft_example(
        image_path="/tmp/room.png",
        objects=distilled["objects"],
        relations=distilled["relations"],
    )
    assert example["task"] == TASK_NAME
    gt = example["ground_truth"]

    # 1. Exact match
    s_exact = score_completion(example["ground_truth_json"], gt)
    assert abs(s_exact["reward"] - 1.0) < 1e-6, f"Expected 1.0, got {s_exact}"

    # 2. Reversed depth order + swapped relation
    reversed_pred = {
        "objects": [
            {**gt["objects"][0], "depth_m": 5.0},
            {**gt["objects"][1], "depth_m": 1.5},
        ],
        "relations": [{"front": "table", "behind": "chair"}],
    }
    s_rev = score_completion(json.dumps(reversed_pred), gt)
    assert s_rev["r_depth_rank"] == 0.0 and s_rev["r_relations"] == 0.0 and s_rev["reward"] < 0.6, f"Unexpected rev score: {s_rev}"

    # 3. Rotated/shifted 3D box partial IoU
    b1 = [0.0, 0.0, 3.0, 2.0, 1.0, 2.0, 0.0]
    b2 = [0.0, 0.0, 3.0, 2.0, 1.0, 2.0, math.pi / 4.0]
    iou_rot = compute_3d_oriented_iou(b1, b2)
    assert 0.65 < iou_rot < 0.90, f"Unexpected rotated 3D IoU: {iou_rot}"

    # 4. Edge cases: invalid negative dims, out-of-range 2D box, malformed JSON
    bad_dims = json.dumps({"objects": [{"label": "chair", "depth_m": 2.0, "box_3d": [0, 0, 2, -1, 1, 1, 0]}]})
    assert score_completion(bad_dims, gt)["reward"] == 0.0
    for bad in ("", "chair is in front of table", "{broken", "null"):
        assert score_completion(bad, gt)["reward"] == 0.0

    print(
        f"[{TASK_NAME}] self-test passed: exact={s_exact['reward']:.3f}, "
        f"reversed={s_rev['reward']:.3f}, rot_3d_iou={iou_rot:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Relative Depth & 3D Oriented Boxes vision task module")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
