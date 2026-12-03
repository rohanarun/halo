#!/usr/bin/env python3
"""
Open-Vocabulary Instance Tracking across 2-4 keyframes for Gemma 4 token-native [0, 1000] JSON post-training.

Distills consistent track_id + per-frame polygons from SAM 3 video mask propagation,
formats multi-image Halo VLM SFT examples, and scores completions with track-consistent
Hungarian mIoU and explicit ID-switch penalty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

TASK_NAME = "video_tracking"

SYSTEM_PROMPT = (
    "You are an open-vocabulary video instance tracking assistant. "
    "Track all matching object instances consistently across the provided keyframes. "
    "Respond strictly with a JSON list of objects: "
    '[{"frame_idx": int, "track_id": str, "label": str, "polygon": [[y, x], ...]}] '
    "with integer polygon coordinates normalized to [0, 1000] and consistent track_id across frames."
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


def _mask_to_norm_polygon(mask_bool: np.ndarray, max_vertices: int = 24) -> list[list[int]] | None:
    h, w = mask_bool.shape
    contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 9:
        return None
    perim = cv2.arcLength(largest, closed=True)
    eps = 0.005 * perim if perim > 0 else 1.0
    approx = cv2.approxPolyDP(largest, eps, closed=True)
    while len(approx) > max_vertices and eps < 0.15 * max(perim, 1.0):
        eps *= 1.4
        approx = cv2.approxPolyDP(largest, eps, closed=True)
    if len(approx) < 3:
        return None
    poly: list[list[int]] = []
    for pt in approx[:, 0, :]:
        x_px, y_px = float(pt[0]), float(pt[1])
        coord = [_clamp_int_1000(y_px * 1000.0 / h), _clamp_int_1000(x_px * 1000.0 / w)]
        if not poly or poly[-1] != coord:
            poly.append(coord)
    return poly if len(poly) >= 3 else None


def distill_sam3_video_tracks(
    frame_masks: list[dict[str, np.ndarray]],
    track_labels: dict[str, str],
    max_vertices: int = 24,
) -> list[dict[str, Any]]:
    """Distill per-frame SAM 3 propagated masks into consistent [0, 1000] polygon tracks."""
    if not (2 <= len(frame_masks) <= 4):
        raise ValueError(f"Expected 2-4 keyframes for video tracking, got {len(frame_masks)}")
    tracks: list[dict[str, Any]] = []
    for frame_idx, mask_dict in enumerate(frame_masks):
        for track_id in sorted(mask_dict.keys()):
            poly = _mask_to_norm_polygon(mask_dict[track_id].astype(bool), max_vertices=max_vertices)
            if poly is not None:
                tracks.append(
                    {
                        "frame_idx": frame_idx,
                        "track_id": str(track_id),
                        "label": str(track_labels.get(track_id, "object")).strip(),
                        "polygon": poly,
                    }
                )
    return tracks


def format_sft_example(
    frame_paths: list[str],
    tracks: list[dict[str, Any]],
    concept: str | None = None,
    prompt: str | None = None,
    example_id: str | None = None,
) -> dict[str, Any]:
    """Format a 2-4 keyframe open-vocabulary instance tracking example for Halo VLM SFT."""
    if not (2 <= len(frame_paths) <= 4):
        raise ValueError(f"video_tracking expects 2-4 keyframes, got {len(frame_paths)}")

    cleaned: list[dict[str, Any]] = []
    for item in tracks:
        fidx = int(item["frame_idx"])
        if not (0 <= fidx < len(frame_paths)):
            raise ValueError(f"frame_idx {fidx} out of range for {len(frame_paths)} keyframes")
        tid = str(item["track_id"]).strip()
        lbl = str(item["label"]).strip()
        poly = _validate_polygon(item["polygon"])
        if poly is None:
            raise ValueError(f"Invalid polygon in track {tid} frame {fidx}")
        cleaned.append(
            {
                "frame_idx": fidx,
                "track_id": tid,
                "label": lbl,
                "polygon": [[_clamp_int_1000(y), _clamp_int_1000(x)] for y, x in poly],
            }
        )

    cleaned.sort(key=lambda r: (r["frame_idx"], r["track_id"]))
    target_json = json.dumps(cleaned, separators=(",", ":"))
    if prompt is None:
        target_desc = concept or (", ".join(sorted({r["label"] for r in cleaned})) or "objects")
        prompt = f"Track all instances of {target_desc} across the {len(frame_paths)} keyframes."

    if example_id is None:
        digest = hashlib.sha1(f"{'|'.join(frame_paths)}|{prompt}|{target_json}".encode("utf-8")).hexdigest()[:12]
        example_id = f"{TASK_NAME}_{digest}"

    return {
        "id": example_id,
        "task": TASK_NAME,
        "images": list(frame_paths),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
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
    """Score video tracking with track-consistent Hungarian mIoU & ID-switch penalty. Reward in [0, 1]."""
    gt_raw = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    if not isinstance(gt_raw, list):
        return {"reward": 0.0, "r_format": 0.0, "r_miou": 0.0, "r_id_consistency": 0.0, "id_switches": 0.0}

    gt_items: list[dict[str, Any]] = []
    for item in gt_raw:
        if isinstance(item, dict) and isinstance(item.get("frame_idx"), int):
            poly = _validate_polygon(item.get("polygon"))
            if poly is not None:
                gt_items.append(
                    {
                        "frame_idx": int(item["frame_idx"]),
                        "track_id": str(item.get("track_id", "")),
                        "label": str(item.get("label", "")).strip(),
                        "polygon": poly,
                    }
                )

    text = _extract_completion_text(prediction)
    raw_items, is_strict = _parse_json_list(text)
    if raw_items is None:
        return {"reward": 0.0, "r_format": 0.0, "r_miou": 0.0, "r_id_consistency": 0.0, "id_switches": 0.0}

    if len(raw_items) == 0:
        r_fmt = 1.0 if is_strict else 0.5
        if len(gt_items) == 0:
            return {
                "reward": float(0.15 * r_fmt + 0.85),
                "r_format": float(r_fmt),
                "r_miou": 1.0,
                "r_id_consistency": 1.0,
                "id_switches": 0.0,
            }
        return {"reward": float(0.15 * r_fmt), "r_format": float(r_fmt), "r_miou": 0.0, "r_id_consistency": 0.0, "id_switches": 0.0}

    pred_items: list[dict[str, Any]] = []
    valid_schema_count = 0
    for item in raw_items[:128]:
        if not isinstance(item, dict):
            continue
        fidx = item.get("frame_idx")
        tid = item.get("track_id")
        lbl = item.get("label")
        poly = _validate_polygon(item.get("polygon"))
        fidx_ok = isinstance(fidx, int) and not isinstance(fidx, bool) and 0 <= fidx < 16
        tid_ok = isinstance(tid, (str, int)) and not isinstance(tid, bool) and bool(str(tid).strip())
        lbl_ok = isinstance(lbl, str) and bool(lbl.strip())
        if fidx_ok and tid_ok and poly is not None:
            pred_items.append(
                {
                    "frame_idx": int(fidx),
                    "track_id": str(tid).strip(),
                    "label": lbl.strip() if isinstance(lbl, str) else "",
                    "polygon": poly,
                }
            )
            if lbl_ok:
                valid_schema_count += 1

    if not pred_items:
        return {"reward": 0.0, "r_format": 0.0, "r_miou": 0.0, "r_id_consistency": 0.0, "id_switches": 0.0}

    r_format = float((valid_schema_count / len(raw_items)) * (1.0 if is_strict else 0.5))
    if not gt_items:
        return {"reward": float(0.15 * r_format), "r_format": r_format, "r_miou": 0.0, "r_id_consistency": 0.0, "id_switches": 0.0}

    # Group by frame_idx and compute per-frame Hungarian mask IoU + track matching
    gt_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pred_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in gt_items:
        gt_by_frame[g["frame_idx"]].append(g)
    for p in pred_items:
        pred_by_frame[p["frame_idx"]].append(p)

    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))
    frame_mious: list[float] = []
    # Map gt_track_id -> list of (frame_idx, matched_pred_track_id)
    gt_track_history: dict[str, list[tuple[int, str]]] = defaultdict(list)
    # Track-level IoU accumulation for global track-consistent Hungarian assignment
    gt_track_ids = sorted({g["track_id"] for g in gt_items})
    pred_track_ids = sorted({p["track_id"] for p in pred_items})
    gt_tid_to_idx = {tid: idx for idx, tid in enumerate(gt_track_ids)}
    pred_tid_to_idx = {tid: idx for idx, tid in enumerate(pred_track_ids)}
    track_iou_sum = np.zeros((len(pred_track_ids), len(gt_track_ids)), dtype=np.float64)
    track_pair_frames = np.zeros((len(pred_track_ids), len(gt_track_ids)), dtype=np.float64)

    for fidx in all_frames:
        gts = gt_by_frame.get(fidx, [])
        preds = pred_by_frame.get(fidx, [])
        if not gts and not preds:
            continue
        if not gts or not preds:
            frame_mious.append(0.0)
            continue

        pred_masks = np.stack([_rasterize_polygon(p["polygon"], grid_size) for p in preds], axis=0)
        gt_masks = np.stack([_rasterize_polygon(g["polygon"], grid_size) for g in gts], axis=0)

        inter = np.logical_and(pred_masks[:, None, :, :], gt_masks[None, :, :, :]).sum(axis=(2, 3))
        union = pred_masks.sum(axis=(1, 2))[:, None] + gt_masks.sum(axis=(1, 2))[None, :] - inter
        iou_mat = np.divide(inter, union, out=np.zeros((len(preds), len(gts)), dtype=np.float64), where=union > 0)

        for i, p in enumerate(preds):
            for j, g in enumerate(gts):
                track_iou_sum[pred_tid_to_idx[p["track_id"]], gt_tid_to_idx[g["track_id"]]] += iou_mat[i, j]
                track_pair_frames[pred_tid_to_idx[p["track_id"]], gt_tid_to_idx[g["track_id"]]] += 1.0

        row_ind, col_ind = linear_sum_assignment(-iou_mat)
        frame_mious.append(float(iou_mat[row_ind, col_ind].sum() / max(len(preds), len(gts))))

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] > 0.10:
                gt_track_history[gts[c]["track_id"]].append((fidx, preds[r]["track_id"]))

    # Track-consistent global Hungarian mIoU
    avg_track_iou = np.divide(
        track_iou_sum,
        track_pair_frames,
        out=np.zeros_like(track_iou_sum),
        where=track_pair_frames > 0,
    )
    t_row, t_col = linear_sum_assignment(-avg_track_iou)
    track_consistent_miou = float(
        avg_track_iou[t_row, t_col].sum() / max(len(pred_track_ids), len(gt_track_ids))
    )
    per_frame_miou = float(np.mean(frame_mious)) if frame_mious else 0.0
    r_miou = 0.5 * per_frame_miou + 0.5 * track_consistent_miou

    # Count ID switches across consecutive matched keyframes per GT track
    id_switches = 0
    total_transitions = 0
    for gt_tid, history in gt_track_history.items():
        history.sort(key=lambda x: x[0])
        for k in range(1, len(history)):
            total_transitions += 1
            if history[k][1] != history[k - 1][1]:
                id_switches += 1

    switch_penalty = math.exp(-0.7 * id_switches)
    transition_consistency = (
        1.0 - (id_switches / float(total_transitions)) if total_transitions > 0 else 1.0
    )
    r_id_consistency = float(0.5 * switch_penalty + 0.5 * transition_consistency)

    reward = 0.15 * r_format + 0.55 * r_miou + 0.30 * r_id_consistency
    reward = max(0.0, min(1.0, float(reward)))

    return {
        "reward": reward,
        "r_format": float(r_format),
        "r_miou": float(r_miou),
        "r_id_consistency": float(r_id_consistency),
        "id_switches": float(id_switches),
    }


def run_self_test() -> None:
    """Offline self-test covering SAM 3 mask distillation, track-consistent mIoU, ID-switch penalty, and edge cases."""
    # Build 3 synthetic keyframes with 2 moving objects
    frame_masks: list[dict[str, np.ndarray]] = []
    for f in range(3):
        m1 = np.zeros((100, 100), dtype=bool)
        m2 = np.zeros((100, 100), dtype=bool)
        m1[20:45, 10 + f * 10 : 35 + f * 10] = True
        m2[55:80, 60 - f * 10 : 85 - f * 10] = True
        frame_masks.append({"obj_1": m1, "obj_2": m2})

    tracks = distill_sam3_video_tracks(
        frame_masks=frame_masks,
        track_labels={"obj_1": "red car", "obj_2": "cyclist"},
    )
    assert len(tracks) == 6, f"Expected 6 track entries across 3 frames, got {len(tracks)}"

    example = format_sft_example(
        frame_paths=["/tmp/f0.png", "/tmp/f1.png", "/tmp/f2.png"],
        tracks=tracks,
        concept="red car and cyclist",
    )
    assert example["task"] == TASK_NAME
    assert len(example["images"]) == 3
    gt = example["ground_truth"]

    # 1. Exact match
    s_exact = score_completion(example["ground_truth_json"], gt)
    assert abs(s_exact["reward"] - 1.0) < 1e-6 and s_exact["id_switches"] == 0.0, f"Expected 1.0, got {s_exact}"

    # 2. ID switch on frame 1 & 2 (exact masks, but swapped track_ids!)
    swapped = json.loads(example["ground_truth_json"])
    for item in swapped:
        if item["frame_idx"] >= 1:
            item["track_id"] = "obj_2" if item["track_id"] == "obj_1" else "obj_1"
    s_swap = score_completion(json.dumps(swapped), gt)
    assert s_swap["id_switches"] == 2.0, f"Expected 2 ID switches, got {s_swap}"
    assert s_swap["r_id_consistency"] < 0.5 and s_swap["reward"] < 0.75, f"ID switch not penalized enough: {s_swap}"

    # 3. Empty video negative match
    s_empty = score_completion("[]", [])
    assert abs(s_empty["reward"] - 1.0) < 1e-6, f"Expected 1.0 for empty match, got {s_empty}"

    # 4. Edge cases: out-of-range polygon, malformed JSON
    bad_oor = json.dumps([{"frame_idx": 0, "track_id": "1", "label": "car", "polygon": [[-5, 10], [50, 50], [100, 10]]}])
    assert score_completion(bad_oor, gt)["reward"] == 0.0
    for bad in ("", "Car moves right", "{not a list}"):
        assert score_completion(bad, gt)["reward"] == 0.0

    print(
        f"[{TASK_NAME}] self-test passed: exact={s_exact['reward']:.3f}, "
        f"id_swap={s_swap['reward']:.3f} (switches={int(s_swap['id_switches'])})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-Vocabulary Video Instance Tracking vision task module")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
