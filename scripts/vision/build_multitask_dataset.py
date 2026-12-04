#!/usr/bin/env python3
"""
Unified Multi-Task Vision Dataset Builder for Gemma 4 Token-Native [0, 1000] JSON Post-Training.

Generates Halo VLM SFT datasets (`train.jsonl`, `val.jsonl`, plus rendered images) covering all
8 vision tasks in `scripts/vision/`:
  1. referring_seg    - Synthesized relational/spatial/functional prompts over SAM 3 instances
  2. pointing_count   - Reading-order centroid points + exact counts from SAM 3 instances
  3. pose_keypoints   - Real OpenImages V7 person images distilled with Keypoint R-CNN (score>=0.75)
  4. depth_3d         - Real OpenImages V7 images distilled with Depth-Anything-V2-Small-hf
  5. gui_grounding    - Realistic PIL-rendered desktop/web/mobile UIs with exact box_2d + point
  6. doc_ocr_diagram  - Realistic PIL-rendered invoices/reports/charts/diagrams with polygons + text
  7. video_tracking   - 3-frame keyframe sequences (`images: [f0, f1, f2]`) with consistent track_ids
  8. open_vocab_seg   - Replay from `sam3_seg_train.jsonl` / `sam3_seg_val.jsonl`

All output rows conform strictly to Halo's VLM SFT contract:
  - `images`: list[str] of existing image paths (1 image, or 3 images for `video_tracking`)
  - `messages`: [{"role": "system", "content": str}, {"role": "user", "content": str},
                 {"role": "assistant", "content": str}] (NO `<image>` placeholder tokens in text)
  - `ground_truth_json`: canonical JSON string matching `messages[2]["content"]`
  - Uniform Arrow-compatible top-level schema across all 8 tasks.

Supports `--self-test` completely offline (zero GPU, synthetic fallback for pose/depth) and
optional `--hf-repo-id` upload.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure repo root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vision import (  # noqa: E402
    depth_3d,
    doc_ocr_diagram,
    gui_grounding,
    pointing_count,
    pose_keypoints,
    referring_seg,
    unified_multitask,
    video_tracking,
)

ALL_TASKS: tuple[str, ...] = (
    "referring_seg",
    "pointing_count",
    "pose_keypoints",
    "depth_3d",
    "gui_grounding",
    "doc_ocr_diagram",
    "video_tracking",
    "open_vocab_seg",
)

PERSON_CONCEPTS: frozenset[str] = frozenset(
    {
        "person",
        "man",
        "woman",
        "boy",
        "girl",
        "human body",
        "human face",
        "human head",
        "human arm",
        "human leg",
        "human hand",
        "clothing",
        "footwear",
        "jacket",
        "dress",
        "suit",
        "jeans",
        "trousers",
        "shorts",
        "shirt",
        "coat",
        "hat",
        "helmet",
        "sports uniform",
        "player",
        "pedestrian",
        "cyclist",
        "skateboarder",
        "surfer",
        "skier",
        "runner",
    }
)


# ---------------------------------------------------------------------------
# Font & PIL Utilities
# ---------------------------------------------------------------------------

_FONT_CACHE: dict[tuple[int, bool, bool], ImageFont.ImageFont] = {}


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    key = (size, bold, mono)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    if mono:
        candidates = [
            ("/System/Library/Fonts/SFNSMono.ttf", 0),
            ("/System/Library/Fonts/Menlo.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
        ]
    elif bold:
        candidates = [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("/System/Library/Fonts/SFNS.ttf", 0),
            ("/System/Library/Fonts/Helvetica.ttc", 1),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
        ]
    else:
        candidates = [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/System/Library/Fonts/SFNS.ttf", 0),
            ("/System/Library/Fonts/Helvetica.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
        ]

    font: ImageFont.ImageFont | None = None
    for path, idx in candidates:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size=size, index=idx)
                break
            except Exception:
                try:
                    font = ImageFont.truetype(path, size=size)
                    break
                except Exception:
                    pass
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _clamp_int_1000(val: float) -> int:
    return max(0, min(1000, int(round(val))))


# ---------------------------------------------------------------------------
# Canonical Halo VLM SFT Row Normalization & Path Resolution
# ---------------------------------------------------------------------------


def _canonicalize_row(
    record: dict[str, Any],
    *,
    split: str,
    unique_id: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Convert any task module's `format_sft_example()` output into a strictly Arrow-uniform
    Halo VLM SFT row with role/content strings and NO `<image>` placeholders.
    """
    task = unified_multitask.resolve_task_name(str(record["task"]))
    raw_images = record.get("images")
    if isinstance(raw_images, str):
        images = [raw_images]
    elif isinstance(raw_images, list):
        images = [str(p) for p in raw_images]
    else:
        raise ValueError(f"Row missing valid 'images' list: {record.get('id')}")
    if not images:
        raise ValueError(f"Row has empty 'images' list: {record.get('id')}")

    messages_in = record.get("messages")
    if not isinstance(messages_in, list) or len(messages_in) != 3:
        raise ValueError(f"Expected 3-turn [system, user, assistant] messages, got {messages_in!r}")

    messages: list[dict[str, str]] = []
    for msg in messages_in:
        role = str(msg["role"])
        content = msg["content"]
        if not isinstance(content, str):
            raise ValueError(f"Halo VLM SFT message content must be str, got {type(content)}")
        if "<image>" in content:
            content = content.replace("<image>", "").strip()
        messages.append({"role": role, "content": content})

    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise ValueError(f"Unexpected message roles: {[m['role'] for m in messages]}")

    gt_json = record.get("ground_truth_json")
    if not isinstance(gt_json, str):
        gt_json = json.dumps(record.get("ground_truth", []), separators=(",", ":"))

    if messages[2]["content"] != gt_json:
        messages[2]["content"] = gt_json

    meta: dict[str, Any] = {}
    for k in ("image_id", "concept", "label", "prompt_type", "is_negative", "width", "height"):
        if k in record and record[k] is not None:
            meta[k] = record[k]
    if isinstance(record.get("meta"), dict):
        meta.update(record["meta"])
    if extra_meta:
        meta.update(extra_meta)

    row_id = unique_id or str(record.get("id") or f"{task}_{split}")
    return {
        "id": row_id,
        "task": task,
        "split": split,
        "images": images,
        "messages": messages,
        "ground_truth_json": gt_json,
        "meta_json": json.dumps(meta, separators=(",", ":"), sort_keys=True),
    }


def _resolve_image_path(
    raw_path: str,
    *,
    openimages_dir: Path | None,
    split: str,
    image_id: str | None = None,
) -> str | None:
    """Resolve Modal volume or relative paths to an actually-existing local image path."""
    p = Path(raw_path)
    if p.exists():
        return str(p)

    if openimages_dir is not None:
        # Remap `/__modal/volumes/<id>/data/openimages/images/...` -> `<openimages_dir>/...`
        marker = "/data/openimages/images/"
        if marker in raw_path:
            rel = raw_path.split(marker, 1)[1]
            cand = openimages_dir / rel
            if cand.exists():
                return str(cand)

        stem = image_id or p.stem
        for sub in (split, "train", "val", ""):
            for ext in (p.suffix or ".jpg", ".jpg", ".jpeg", ".png"):
                cand = (openimages_dir / sub / f"{stem}{ext}") if sub else (openimages_dir / f"{stem}{ext}")
                if cand.exists():
                    return str(cand)

    return None


def _load_sam3_rows(
    jsonl_path: Path | None,
    *,
    openimages_dir: Path | None,
    split: str,
) -> list[dict[str, Any]]:
    """Load SAM 3 JSONL records and resolve image paths to existing files."""
    if jsonl_path is None or not jsonl_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            raw_img = row.get("image_path") or (row.get("images") or [""])[0]
            resolved = _resolve_image_path(
                str(raw_img),
                openimages_dir=openimages_dir,
                split=split,
                image_id=row.get("image_id"),
            )
            if resolved is None:
                continue
            row["image_path"] = resolved
            row["images"] = [resolved]
            rows.append(row)
    return rows


def _group_sam3_by_image(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate all SAM 3 positive instances and negative concepts per unique image_id."""
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        img_id = str(row.get("image_id") or Path(row["image_path"]).stem)
        entry = grouped.setdefault(
            img_id,
            {
                "image_id": img_id,
                "image_path": row["image_path"],
                "width": row.get("width"),
                "height": row.get("height"),
                "instances": [],
                "neg_concepts": [],
            },
        )
        gt = row.get("ground_truth", [])
        if row.get("is_negative") or not gt:
            concept = str(row.get("concept", "")).strip()
            if concept and concept not in entry["neg_concepts"]:
                entry["neg_concepts"].append(concept)
        else:
            for inst in gt:
                if isinstance(inst, dict) and "box_2d" in inst and "polygon" in inst:
                    entry["instances"].append(inst)
    return grouped


# ---------------------------------------------------------------------------
# Task 1: Referring & Reasoning Segmentation (from SAM 3)
# ---------------------------------------------------------------------------


def _spatial_zone_description(box_2d: list[int | float]) -> str:
    ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
    cy = 0.5 * (ymin + ymax)
    cx = 0.5 * (xmin + xmax)
    v_pos = "upper" if cy < 360 else ("lower" if cy > 640 else "middle")
    h_pos = "left" if cx < 360 else ("right" if cx > 640 else "center")
    if v_pos == "middle" and h_pos == "center":
        return "near the center of the image"
    if v_pos == "middle":
        return f"on the {h_pos} side"
    if h_pos == "center":
        return f"in the {v_pos} center"
    return f"in the {v_pos} {h_pos}"


def build_referring_seg_split(
    sam3_rows: list[dict[str, Any]],
    *,
    split: str,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build referring_seg split using `referring_seg.synthesize_referring_prompts()`."""
    rng = random.Random(seed)
    grouped = _group_sam3_by_image(sam3_rows)
    img_ids = sorted(grouped.keys())
    rng.shuffle(img_ids)

    pos_target = max(1, int(round(target_count * 0.90))) if target_count > 2 else target_count
    neg_target = max(0, target_count - pos_target)

    primary_candidates: list[dict[str, Any]] = []
    fallback_candidates: list[dict[str, Any]] = []
    neg_candidates: list[dict[str, Any]] = []

    for img_id in img_ids:
        entry = grouped[img_id]
        instances = entry["instances"]
        if instances:
            synth = referring_seg.synthesize_referring_prompts(instances, max_prompts=6)
            for p_idx, item in enumerate(synth):
                rec = referring_seg.format_sft_example(
                    image_path=entry["image_path"],
                    prompt=item["prompt"],
                    instances=item["target_instances"],
                    image_id=img_id,
                    width=entry.get("width"),
                    height=entry.get("height"),
                    prompt_type=item["prompt_type"],
                )
                primary_candidates.append(
                    _canonicalize_row(
                        rec,
                        split=split,
                        unique_id=f"{img_id}__referring_seg_{split}_p{p_idx}",
                    )
                )

            # Fallback spatial-zone referring prompt if needed for single-instance images
            if not synth:
                inst = instances[0]
                zone = _spatial_zone_description(inst["box_2d"])
                prompt = f"the {inst['label']} {zone}"
                rec = referring_seg.format_sft_example(
                    image_path=entry["image_path"],
                    prompt=prompt,
                    instances=[inst],
                    image_id=img_id,
                    width=entry.get("width"),
                    height=entry.get("height"),
                    prompt_type="spatial_zone",
                )
                fallback_candidates.append(
                    _canonicalize_row(
                        rec,
                        split=split,
                        unique_id=f"{img_id}__referring_seg_{split}_z0",
                    )
                )

        if entry["neg_concepts"]:
            neg_c = rng.choice(entry["neg_concepts"])
            neg_prompt = rng.choice(
                [
                    f"the {neg_c} in the foreground",
                    f"the leftmost {neg_c}",
                    f"the largest {neg_c} in the scene",
                ]
            )
            rec = referring_seg.format_sft_example(
                image_path=entry["image_path"],
                prompt=neg_prompt,
                instances=[],
                image_id=img_id,
                width=entry.get("width"),
                height=entry.get("height"),
                prompt_type="negative",
            )
            neg_candidates.append(
                _canonicalize_row(
                    rec,
                    split=split,
                    unique_id=f"{img_id}__referring_seg_{split}_neg",
                )
            )

    rng.shuffle(primary_candidates)
    rng.shuffle(fallback_candidates)
    rng.shuffle(neg_candidates)

    chosen_pos = primary_candidates[:pos_target]
    if len(chosen_pos) < pos_target:
        chosen_pos.extend(fallback_candidates[: pos_target - len(chosen_pos)])
    chosen_neg = neg_candidates[:neg_target]

    out = chosen_pos + chosen_neg
    rng.shuffle(out)
    return out[:target_count]


# ---------------------------------------------------------------------------
# Task 2: Pointing & Object Counting (from SAM 3)
# ---------------------------------------------------------------------------


def build_pointing_count_split(
    sam3_rows: list[dict[str, Any]],
    *,
    split: str,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build pointing_count split using `pointing_count.points_from_instances()`."""
    rng = random.Random(seed)
    multi_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []

    for row in sam3_rows:
        gt = row.get("ground_truth", [])
        if row.get("is_negative") or not gt:
            neg_rows.append(row)
        elif len(gt) >= 2:
            multi_rows.append(row)
        else:
            single_rows.append(row)

    rng.shuffle(multi_rows)
    rng.shuffle(single_rows)
    rng.shuffle(neg_rows)

    neg_target = max(1, int(round(target_count * 0.12))) if target_count >= 8 else 0
    pos_target = target_count - neg_target

    # Prioritize multi-instance counting scenes, then fill with single-instance scenes
    chosen_pos_raw = multi_rows[:pos_target]
    if len(chosen_pos_raw) < pos_target:
        chosen_pos_raw.extend(single_rows[: pos_target - len(chosen_pos_raw)])
    chosen_neg_raw = neg_rows[:neg_target]

    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(chosen_pos_raw + chosen_neg_raw):
        concept = str(row.get("concept", "object")).strip() or "object"
        gt = row.get("ground_truth", []) if not row.get("is_negative") else []
        pts = pointing_count.points_from_instances(gt)
        img_id = str(row.get("image_id") or Path(row["image_path"]).stem)
        rec = pointing_count.format_sft_example(
            image_path=row["image_path"],
            label=concept,
            points=pts,
            image_id=img_id,
            width=row.get("width"),
            height=row.get("height"),
        )
        uid = f"{img_id}__{concept.replace(' ', '_')}__{split}_pt{idx}"
        while uid in seen_ids:
            uid += "_x"
        seen_ids.add(uid)
        out.append(_canonicalize_row(rec, split=split, unique_id=uid))

    rng.shuffle(out)
    return out[:target_count]


# ---------------------------------------------------------------------------
# Task 3: Pose & Keypoints (Keypoint R-CNN on real OpenImages, synthetic fallback in self-test)
# ---------------------------------------------------------------------------


def _render_synthetic_pose_image(
    out_path: Path,
    rng: random.Random,
    *,
    split: str,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Offline synthetic fallback renderer for `--self-test` mode."""
    w, h = 640, 480
    bg = (232, 238, 245) if split == "train" else (244, 238, 228)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    # Simple floor horizon
    draw.rectangle([0, int(h * 0.72), w, h], fill=(195, 200, 208) if split == "train" else (210, 202, 190))

    n_people = rng.randint(1, 2)
    instances: list[dict[str, Any]] = []
    slots = [int(w * 0.30), int(w * 0.70)] if n_people == 2 else [int(w * rng.uniform(0.35, 0.65))]
    colors = [(40, 95, 175), (185, 65, 65)] if split == "train" else [(35, 135, 105), (135, 75, 165)]

    for p_idx, cx in enumerate(slots):
        scale = rng.uniform(0.85, 1.10)
        head_y = int(rng.uniform(95, 135))
        head_r = int(20 * scale)
        shoulder_y = head_y + int(38 * scale)
        hip_y = shoulder_y + int(90 * scale)
        knee_y = hip_y + int(75 * scale)
        ankle_y = min(h - 22, knee_y + int(75 * scale))
        sw = int(34 * scale)
        hw = int(22 * scale)
        arm_raise_l = int(rng.uniform(-25, 35) * scale)
        arm_raise_r = int(rng.uniform(-25, 35) * scale)

        kps_px: dict[str, list[float]] = {
            "nose": [head_y, cx],
            "left_eye": [head_y - 5, cx - 7],
            "right_eye": [head_y - 5, cx + 7],
            "left_ear": [head_y - 2, cx - head_r + 2],
            "right_ear": [head_y - 2, cx + head_r - 2],
            "left_shoulder": [shoulder_y, cx - sw],
            "right_shoulder": [shoulder_y, cx + sw],
            "left_elbow": [shoulder_y + 38 + arm_raise_l // 2, cx - sw - 22],
            "right_elbow": [shoulder_y + 38 + arm_raise_r // 2, cx + sw + 22],
            "left_wrist": [shoulder_y + 72 + arm_raise_l, cx - sw - 34],
            "right_wrist": [shoulder_y + 72 + arm_raise_r, cx + sw + 34],
            "left_hip": [hip_y, cx - hw],
            "right_hip": [hip_y, cx + hw],
            "left_knee": [knee_y, cx - hw - 6],
            "right_knee": [knee_y, cx + hw + 6],
            "left_ankle": [ankle_y, cx - hw - 10],
            "right_ankle": [ankle_y, cx + hw + 10],
        }

        col = colors[p_idx % len(colors)]
        # Draw body segments
        draw.ellipse([cx - head_r, head_y - head_r, cx + head_r, head_y + head_r], fill=(235, 198, 168), outline=(70, 55, 45), width=2)
        draw.polygon(
            [
                (kps_px["left_shoulder"][1], kps_px["left_shoulder"][0]),
                (kps_px["right_shoulder"][1], kps_px["right_shoulder"][0]),
                (kps_px["right_hip"][1], kps_px["right_hip"][0]),
                (kps_px["left_hip"][1], kps_px["left_hip"][0]),
            ],
            fill=col,
        )
        limbs = [
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
            ("left_hip", "left_knee"),
            ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"),
            ("right_knee", "right_ankle"),
        ]
        for a, b in limbs:
            draw.line(
                [(kps_px[a][1], kps_px[a][0]), (kps_px[b][1], kps_px[b][0])],
                fill=(45, 50, 62),
                width=8,
            )

        ys = [pt[0] for pt in kps_px.values()]
        xs = [pt[1] for pt in kps_px.values()]
        box_yxyx = [
            max(0, min(ys) - head_r - 4),
            max(0, min(xs) - 14),
            min(h - 1, max(ys) + 12),
            min(w - 1, max(xs) + 14),
        ]
        instances.append({"label": "person", "box_2d": box_yxyx, "keypoints": kps_px})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=92)
    return w, h, instances


def build_pose_keypoints_split(
    sam3_rows: list[dict[str, Any]],
    *,
    openimages_dir: Path | None,
    images_out_dir: Path,
    split: str,
    target_count: int,
    seed: int,
    score_threshold: float = 0.75,
    batch_size: int = 8,
    offline_synthetic: bool = False,
    exclude_image_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build pose_keypoints split via Keypoint R-CNN on real OpenImages person images."""
    rng = random.Random(seed)
    exclude_ids = exclude_image_ids or set()

    if offline_synthetic:
        out: list[dict[str, Any]] = []
        for idx in range(target_count):
            img_path = images_out_dir / "pose_keypoints" / split / f"pose_{split}_{idx:04d}.jpg"
            w, h, insts = _render_synthetic_pose_image(img_path, rng, split=split)
            rec = pose_keypoints.format_sft_example(
                image_path=str(img_path),
                instances=insts,
                label="person",
                keypoint_names=pose_keypoints.COCO_BODY_KEYPOINTS,
                image_id=f"pose_{split}_{idx:04d}",
                width=w,
                height=h,
                coords_in_pixels=True,
            )
            out.append(_canonicalize_row(rec, split=split, unique_id=f"pose_keypoints_{split}_{idx:04d}"))
        return out

    # Collect candidate person images from SAM 3 first, then other SAM 3 images, then openimages_dir
    person_paths: list[tuple[str, str]] = []
    other_paths: list[tuple[str, str]] = []
    seen_ids: set[str] = set(exclude_ids)

    for row in sam3_rows:
        img_id = str(row.get("image_id") or Path(row["image_path"]).stem)
        if img_id in seen_ids:
            continue
        concept = str(row.get("concept", "")).strip().lower()
        is_neg = bool(row.get("is_negative")) or not row.get("ground_truth")
        if not is_neg and (concept in PERSON_CONCEPTS or "person" in concept or "human" in concept):
            seen_ids.add(img_id)
            person_paths.append((img_id, row["image_path"]))

    for row in sam3_rows:
        img_id = str(row.get("image_id") or Path(row["image_path"]).stem)
        if img_id in seen_ids:
            continue
        seen_ids.add(img_id)
        other_paths.append((img_id, row["image_path"]))

    if openimages_dir is not None and openimages_dir.exists():
        split_dir = openimages_dir / split
        scan_dir = split_dir if split_dir.exists() else openimages_dir
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for p in sorted(scan_dir.glob(ext)):
                img_id = p.stem
                if img_id not in seen_ids:
                    seen_ids.add(img_id)
                    other_paths.append((img_id, str(p)))

    rng.shuffle(person_paths)
    rng.shuffle(other_paths)
    candidate_pool = person_paths + other_paths

    if not candidate_pool:
        print(f"[pose_keypoints/{split}] No real OpenImages found; falling back to synthetic.")
        return build_pose_keypoints_split(
            sam3_rows=[],
            openimages_dir=None,
            images_out_dir=images_out_dir,
            split=split,
            target_count=target_count,
            seed=seed,
            offline_synthetic=True,
        )

    import torch
    import torchvision
    from torchvision.transforms import functional as tvf

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"[pose_keypoints/{split}] Loading keypointrcnn_resnet50_fpn on {device} (pool={len(candidate_pool)})...")
    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").to(device)
    model.eval()

    pos_target = max(1, int(round(target_count * 0.92))) if target_count >= 8 else target_count
    neg_target = target_count - pos_target

    pos_records: list[dict[str, Any]] = []
    neg_records: list[dict[str, Any]] = []

    for start in range(0, len(candidate_pool), batch_size):
        if len(pos_records) >= pos_target and len(neg_records) >= neg_target:
            break
        batch_meta = candidate_pool[start : start + batch_size]
        tensors: list[torch.Tensor] = []
        valid_meta: list[tuple[str, str, int, int]] = []
        for img_id, img_path in batch_meta:
            try:
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    tensors.append(tvf.to_tensor(rgb).to(device))
                    valid_meta.append((img_id, img_path, w, h))
            except Exception:
                continue
        if not tensors:
            continue

        with torch.inference_mode():
            outputs = model(tensors)

        for (img_id, img_path, w, h), out_dict in zip(valid_meta, outputs):
            boxes = out_dict["boxes"].detach().cpu().numpy()
            scores = out_dict["scores"].detach().cpu().numpy()
            kps = out_dict["keypoints"].detach().cpu().numpy()  # (N, 17, 3) [x, y, vis]
            kp_scores = (
                out_dict["keypoints_scores"].detach().cpu().numpy()
                if "keypoints_scores" in out_dict
                else None
            )

            # Check if completely person-free for negative examples
            max_score = float(scores.max()) if len(scores) > 0 else 0.0
            if max_score < 0.45 and len(neg_records) < neg_target:
                rec = pose_keypoints.format_sft_example(
                    image_path=img_path,
                    instances=[],
                    label="person",
                    keypoint_names=pose_keypoints.COCO_BODY_KEYPOINTS,
                    image_id=img_id,
                    width=w,
                    height=h,
                )
                neg_records.append(
                    _canonicalize_row(rec, split=split, unique_id=f"{img_id}__pose_keypoints_{split}_neg")
                )
                continue

            if len(pos_records) >= pos_target:
                continue

            order = np.argsort(-scores)
            instances: list[dict[str, Any]] = []
            for idx in order:
                if float(scores[idx]) < score_threshold:
                    break
                x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
                if (x2 - x1) < 16 or (y2 - y1) < 24:
                    continue
                kp_dict: dict[str, list[float]] = {}
                for k_i, k_name in enumerate(pose_keypoints.COCO_BODY_KEYPOINTS):
                    kx, ky, kv = float(kps[idx, k_i, 0]), float(kps[idx, k_i, 1]), float(kps[idx, k_i, 2])
                    if kv <= 0.0:
                        continue
                    if not (0.0 <= kx <= float(w) and 0.0 <= ky <= float(h)):
                        continue
                    if kp_scores is not None and float(kp_scores[idx, k_i]) < -2.0:
                        continue
                    kp_dict[k_name] = [ky, kx]
                if len(kp_dict) < 5:
                    continue
                instances.append(
                    {
                        "label": "person",
                        "box_2d": [y1, x1, y2, x2],
                        "keypoints": kp_dict,
                    }
                )
                if len(instances) >= 6:
                    break

            if instances:
                rec = pose_keypoints.format_sft_example(
                    image_path=img_path,
                    instances=instances,
                    label="person",
                    keypoint_names=pose_keypoints.COCO_BODY_KEYPOINTS,
                    image_id=img_id,
                    width=w,
                    height=h,
                    coords_in_pixels=True,
                )
                pos_records.append(
                    _canonicalize_row(rec, split=split, unique_id=f"{img_id}__pose_keypoints_{split}")
                )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    combined = pos_records[:pos_target] + neg_records[:neg_target]
    rng.shuffle(combined)
    print(f"[pose_keypoints/{split}] Built {len(combined)} examples (pos={len(pos_records)}, neg={len(neg_records)})")
    return combined[:target_count]


# ---------------------------------------------------------------------------
# Task 4: Relative Depth & 3D Oriented Boxes (Depth-Anything-V2-Small-hf on real OpenImages)
# ---------------------------------------------------------------------------


def _disambiguate_instance_labels(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Disambiguate duplicate labels within the same image (e.g. 'cat 1', 'cat 2') for clear relations."""
    counts: dict[str, int] = defaultdict(int)
    for inst in instances:
        counts[str(inst["label"]).strip().lower()] += 1
    seen: dict[str, int] = defaultdict(int)
    out: list[dict[str, Any]] = []
    # Sort left-to-right so numbering is intuitive
    for inst in sorted(instances, key=lambda d: (d["box_2d"][1], d["box_2d"][0])):
        lbl = str(inst["label"]).strip()
        key = lbl.lower()
        new_inst = dict(inst)
        if counts[key] > 1:
            seen[key] += 1
            new_inst["label"] = f"{lbl} {seen[key]}"
        out.append(new_inst)
    return out


def _render_synthetic_depth_example(
    out_path: Path,
    rng: random.Random,
    *,
    split: str,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Offline synthetic fallback scene + depth map for `--self-test` mode."""
    w, h = 640, 480
    img = Image.new("RGB", (w, h), (226, 232, 240) if split == "train" else (238, 230, 222))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, int(h * 0.48), w, h], fill=(185, 190, 198))
    depth_map = np.full((h, w), 8.5, dtype=np.float32)

    pool = (
        [("chair", (180, 90, 50)), ("table", (120, 82, 48)), ("lamp", (215, 175, 45)), ("box", (75, 130, 185))]
        if split == "train"
        else [("stool", (55, 145, 115)), ("cabinet", (135, 75, 145)), ("plant", (50, 145, 65)), ("crate", (185, 115, 55))]
    )
    chosen = rng.sample(pool, k=3)
    depths = sorted([round(rng.uniform(1.5, 2.6), 2), round(rng.uniform(3.2, 4.6), 2), round(rng.uniform(5.5, 7.2), 2)])

    instances: list[dict[str, Any]] = []
    x_slots = [int(w * 0.12), int(w * 0.42), int(w * 0.70)]
    rng.shuffle(x_slots)
    for (lbl, col), z_m, x0 in zip(chosen, depths, x_slots):
        bw = int(_clamp(150 * (2.5 / z_m), 65, 150))
        bh = int(_clamp(170 * (2.5 / z_m), 75, 180))
        y1 = int(_clamp(h * (0.90 - 0.05 * z_m), h * 0.55, h - 16))
        y0 = max(20, y1 - bh)
        x1 = min(w - 16, x0 + bw)
        draw.rectangle([x0, y0, x1, y1], fill=col, outline=(35, 40, 48), width=2)
        depth_map[y0:y1, x0:x1] = z_m
        instances.append(
            {
                "label": lbl,
                "box_2d": [
                    _clamp_int_1000(y0 * 1000.0 / h),
                    _clamp_int_1000(x0 * 1000.0 / w),
                    _clamp_int_1000(y1 * 1000.0 / h),
                    _clamp_int_1000(x1 * 1000.0 / w),
                ],
                "yaw": round(rng.uniform(-0.35, 0.35), 2),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=92)
    return instances, depth_map


def build_depth_3d_split(
    sam3_rows: list[dict[str, Any]],
    *,
    images_out_dir: Path,
    split: str,
    target_count: int,
    seed: int,
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
    batch_size: int = 8,
    offline_synthetic: bool = False,
) -> list[dict[str, Any]]:
    """Build depth_3d split via Depth-Anything-V2-Small-hf on real OpenImages instances."""
    rng = random.Random(seed)

    if offline_synthetic:
        out: list[dict[str, Any]] = []
        for idx in range(target_count):
            img_path = images_out_dir / "depth_3d" / split / f"depth_{split}_{idx:04d}.jpg"
            insts, dmap = _render_synthetic_depth_example(img_path, rng, split=split)
            distilled = depth_3d.distill_from_depth_map(insts, dmap)
            rec = depth_3d.format_sft_example(
                image_path=str(img_path),
                objects=distilled["objects"],
                relations=distilled["relations"],
                example_id=f"depth_3d_{split}_{idx:04d}",
            )
            out.append(_canonicalize_row(rec, split=split, unique_id=f"depth_3d_{split}_{idx:04d}"))
        return out

    grouped = _group_sam3_by_image(sam3_rows)
    multi_entries = [e for e in grouped.values() if len(e["instances"]) >= 2]
    single_entries = [e for e in grouped.values() if len(e["instances"]) == 1]
    rng.shuffle(multi_entries)
    rng.shuffle(single_entries)

    selected = (multi_entries + single_entries)[: int(target_count * 1.15) + 8]
    if not selected:
        print(f"[depth_3d/{split}] No SAM 3 images available; falling back to synthetic.")
        return build_depth_3d_split(
            sam3_rows=[],
            images_out_dir=images_out_dir,
            split=split,
            target_count=target_count,
            seed=seed,
            offline_synthetic=True,
        )

    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"[depth_3d/{split}] Loading {model_id} on {device} ({dtype}) for {len(selected)} images...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()

    records: list[dict[str, Any]] = []
    for start in range(0, len(selected), batch_size):
        if len(records) >= target_count:
            break
        batch = selected[start : start + batch_size]
        pil_imgs: list[Image.Image] = []
        valid_entries: list[dict[str, Any]] = []
        for entry in batch:
            try:
                with Image.open(entry["image_path"]) as im:
                    pil_imgs.append(im.convert("RGB"))
                    valid_entries.append(entry)
            except Exception:
                continue
        if not pil_imgs:
            continue

        # Images may differ in size: run 1-image batches and resize disparity back to original size.
        pred_depths = []
        for _im in pil_imgs:
            inputs = processor(images=[_im], return_tensors="pt")
            moved = {
                k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                outputs = model(**moved)
                _d = outputs.predicted_depth.detach().float().cpu().numpy()[0]  # (H', W')
            if _d.shape != (_im.height, _im.width):
                _d = np.asarray(
                    Image.fromarray(_d.astype(np.float32), mode="F").resize((_im.width, _im.height), Image.BILINEAR)
                )
            pred_depths.append(_d)

        for entry, raw_disp in zip(valid_entries, pred_depths):
            if len(records) >= target_count:
                break
            # Depth-Anything-V2 outputs relative inverse depth (higher = closer).
            # Convert smoothly to pseudo-metric depth in [1.0, 10.0] meters (smaller = closer).
            p5, p95 = np.percentile(raw_disp, [5, 95])
            norm_disp = np.clip((raw_disp - p5) / max(1e-5, float(p95 - p5)), 0.0, 1.0)
            depth_m = (1.0 + (1.0 - norm_disp) * 9.0).astype(np.float32)

            # Keep up to 6 largest instances per image
            insts = sorted(
                entry["instances"],
                key=lambda d: max(1, (d["box_2d"][2] - d["box_2d"][0]) * (d["box_2d"][3] - d["box_2d"][1])),
                reverse=True,
            )[:6]
            insts = _disambiguate_instance_labels(insts)
            distilled = depth_3d.distill_from_depth_map(insts, depth_m)
            if not distilled["objects"]:
                continue

            rec = depth_3d.format_sft_example(
                image_path=entry["image_path"],
                objects=distilled["objects"],
                relations=distilled["relations"],
                example_id=f"{entry['image_id']}__depth_3d_{split}",
            )
            records.append(
                _canonicalize_row(rec, split=split, unique_id=f"{entry['image_id']}__depth_3d_{split}")
            )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[depth_3d/{split}] Built {len(records)} examples")
    return records[:target_count]


# ---------------------------------------------------------------------------
# Task 5: GUI & Screen Grounding (PIL-rendered desktop/web/mobile UIs, disjoint train/val)
# ---------------------------------------------------------------------------

_GUI_TRAIN_THEMES = [
    {"name": "slate_light", "bg": (244, 246, 250), "surface": (255, 255, 255), "sidebar": (28, 36, 52), "sidebar_fg": (226, 232, 240), "accent": (37, 99, 235), "text": (22, 29, 43), "muted": (100, 116, 139), "border": (214, 222, 234)},
    {"name": "midnight_dark", "bg": (18, 22, 31), "surface": (30, 36, 48), "sidebar": (13, 17, 23), "sidebar_fg": (210, 220, 235), "accent": (16, 185, 129), "text": (238, 242, 248), "muted": (148, 163, 184), "border": (55, 65, 81)},
    {"name": "indigo_studio", "bg": (245, 243, 255), "surface": (255, 255, 255), "sidebar": (49, 46, 129), "sidebar_fg": (238, 242, 255), "accent": (99, 102, 241), "text": (30, 27, 75), "muted": (107, 114, 128), "border": (221, 214, 254)},
    {"name": "warm_paper", "bg": (250, 247, 242), "surface": (255, 253, 249), "sidebar": (68, 55, 45), "sidebar_fg": (245, 239, 230), "accent": (217, 119, 6), "text": (41, 37, 36), "muted": (120, 113, 108), "border": (231, 222, 210)},
]

_GUI_VAL_THEMES = [
    {"name": "teal_ocean", "bg": (238, 248, 248), "surface": (255, 255, 255), "sidebar": (17, 62, 68), "sidebar_fg": (220, 245, 245), "accent": (13, 148, 136), "text": (19, 42, 46), "muted": (90, 122, 126), "border": (198, 228, 228)},
    {"name": "crimson_obsidian", "bg": (24, 20, 26), "surface": (38, 32, 42), "sidebar": (18, 14, 20), "sidebar_fg": (235, 224, 238), "accent": (225, 29, 72), "text": (248, 242, 250), "muted": (166, 152, 174), "border": (72, 60, 78)},
]

_GUI_TRAIN_POOL = {
    "apps": ["CloudDesk", "MetricFlow", "NoteCraft", "TaskGrid", "DevConsole", "MailPulse", "DataStudio"],
    "nav": ["Dashboard", "Projects", "Analytics", "Team", "Integrations", "Logs", "Settings", "API Keys", "Usage"],
    "tabs": ["Overview", "Activity", "Permissions", "Webhooks", "Snapshots"],
    "buttons": ["Save Changes", "Create Project", "Export CSV", "Run Pipeline", "Invite Member", "Deploy Build", "Reset Filters", "Download PDF", "Sync Now", "Add Record"],
    "inputs": ["Search workspace...", "Filter by status...", "Enter project name", "Webhook endpoint URL", "Recipient email"],
    "toggles": ["Auto-deploy", "Email alerts", "Two-factor auth", "Compact mode", "Audit trail"],
    "cards": ["Active Users", "Latency p95", "Error Rate", "Storage Used", "Monthly Spend"],
}

_GUI_VAL_POOL = {
    "apps": ["HarborOps", "KestrelBI", "ChronicleHQ"],
    "nav": ["Homebase", "Fleet", "Telemetry", "Billing", "Vault", "Alerts", "Preferences"],
    "tabs": ["Summary", "Incidents", "Quotas", "Audit"],
    "buttons": ["Publish Release", "Archive Item", "Export JSON", "Approve Request", "Verify Domain", "Schedule Job", "Clear Queue"],
    "inputs": ["Find asset ID...", "Lookup customer...", "Cluster hostname", "Callback token"],
    "toggles": ["Maintenance window", "SMS escalation", "Read-only lock", "High contrast"],
    "cards": ["Fleet Health", "Queue Depth", "Throughput", "Uptime SLA"],
}


def _render_gui_screenshot(
    out_path: Path,
    rng: random.Random,
    *,
    split: str,
) -> tuple[int, int, str, dict[str, Any]]:
    """Render a realistic desktop, web, or mobile UI screenshot and return (w, h, instruction, target_el)."""
    themes = _GUI_TRAIN_THEMES if split == "train" else _GUI_VAL_THEMES
    pool = _GUI_TRAIN_POOL if split == "train" else _GUI_VAL_POOL
    theme = rng.choice(themes)
    layout = rng.choice(["desktop", "web", "mobile"])

    if layout == "desktop":
        w, h = 880, 560
    elif layout == "web":
        w, h = 920, 580
    else:
        w, h = 420, 740

    img = Image.new("RGB", (w, h), theme["bg"])
    draw = ImageDraw.Draw(img)
    f_title = _load_font(17, bold=True)
    f_med = _load_font(14, bold=True)
    f_reg = _load_font(13, bold=False)
    f_sm = _load_font(11, bold=False)

    widgets: list[dict[str, Any]] = []  # {"element", "kind", "bbox": [x1, y1, x2, y2]}

    app_name = rng.choice(pool["apps"])

    if layout in ("desktop", "web"):
        # Top window / browser chrome bar
        top_h = 44
        draw.rectangle([0, 0, w, top_h], fill=theme["surface"])
        draw.line([(0, top_h), (w, top_h)], fill=theme["border"], width=1)
        # Window dots
        for d_i, dot_c in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
            cx = 20 + d_i * 18
            draw.ellipse([cx - 5, 17, cx + 5, 27], fill=dot_c)

        # Search / URL input in top bar
        sb_x1, sb_y1, sb_x2, sb_y2 = 220, 8, w - 180, 36
        draw.rounded_rectangle([sb_x1, sb_y1, sb_x2, sb_y2], radius=8, fill=theme["bg"], outline=theme["border"], width=1)
        sb_text = rng.choice(pool["inputs"])
        draw.text((sb_x1 + 12, sb_y1 + 7), sb_text, fill=theme["muted"], font=f_reg)
        widgets.append({"element": f"{sb_text} search input", "kind": "input", "label": sb_text, "bbox": [sb_x1, sb_y1, sb_x2, sb_y2]})

        # Top-right primary CTA button
        top_btn = rng.choice(pool["buttons"])
        bw = min(150, max(108, _text_size(draw, top_btn, f_sm)[0] + 24))
        bx1, by1, bx2, by2 = w - bw - 16, 8, w - 16, 36
        draw.rounded_rectangle([bx1, by1, bx2, by2], radius=7, fill=theme["accent"])
        tw, th = _text_size(draw, top_btn, f_sm)
        draw.text((bx1 + (bw - tw) // 2, by1 + (28 - th) // 2), top_btn, fill=(255, 255, 255), font=f_sm)
        widgets.append({"element": f"{top_btn} button", "kind": "button", "label": top_btn, "bbox": [bx1, by1, bx2, by2]})

        # Sidebar
        side_w = 185
        draw.rectangle([0, top_h, side_w, h], fill=theme["sidebar"])
        draw.text((18, top_h + 16), app_name, fill=(255, 255, 255), font=f_title)

        nav_items = rng.sample(pool["nav"], k=min(6, len(pool["nav"])))
        active_nav = rng.randrange(len(nav_items))
        for i, nav_lbl in enumerate(nav_items):
            ny1 = top_h + 56 + i * 40
            ny2 = ny1 + 32
            nx1, nx2 = 12, side_w - 12
            if i == active_nav:
                draw.rounded_rectangle([nx1, ny1, nx2, ny2], radius=7, fill=theme["accent"])
            draw.text((nx1 + 12, ny1 + 8), nav_lbl, fill=theme["sidebar_fg"], font=f_reg)
            widgets.append({"element": f"{nav_lbl} sidebar item", "kind": "nav", "label": nav_lbl, "bbox": [nx1, ny1, nx2, ny2]})

        # Main content area
        mx = side_w + 24
        my = top_h + 18
        mw = w - mx - 24

        # Tabs row
        tabs = rng.sample(pool["tabs"], k=min(4, len(pool["tabs"])))
        tx = mx
        for t_i, t_lbl in enumerate(tabs):
            tw, _ = _text_size(draw, t_lbl, f_reg)
            tab_w = tw + 26
            tx1, ty1, tx2, ty2 = tx, my, tx + tab_w, my + 30
            fill_c = theme["surface"] if t_i == 0 else theme["bg"]
            out_c = theme["accent"] if t_i == 0 else theme["border"]
            draw.rounded_rectangle([tx1, ty1, tx2, ty2], radius=6, fill=fill_c, outline=out_c, width=2 if t_i == 0 else 1)
            draw.text((tx1 + 13, ty1 + 7), t_lbl, fill=theme["text"], font=f_reg)
            widgets.append({"element": f"{t_lbl} tab", "kind": "tab", "label": t_lbl, "bbox": [tx1, ty1, tx2, ty2]})
            tx = tx2 + 10

        # KPI cards row
        cy1 = my + 44
        cy2 = cy1 + 84
        card_names = rng.sample(pool["cards"], k=3)
        cw = (mw - 24) // 3
        for c_i, c_lbl in enumerate(card_names):
            cx1 = mx + c_i * (cw + 12)
            cx2 = cx1 + cw
            draw.rounded_rectangle([cx1, cy1, cx2, cy2], radius=10, fill=theme["surface"], outline=theme["border"], width=1)
            draw.text((cx1 + 14, cy1 + 12), c_lbl, fill=theme["muted"], font=f_sm)
            val_str = rng.choice(["14,820", "99.94%", "42 ms", "$8,410", "312 ops/s", "1.4 TB"])
            draw.text((cx1 + 14, cy1 + 38), val_str, fill=theme["text"], font=f_title)

        # Settings / Action form panel
        py1 = cy2 + 18
        py2 = h - 22
        draw.rounded_rectangle([mx, py1, mx + mw, py2], radius=10, fill=theme["surface"], outline=theme["border"], width=1)
        draw.text((mx + 18, py1 + 14), f"{nav_items[active_nav]} Configuration", fill=theme["text"], font=f_med)

        # Input field inside panel
        in_lbl = rng.choice([x for x in pool["inputs"] if x != sb_text] or pool["inputs"])
        ix1, iy1, ix2, iy2 = mx + 18, py1 + 48, mx + mw // 2 - 12, py1 + 82
        draw.rounded_rectangle([ix1, iy1, ix2, iy2], radius=6, fill=theme["bg"], outline=theme["border"], width=1)
        draw.text((ix1 + 10, iy1 + 9), in_lbl, fill=theme["muted"], font=f_reg)
        widgets.append({"element": f"{in_lbl} text field", "kind": "input", "label": in_lbl, "bbox": [ix1, iy1, ix2, iy2]})

        # Toggles on right side of panel
        toggles = rng.sample(pool["toggles"], k=min(3, len(pool["toggles"])))
        for tg_i, tg_lbl in enumerate(toggles):
            tgy = py1 + 48 + tg_i * 44
            tgx_lbl = mx + mw // 2 + 16
            draw.text((tgx_lbl, tgy + 6), tg_lbl, fill=theme["text"], font=f_reg)
            sw_x2 = mx + mw - 20
            sw_x1 = sw_x2 - 44
            sw_y1, sw_y2 = tgy + 4, tgy + 28
            is_on = rng.choice([True, False])
            draw.rounded_rectangle([sw_x1, sw_y1, sw_x2, sw_y2], radius=12, fill=theme["accent"] if is_on else theme["border"])
            knob_x = sw_x2 - 14 if is_on else sw_x1 + 14
            draw.ellipse([knob_x - 9, sw_y1 + 3, knob_x + 9, sw_y2 - 3], fill=(255, 255, 255))
            widgets.append({"element": f"{tg_lbl} toggle", "kind": "toggle", "label": tg_lbl, "bbox": [sw_x1, sw_y1, sw_x2, sw_y2]})

        # Bottom action buttons inside panel
        btn_choices = rng.sample([b for b in pool["buttons"] if b != top_btn], k=2)
        bx = mx + 18
        by1, by2 = py2 - 50, py2 - 14
        for b_i, b_lbl in enumerate(btn_choices):
            bw = max(116, _text_size(draw, b_lbl, f_reg)[0] + 28)
            bx2 = bx + bw
            is_prim = b_i == 0
            draw.rounded_rectangle(
                [bx, by1, bx2, by2],
                radius=7,
                fill=theme["accent"] if is_prim else theme["bg"],
                outline=theme["accent"] if is_prim else theme["border"],
                width=1,
            )
            tw, th = _text_size(draw, b_lbl, f_reg)
            draw.text(
                (bx + (bw - tw) // 2, by1 + (36 - th) // 2),
                b_lbl,
                fill=(255, 255, 255) if is_prim else theme["text"],
                font=f_reg,
            )
            widgets.append({"element": f"{b_lbl} button", "kind": "button", "label": b_lbl, "bbox": [bx, by1, bx2, by2]})
            bx = bx2 + 14

    else:
        # Mobile UI layout
        draw.rectangle([0, 0, w, 54], fill=theme["sidebar"])
        draw.text((20, 17), app_name, fill=(255, 255, 255), font=f_title)
        draw.text((w - 64, 19), "9:41", fill=theme["sidebar_fg"], font=f_reg)

        # Mobile search bar
        sb_lbl = rng.choice(pool["inputs"])
        sb_box = [20, 72, w - 20, 112]
        draw.rounded_rectangle(sb_box, radius=10, fill=theme["surface"], outline=theme["border"], width=1)
        draw.text((34, 84), sb_lbl, fill=theme["muted"], font=f_reg)
        widgets.append({"element": f"{sb_lbl} search bar", "kind": "input", "label": sb_lbl, "bbox": sb_box})

        # Mobile pill tabs
        tabs = rng.sample(pool["tabs"], k=3)
        tw_slot = (w - 56) // 3
        for i, t_lbl in enumerate(tabs):
            tx1 = 20 + i * (tw_slot + 8)
            tx2 = tx1 + tw_slot
            ty1, ty2 = 130, 166
            draw.rounded_rectangle([tx1, ty1, tx2, ty2], radius=16, fill=theme["accent"] if i == 0 else theme["surface"], outline=theme["border"], width=1)
            tw, th = _text_size(draw, t_lbl, f_sm)
            draw.text((tx1 + (tw_slot - tw) // 2, ty1 + (36 - th) // 2), t_lbl, fill=(255, 255, 255) if i == 0 else theme["text"], font=f_sm)
            widgets.append({"element": f"{t_lbl} tab", "kind": "tab", "label": t_lbl, "bbox": [tx1, ty1, tx2, ty2]})

        # Mobile cards with toggles
        toggles = rng.sample(pool["toggles"], k=3)
        for i, tg_lbl in enumerate(toggles):
            cy1 = 186 + i * 86
            cy2 = cy1 + 72
            draw.rounded_rectangle([20, cy1, w - 20, cy2], radius=12, fill=theme["surface"], outline=theme["border"], width=1)
            draw.text((36, cy1 + 24), tg_lbl, fill=theme["text"], font=f_med)
            sw_box = [w - 86, cy1 + 22, w - 36, cy1 + 48]
            is_on = rng.choice([True, False])
            draw.rounded_rectangle(sw_box, radius=13, fill=theme["accent"] if is_on else theme["border"])
            kx = sw_box[2] - 13 if is_on else sw_box[0] + 13
            draw.ellipse([kx - 9, sw_box[1] + 4, kx + 9, sw_box[3] - 4], fill=(255, 255, 255))
            widgets.append({"element": f"{tg_lbl} toggle", "kind": "toggle", "label": tg_lbl, "bbox": sw_box})

        # Mobile action buttons
        btns = rng.sample(pool["buttons"], k=2)
        for i, b_lbl in enumerate(btns):
            by1 = 468 + i * 62
            by2 = by1 + 46
            b_box = [20, by1, w - 20, by2]
            draw.rounded_rectangle(b_box, radius=10, fill=theme["accent"] if i == 0 else theme["surface"], outline=theme["accent"] if i == 0 else theme["border"], width=1)
            tw, th = _text_size(draw, b_lbl, f_med)
            draw.text((20 + (w - 40 - tw) // 2, by1 + (46 - th) // 2), b_lbl, fill=(255, 255, 255) if i == 0 else theme["text"], font=f_med)
            widgets.append({"element": f"{b_lbl} button", "kind": "button", "label": b_lbl, "bbox": b_box})

        # Mobile bottom nav bar
        draw.rectangle([0, h - 64, w, h], fill=theme["surface"])
        draw.line([(0, h - 64), (w, h - 64)], fill=theme["border"], width=1)
        b_nav = rng.sample(pool["nav"], k=4)
        nw = w // 4
        for i, n_lbl in enumerate(b_nav):
            nx1, ny1, nx2, ny2 = i * nw + 6, h - 56, (i + 1) * nw - 6, h - 10
            tw, th = _text_size(draw, n_lbl, f_sm)
            draw.text((nx1 + (nx2 - nx1 - tw) // 2, ny1 + (ny2 - ny1 - th) // 2), n_lbl, fill=theme["accent"] if i == 0 else theme["muted"], font=f_sm)
            widgets.append({"element": f"{n_lbl} nav item", "kind": "nav", "label": n_lbl, "bbox": [nx1, ny1, nx2, ny2]})

    target = rng.choice(widgets)
    verb_map = {
        "button": ["Click the '{label}' button", "Press '{label}'"],
        "nav": ["Open '{label}' in the navigation menu", "Select '{label}'"],
        "tab": ["Switch to the '{label}' tab", "Click the '{label}' tab"],
        "input": ["Focus the '{label}' input field", "Click inside '{label}'"],
        "toggle": ["Toggle '{label}'", "Click the switch for '{label}'"],
    }
    instruction = rng.choice(verb_map[target["kind"]]).format(label=target["label"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return w, h, instruction, {"element": target["element"], "bbox": target["bbox"]}


def build_gui_grounding_split(
    *,
    images_out_dir: Path,
    split: str,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build gui_grounding split with disjoint seeds & UI themes/widgets between train and val."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for idx in range(target_count):
        img_path = images_out_dir / "gui_grounding" / split / f"gui_{split}_{idx:04d}.png"
        w, h, instruction, target_el = _render_gui_screenshot(img_path, rng, split=split)
        rec = gui_grounding.format_sft_example(
            image_path=str(img_path),
            instruction=instruction,
            target_element=target_el,
            image_width=w,
            image_height=h,
            example_id=f"gui_grounding_{split}_{idx:04d}",
        )
        records.append(_canonicalize_row(rec, split=split, unique_id=f"gui_grounding_{split}_{idx:04d}"))
    return records


# ---------------------------------------------------------------------------
# Task 6: Document OCR & Diagram Parsing (PIL-rendered invoices/reports/charts/diagrams)
# ---------------------------------------------------------------------------

_DOC_TRAIN_ORGS = ["Northstar Labs", "Apex Cloud Inc.", "Summit Robotics", "Vanguard Bio", "Cascade Energy", "Solstice AI"]
_DOC_VAL_ORGS = ["Meridian Freight", "Helios Photonics", "Boreal Systems"]

_DOC_TRAIN_ITEMS = [
    ("GPU Cluster Hours", "$1,240"),
    ("Storage Tier Pro", "$380"),
    ("Data Ingestion API", "$520"),
    ("Support SLA Plan", "$290"),
    ("Monitoring Add-on", "$150"),
    ("Model Registry", "$410"),
]
_DOC_VAL_ITEMS = [
    ("Telemetry Node", "$640"),
    ("Edge Gateway", "$890"),
    ("Cold Archive", "$210"),
    ("Compliance Audit", "$475"),
]

_DOC_TRAIN_CHART_TOPICS = [
    ("Quarterly Revenue ($M)", ["Q1", "Q2", "Q3", "Q4"]),
    ("Model Accuracy (%)", ["Base", "SFT", "RL", "Final"]),
    ("Monthly Throughput", ["Jan", "Feb", "Mar", "Apr"]),
]
_DOC_VAL_CHART_TOPICS = [
    ("Regional Latency (ms)", ["US-W", "US-E", "EU-C", "AP-S"]),
    ("Energy Output (MW)", ["Wind", "Solar", "Hydro", "Grid"]),
]


def _render_doc_ocr_image(
    out_path: Path,
    rng: random.Random,
    *,
    split: str,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Render an invoice, chart report, or architecture diagram with exact grounded regions."""
    w, h = 760, 960
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_h1 = _load_font(22, bold=True)
    f_h2 = _load_font(15, bold=True)
    f_body = _load_font(13, bold=False)
    f_sm = _load_font(11, bold=False)

    orgs = _DOC_TRAIN_ORGS if split == "train" else _DOC_VAL_ORGS
    items_pool = _DOC_TRAIN_ITEMS if split == "train" else _DOC_VAL_ITEMS
    chart_topics = _DOC_TRAIN_CHART_TOPICS if split == "train" else _DOC_VAL_CHART_TOPICS
    org = rng.choice(orgs)
    accent = rng.choice([(37, 99, 235), (16, 125, 95), (124, 58, 237)]) if split == "train" else rng.choice([(180, 60, 50), (15, 118, 110)])

    archetype = rng.choice(["invoice", "report_chart", "diagram"])
    regions: list[dict[str, Any]] = []

    if archetype == "invoice":
        inv_num = rng.randint(1040, 9890)
        title = f"{org} - Invoice #{inv_num}"
        draw.rectangle([40, 36, w - 40, 94], fill=(246, 248, 252), outline=(215, 222, 234), width=1)
        draw.text((56, 52), title, fill=(20, 28, 42), font=f_h1)
        regions.append({"type": "text", "bbox": [40, 36, w - 40, 94], "text": title})

        date_str = f"Date: 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} | Status: Paid"
        draw.text((48, 120), date_str, fill=(60, 72, 90), font=f_body)
        regions.append({"type": "text", "bbox": [44, 112, w - 44, 150], "text": date_str})

        # Line-item table
        chosen_items = rng.sample(items_pool, k=3)
        ty1, ty2 = 180, 420
        tx1, tx2 = 44, w - 44
        draw.rectangle([tx1, ty1, tx2, ty2], fill=(252, 253, 255), outline=(140, 152, 168), width=2)
        draw.rectangle([tx1, ty1, tx2, ty1 + 48], fill=accent)
        draw.text((tx1 + 18, ty1 + 15), "Item", fill=(255, 255, 255), font=f_h2)
        draw.text((tx2 - 140, ty1 + 15), "Amount", fill=(255, 255, 255), font=f_h2)

        table_lines = ["Item | Amount"]
        total_val = 0
        for r_i, (name, price) in enumerate(chosen_items):
            ry = ty1 + 48 + r_i * 60
            draw.line([(tx1, ry), (tx2, ry)], fill=(210, 218, 228), width=1)
            draw.text((tx1 + 18, ry + 20), name, fill=(28, 36, 48), font=f_body)
            draw.text((tx2 - 140, ry + 20), price, fill=(28, 36, 48), font=f_body)
            table_lines.append(f"{name} | {price}")
            total_val += int(price.replace("$", "").replace(",", ""))
        regions.append({"type": "table", "bbox": [tx1, ty1, tx2, ty2], "text": "\n".join(table_lines)})

        total_txt = f"Total Due: ${total_val:,}"
        draw.rectangle([w - 290, 456, w - 44, 514], fill=(244, 247, 252), outline=accent, width=2)
        draw.text((w - 270, 474), total_txt, fill=(18, 24, 38), font=f_h2)
        regions.append({"type": "text", "bbox": [w - 290, 456, w - 44, 514], "text": total_txt})

        footer = f"Remit payment to {org} Billing Department."
        draw.text((48, 560), footer, fill=(90, 102, 118), font=f_body)
        regions.append({"type": "text", "bbox": [44, 552, w - 44, 592], "text": footer})

    elif archetype == "report_chart":
        topic, labels = rng.choice(chart_topics)
        vals = [rng.randint(25, 95) for _ in labels]
        title = f"{org} - {topic}"
        draw.text((48, 44), title, fill=(18, 26, 40), font=f_h1)
        regions.append({"type": "text", "bbox": [44, 36, w - 44, 84], "text": title})

        summary = f"Peak metric reached {max(vals)} in {labels[vals.index(max(vals))]} across {len(labels)} intervals."
        draw.text((48, 108), summary, fill=(55, 65, 81), font=f_body)
        regions.append({"type": "text", "bbox": [44, 100, w - 44, 142], "text": summary})

        # Bar chart figure
        fx1, fy1, fx2, fy2 = 44, 168, w - 44, 510
        draw.rectangle([fx1, fy1, fx2, fy2], fill=(249, 250, 252), outline=(195, 205, 220), width=1)
        ax_x0, ax_y0, ax_x1, ax_y1 = fx1 + 60, fy1 + 36, fx2 - 36, fy2 - 52
        draw.line([(ax_x0, ax_y0), (ax_x0, ax_y1), (ax_x1, ax_y1)], fill=(45, 55, 72), width=2)
        bar_slot = (ax_x1 - ax_x0 - 20) // len(labels)
        for i, (lbl, v) in enumerate(zip(labels, vals)):
            bx1 = ax_x0 + 18 + i * bar_slot
            bx2 = bx1 + max(36, bar_slot - 28)
            bh = int((v / 100.0) * (ax_y1 - ax_y0 - 16))
            by1 = ax_y1 - bh
            draw.rectangle([bx1, by1, bx2, ax_y1], fill=accent)
            draw.text((bx1 + 6, by1 - 18), str(v), fill=(25, 32, 46), font=f_sm)
            draw.text((bx1 + 6, ax_y1 + 10), lbl, fill=(45, 55, 72), font=f_sm)
        fig_desc = f"Bar chart of {topic}: " + ", ".join(f"{l}={v}" for l, v in zip(labels, vals))
        regions.append({"type": "figure", "bbox": [fx1, fy1, fx2, fy2], "text": fig_desc})

        # Summary table below chart
        tx1, ty1, tx2, ty2 = 44, 548, w - 44, 780
        draw.rectangle([tx1, ty1, tx2, ty2], fill=(255, 255, 255), outline=(150, 160, 175), width=2)
        draw.rectangle([tx1, ty1, tx2, ty1 + 42], fill=(35, 45, 62))
        draw.text((tx1 + 18, ty1 + 12), "Interval", fill=(255, 255, 255), font=f_h2)
        draw.text((tx1 + 260, ty1 + 12), "Value", fill=(255, 255, 255), font=f_h2)
        t_lines = ["Interval | Value"]
        for i, (lbl, v) in enumerate(zip(labels, vals)):
            ry = ty1 + 42 + i * 46
            draw.line([(tx1, ry), (tx2, ry)], fill=(215, 222, 232), width=1)
            draw.text((tx1 + 18, ry + 14), lbl, fill=(25, 32, 46), font=f_body)
            draw.text((tx1 + 260, ry + 14), str(v), fill=(25, 32, 46), font=f_body)
            t_lines.append(f"{lbl} | {v}")
        regions.append({"type": "table", "bbox": [tx1, ty1, tx2, ty2], "text": "\n".join(t_lines)})

    else:
        # Architecture / Flowchart Diagram
        stages = (
            rng.choice(
                [
                    ["Ingest", "Tokenizer", "Encoder", "Output"],
                    ["Client", "Gateway", "Worker", "Database"],
                    ["Sensor", "Filter", "Planner", "Actuator"],
                ]
            )
            if split == "train"
            else rng.choice(
                [
                    ["Source", "Broker", "Indexer", "Archive"],
                    ["Probe", "Router", "Verifier", "Sink"],
                ]
            )
        )
        title = f"{org} Pipeline Architecture"
        draw.text((48, 44), title, fill=(18, 26, 40), font=f_h1)
        regions.append({"type": "text", "bbox": [44, 36, w - 44, 84], "text": title})

        fx1, fy1, fx2, fy2 = 44, 128, w - 44, 460
        draw.rectangle([fx1, fy1, fx2, fy2], fill=(248, 250, 253), outline=(185, 198, 215), width=2)
        box_w = 126
        box_h = 68
        gap = (fx2 - fx1 - 48 - 4 * box_w) // 3
        cy = (fy1 + fy2) // 2
        for i, st in enumerate(stages):
            bx1 = fx1 + 24 + i * (box_w + gap)
            bx2 = bx1 + box_w
            by1, by2 = cy - box_h // 2, cy + box_h // 2
            draw.rounded_rectangle([bx1, by1, bx2, by2], radius=10, fill=accent if i in (0, 3) else (255, 255, 255), outline=accent, width=2)
            tw, th = _text_size(draw, st, f_h2)
            draw.text((bx1 + (box_w - tw) // 2, by1 + (box_h - th) // 2), st, fill=(255, 255, 255) if i in (0, 3) else (25, 32, 46), font=f_h2)
            if i < len(stages) - 1:
                ax1, ax2 = bx2 + 4, bx2 + gap - 4
                draw.line([(ax1, cy), (ax2, cy)], fill=(50, 62, 80), width=3)
                draw.polygon([(ax2, cy), (ax2 - 9, cy - 6), (ax2 - 9, cy + 6)], fill=(50, 62, 80))
        diag_text = "Flowchart: " + " -> ".join(stages)
        regions.append({"type": "figure", "bbox": [fx1, fy1, fx2, fy2], "text": diag_text})

        note = f"Note: All stages run asynchronously with {rng.choice(['retry', 'batching', 'checksum'])} enabled."
        draw.rectangle([44, 500, w - 44, 560], fill=(252, 252, 254), outline=(210, 216, 226), width=1)
        draw.text((58, 522), note, fill=(45, 55, 72), font=f_body)
        regions.append({"type": "text", "bbox": [44, 500, w - 44, 560], "text": note})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return w, h, regions


def build_doc_ocr_split(
    *,
    images_out_dir: Path,
    split: str,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build doc_ocr_diagram split with disjoint seeds & content between train and val."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for idx in range(target_count):
        img_path = images_out_dir / "doc_ocr_diagram" / split / f"doc_{split}_{idx:04d}.png"
        w, h, regions = _render_doc_ocr_image(img_path, rng, split=split)
        rec = doc_ocr_diagram.format_sft_example(
            image_path=str(img_path),
            regions=regions,
            image_width=w,
            image_height=h,
            example_id=f"doc_ocr_diagram_{split}_{idx:04d}",
        )
        records.append(_canonicalize_row(rec, split=split, unique_id=f"doc_ocr_diagram_{split}_{idx:04d}"))
    return records


# ---------------------------------------------------------------------------
# Task 7: Video Instance Tracking (3-frame sequences with real or clean textured backgrounds)
# ---------------------------------------------------------------------------

_TRACK_TRAIN_OBJECTS = [
    ("red car", "car", (215, 52, 52)),
    ("blue van", "car", (48, 108, 215)),
    ("yellow bus", "bus", (232, 182, 32)),
    ("green drone", "drone", (42, 168, 92)),
    ("orange robot", "robot", (232, 122, 36)),
    ("purple boat", "boat", (132, 68, 198)),
]

_TRACK_VAL_OBJECTS = [
    ("teal coupe", "car", (22, 158, 152)),
    ("crimson truck", "bus", (182, 36, 68)),
    ("gold rover", "robot", (205, 160, 42)),
    ("indigo glider", "drone", (74, 82, 205)),
]


def _make_clean_background(w: int, h: int, rng: random.Random, *, split: str) -> Image.Image:
    """Create a clean textured background scene when real OpenImages backgrounds are unavailable."""
    img = Image.new("RGB", (w, h), (188, 214, 238) if split == "train" else (218, 204, 188))
    draw = ImageDraw.Draw(img)
    horizon = int(h * rng.uniform(0.36, 0.48))
    ground_c = rng.choice([(112, 142, 108), (132, 138, 146), (176, 162, 138)]) if split == "train" else rng.choice([(118, 132, 142), (146, 134, 118)])
    draw.rectangle([0, horizon, w, h], fill=ground_c)
    # Road / path strip
    road_y1 = int(h * 0.56)
    road_y2 = int(h * 0.86)
    draw.rectangle([0, road_y1, w, road_y2], fill=(82, 88, 96))
    for lx in range(20, w, 64):
        draw.rectangle([lx, (road_y1 + road_y2) // 2 - 3, lx + 34, (road_y1 + road_y2) // 2 + 3], fill=(224, 218, 190))
    return img


def _draw_tracked_object(
    img_draw: ImageDraw.ImageDraw,
    mask_draw: ImageDraw.ImageDraw,
    kind: str,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    color: tuple[int, int, int],
) -> None:
    """Draw a crisp recognizable moving object onto both the RGB frame and its binary mask."""
    x0, y0, x1, y1 = int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)
    outline = (22, 26, 34)

    if kind == "car":
        body = [(x0, y1 - 8), (x0, int(y0 + bh * 0.42)), (int(x0 + bw * 0.22), y0), (int(x1 - bw * 0.22), y0), (x1, int(y0 + bh * 0.42)), (x1, y1 - 8)]
        img_draw.polygon(body, fill=color, outline=outline)
        mask_draw.polygon(body, fill=255)
        # Windshield
        win = [(int(x0 + bw * 0.26), y0 + 6), (int(x1 - bw * 0.26), y0 + 6), (int(x1 - bw * 0.16), int(y0 + bh * 0.42)), (int(x0 + bw * 0.16), int(y0 + bh * 0.42))]
        img_draw.polygon(win, fill=(210, 232, 248))
        # Wheels
        wr = max(8, int(bh * 0.18))
        for wx in (int(x0 + bw * 0.24), int(x1 - bw * 0.24)):
            wbox = [wx - wr, y1 - 2 * wr, wx + wr, y1]
            img_draw.ellipse(wbox, fill=(32, 36, 44), outline=(180, 185, 195), width=2)
            mask_draw.ellipse(wbox, fill=255)
    elif kind == "bus":
        bbox = [x0, y0, x1, y1 - 8]
        img_draw.rounded_rectangle(bbox, radius=8, fill=color, outline=outline, width=2)
        mask_draw.rounded_rectangle(bbox, radius=8, fill=255)
        for i in range(3):
            wx1 = int(x0 + 10 + i * (bw - 24) / 3)
            wx2 = int(wx1 + (bw - 36) / 3)
            img_draw.rectangle([wx1, y0 + 10, wx2, int(y0 + bh * 0.48)], fill=(215, 235, 250))
        wr = max(8, int(bh * 0.17))
        for wx in (int(x0 + bw * 0.22), int(x1 - bw * 0.22)):
            wbox = [wx - wr, y1 - 2 * wr, wx + wr, y1]
            img_draw.ellipse(wbox, fill=(32, 36, 44), outline=(180, 185, 195), width=2)
            mask_draw.ellipse(wbox, fill=255)
    elif kind == "drone":
        # Arms + central body + rotors
        img_draw.line([(x0 + 8, y0 + 10), (x1 - 8, y1 - 10)], fill=(45, 52, 64), width=6)
        img_draw.line([(x1 - 8, y0 + 10), (x0 + 8, y1 - 10)], fill=(45, 52, 64), width=6)
        mask_draw.line([(x0 + 8, y0 + 10), (x1 - 8, y1 - 10)], fill=255, width=8)
        mask_draw.line([(x1 - 8, y0 + 10), (x0 + 8, y1 - 10)], fill=255, width=8)
        cbox = [int(cx - bw * 0.28), int(cy - bh * 0.28), int(cx + bw * 0.28), int(cy + bh * 0.28)]
        img_draw.ellipse(cbox, fill=color, outline=outline, width=2)
        mask_draw.ellipse(cbox, fill=255)
        for rx, ry in ((x0 + 12, y0 + 12), (x1 - 12, y0 + 12), (x0 + 12, y1 - 12), (x1 - 12, y1 - 12)):
            rbox = [rx - 12, ry - 8, rx + 12, ry + 8]
            img_draw.ellipse(rbox, fill=(75, 85, 100), outline=outline, width=1)
            mask_draw.ellipse(rbox, fill=255)
    elif kind == "boat":
        hull = [(x0, int(cy)), (x1, int(cy)), (int(x1 - bw * 0.16), y1), (int(x0 + bw * 0.16), y1)]
        sail = [(int(cx), y0), (int(cx + bw * 0.36), int(cy - 4)), (int(cx), int(cy - 4))]
        img_draw.polygon(hull, fill=color, outline=outline)
        img_draw.polygon(sail, fill=(246, 248, 252), outline=outline)
        mask_draw.polygon(hull, fill=255)
        mask_draw.polygon(sail, fill=255)
    else:
        # Robot / rover
        body = [x0 + 6, int(y0 + bh * 0.26), x1 - 6, y1 - 8]
        head = [int(cx - bw * 0.26), y0, int(cx + bw * 0.26), int(y0 + bh * 0.30)]
        img_draw.rounded_rectangle(body, radius=8, fill=color, outline=outline, width=2)
        img_draw.rounded_rectangle(head, radius=6, fill=color, outline=outline, width=2)
        img_draw.ellipse([int(cx - 10), y0 + 8, int(cx - 3), y0 + 15], fill=(245, 248, 255))
        img_draw.ellipse([int(cx + 3), y0 + 8, int(cx + 10), y0 + 15], fill=(245, 248, 255))
        mask_draw.rounded_rectangle(body, radius=8, fill=255)
        mask_draw.rounded_rectangle(head, radius=6, fill=255)


def build_video_tracking_split(
    *,
    bg_image_paths: list[str],
    images_out_dir: Path,
    split: str,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build 3-frame video_tracking split with consistent track_ids and pixel-exact polygons."""
    rng = random.Random(seed)
    obj_pool = _TRACK_TRAIN_OBJECTS if split == "train" else _TRACK_VAL_OBJECTS
    w, h = 640, 480
    records: list[dict[str, Any]] = []

    for idx in range(target_count):
        # Load a real OpenImages background if available (75% of time), else clean textured scene
        base_bg: Image.Image | None = None
        if bg_image_paths and rng.random() < 0.75:
            bg_path = rng.choice(bg_image_paths)
            try:
                with Image.open(bg_path) as im:
                    base_bg = im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            except Exception:
                base_bg = None
        if base_bg is None:
            base_bg = _make_clean_background(w, h, rng, split=split)

        n_objs = rng.randint(2, min(3, len(obj_pool)))
        chosen = rng.sample(obj_pool, k=n_objs)

        # Assign non-overlapping vertical lanes so objects move smoothly without hiding each other
        lanes_y = [int(h * (0.24 + 0.28 * k)) for k in range(n_objs)]
        rng.shuffle(lanes_y)
        obj_specs = []
        track_labels: dict[str, str] = {}
        for o_i, (lbl, kind, color) in enumerate(chosen):
            tid = f"obj_{o_i + 1}"
            track_labels[tid] = lbl
            bw = rng.randint(92, 128)
            bh = rng.randint(58, 86)
            direction = 1 if (o_i % 2 == 0) else -1
            if direction == 1:
                x_start = rng.uniform(bw * 0.6 + 20, w * 0.34)
                dx = rng.uniform(85, 135)
            else:
                x_start = rng.uniform(w * 0.66, w - bw * 0.6 - 20)
                dx = -rng.uniform(85, 135)
            y_start = float(_clamp(lanes_y[o_i] + rng.uniform(-18, 18), bh * 0.6 + 14, h - bh * 0.6 - 14))
            dy = rng.uniform(-18, 18)
            obj_specs.append((tid, lbl, kind, color, x_start, y_start, dx, dy, bw, bh))

        frame_paths: list[str] = []
        frame_masks: list[dict[str, np.ndarray]] = []
        out_subdir = images_out_dir / "video_tracking" / split
        out_subdir.mkdir(parents=True, exist_ok=True)

        for f_idx in range(3):
            frame_img = base_bg.copy()
            img_draw = ImageDraw.Draw(frame_img)
            # Subtle frame badge in top-left corner so temporal order is also visually anchored
            img_draw.rounded_rectangle([10, 10, 96, 34], radius=6, fill=(20, 24, 34))
            img_draw.text((20, 15), f"Frame {f_idx}", fill=(240, 244, 250), font=_load_font(12, bold=True))

            masks_this_frame: dict[str, np.ndarray] = {}
            for tid, _lbl, kind, color, x0, y0, dx, dy, bw, bh in obj_specs:
                cx = _clamp(x0 + f_idx * dx, bw * 0.55 + 8, w - bw * 0.55 - 8)
                cy = _clamp(y0 + f_idx * dy, bh * 0.55 + 40, h - bh * 0.55 - 8)
                mask_im = Image.new("L", (w, h), 0)
                mask_draw = ImageDraw.Draw(mask_im)
                _draw_tracked_object(img_draw, mask_draw, kind, cx, cy, bw, bh, color)
                masks_this_frame[tid] = np.asarray(mask_im, dtype=np.uint8) > 0

            fpath = out_subdir / f"vid_{split}_{idx:04d}_f{f_idx}.jpg"
            frame_img.save(fpath, quality=90)
            frame_paths.append(str(fpath))
            frame_masks.append(masks_this_frame)

        tracks = video_tracking.distill_sam3_video_tracks(
            frame_masks=frame_masks,
            track_labels=track_labels,
            max_vertices=20,
        )
        concept = " and ".join(track_labels[tid] for tid in sorted(track_labels.keys()))
        rec = video_tracking.format_sft_example(
            frame_paths=frame_paths,
            tracks=tracks,
            concept=concept,
            example_id=f"video_tracking_{split}_{idx:04d}",
        )
        records.append(_canonicalize_row(rec, split=split, unique_id=f"video_tracking_{split}_{idx:04d}"))

    return records


# ---------------------------------------------------------------------------
# Task 8: Open-Vocabulary Segmentation Replay (from SAM 3)
# ---------------------------------------------------------------------------


def build_open_vocab_seg_split(
    sam3_rows: list[dict[str, Any]],
    *,
    split: str,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build open_vocab_seg replay split (~85% positive, ~15% negative) from SAM 3 JSONL."""
    rng = random.Random(seed)
    pos_rows = [r for r in sam3_rows if not r.get("is_negative") and r.get("ground_truth")]
    neg_rows = [r for r in sam3_rows if r.get("is_negative") or not r.get("ground_truth")]
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)

    neg_target = max(1, int(round(target_count * 0.15))) if target_count >= 6 else 0
    pos_target = target_count - neg_target

    chosen = pos_rows[:pos_target] + neg_rows[:neg_target]
    if len(chosen) < target_count:
        remaining = pos_rows[pos_target:] + neg_rows[neg_target:]
        chosen.extend(remaining[: target_count - len(chosen)])

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(chosen[:target_count]):
        concept = str(row.get("concept", "object")).strip() or "object"
        gt = row.get("ground_truth", []) if not row.get("is_negative") else []
        img_id = str(row.get("image_id") or Path(row["image_path"]).stem)
        rec = unified_multitask.format_open_vocab_seg_example(
            image_path=row["image_path"],
            concept=concept,
            instances=gt,
            image_id=img_id,
            width=row.get("width"),
            height=row.get("height"),
            is_negative=(len(gt) == 0),
        )
        out.append(
            _canonicalize_row(
                rec,
                split=split,
                unique_id=f"{img_id}__{concept.replace(' ', '_')}__{split}_ovs{idx}",
            )
        )
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Hugging Face Upload Helper
# ---------------------------------------------------------------------------


def push_multitask_to_hub(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    *,
    hf_repo_id: str,
    private: bool = False,
) -> None:
    """Push train and validation splits to Hugging Face Hub with embedded PIL Images."""
    from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value

    features = Features(
        {
            "id": Value("string"),
            "task": Value("string"),
            "split": Value("string"),
            "images": Sequence(HFImage()),
            "messages": [{"role": Value("string"), "content": Value("string")}],
            "ground_truth_json": Value("string"),
            "meta_json": Value("string"),
        }
    )
    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_rows, features=features),
            "validation": Dataset.from_list(val_rows, features=features),
        }
    )
    print(f"Pushing multi-task vision dataset ({len(train_rows)} train, {len(val_rows)} val) to {hf_repo_id}...")
    ds_dict.push_to_hub(hf_repo_id, private=private)
    print("Hugging Face upload complete.")


# ---------------------------------------------------------------------------
# Validation & Offline Self-Test
# ---------------------------------------------------------------------------


def validate_dataset_rows(rows: list[dict[str, Any]], *, check_perfect_score: bool = True) -> dict[str, int]:
    """Verify Halo VLM SFT schema, image existence, zero `<image>` mismatches, and GT self-score."""
    counts: dict[str, int] = defaultdict(int)
    seen_ids: set[str] = set()
    for row in rows:
        uid = row["id"]
        assert uid not in seen_ids, f"Duplicate row id: {uid}"
        seen_ids.add(uid)

        task = row["task"]
        assert task in ALL_TASKS, f"Unknown task: {task}"
        counts[task] += 1

        imgs = row["images"]
        assert isinstance(imgs, list) and len(imgs) >= 1, f"Invalid images for {uid}"
        if task == "video_tracking":
            assert len(imgs) == 3, f"video_tracking must have 3 frames, got {len(imgs)} for {uid}"
        else:
            assert len(imgs) == 1, f"{task} must have 1 image, got {len(imgs)} for {uid}"
        for p in imgs:
            assert Path(p).exists(), f"Missing image file for {uid}: {p}"

        msgs = row["messages"]
        assert isinstance(msgs, list) and len(msgs) == 3, f"Expected 3 messages for {uid}"
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"], f"Bad roles for {uid}"
        for m in msgs:
            assert isinstance(m["content"], str) and len(m["content"]) > 0, f"Empty/non-str content for {uid}"
            assert "<image>" not in m["content"], f"Unexpected <image> tag in message content for {uid}"

        gt_json = row["ground_truth_json"]
        assert isinstance(gt_json, str) and msgs[2]["content"] == gt_json, f"Assistant != ground_truth_json for {uid}"

        if check_perfect_score:
            res = unified_multitask.score_completion(task, msgs[2]["content"], gt_json)
            assert res["reward"] > 0.99, f"GT self-score failed for {uid} ({task}): {res}"

    return dict(counts)


def _make_offline_sam3_fixture(tmp_dir: Path, split: str, n_images: int, seed: int) -> Path:
    """Create a small realistic SAM 3 JSONL fixture with rendered images for offline `--self-test`."""
    rng = random.Random(seed)
    img_dir = tmp_dir / "fixture_sam3" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = tmp_dir / f"sam3_seg_{split}.jsonl"

    concepts = ["cat", "chair", "bottle", "laptop", "person"]
    rows: list[dict[str, Any]] = []
    for i in range(n_images):
        img_id = f"{split}_img_{i:03d}"
        img_path = img_dir / f"{img_id}.jpg"
        w, h = 480, 360
        im = Image.new("RGB", (w, h), (220, 225, 232))
        d = ImageDraw.Draw(im)
        c1, c2 = rng.sample(concepts, k=2)
        # Two instances of c1 + one instance of c2
        insts_c1 = []
        for k, (x0, y0, x1, y1) in enumerate([(40, 80, 170, 240), (260, 100, 410, 280)]):
            d.rectangle([x0, y0, x1, y1], fill=(180 - k * 40, 90, 90 + k * 50))
            box = [int(y0 * 1000 / h), int(x0 * 1000 / w), int(y1 * 1000 / h), int(x1 * 1000 / w)]
            poly = [[box[0], box[1]], [box[0], box[3]], [box[2], box[3]], [box[2], box[1]]]
            insts_c1.append({"label": c1, "box_2d": box, "polygon": poly})
        im.save(img_path, quality=90)

        rows.append(
            {
                "id": f"{img_id}__{c1}",
                "image_id": img_id,
                "image_path": str(img_path),
                "images": [str(img_path)],
                "width": w,
                "height": h,
                "concept": c1,
                "is_negative": False,
                "num_instances": len(insts_c1),
                "ground_truth": insts_c1,
            }
        )
        # Positive c2
        box2 = [150, 420, 450, 620]
        poly2 = [[150, 420], [150, 620], [450, 620], [450, 420]]
        rows.append(
            {
                "id": f"{img_id}__{c2}",
                "image_id": img_id,
                "image_path": str(img_path),
                "images": [str(img_path)],
                "width": w,
                "height": h,
                "concept": c2,
                "is_negative": False,
                "num_instances": 1,
                "ground_truth": [{"label": c2, "box_2d": box2, "polygon": poly2}],
            }
        )
        # Negative concept
        neg_c = [c for c in concepts if c not in (c1, c2)][0]
        rows.append(
            {
                "id": f"{img_id}__{neg_c}",
                "image_id": img_id,
                "image_path": str(img_path),
                "images": [str(img_path)],
                "width": w,
                "height": h,
                "concept": neg_c,
                "is_negative": True,
                "num_instances": 0,
                "ground_truth": [],
            }
        )

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return jsonl_path


def run_self_test() -> None:
    """Offline end-to-end self-test covering all 8 tasks, Arrow uniformity, and reward scoring."""
    with tempfile.TemporaryDirectory(prefix="mt_vision_selftest_") as tmp:
        tmp_dir = Path(tmp)
        sam3_train = _make_offline_sam3_fixture(tmp_dir, "train", n_images=6, seed=101)
        sam3_val = _make_offline_sam3_fixture(tmp_dir, "val", n_images=4, seed=202)
        out_dir = tmp_dir / "multitask_vision"

        train_counts = {t: 4 for t in ALL_TASKS}
        val_counts = {t: 2 for t in ALL_TASKS}

        train_rows, val_rows = build_all_splits(
            sam3_train_path=sam3_train,
            sam3_val_path=sam3_val,
            openimages_dir=None,
            output_dir=out_dir,
            train_counts=train_counts,
            val_counts=val_counts,
            seed=42,
            offline_synthetic=True,
        )

        tr_stats = validate_dataset_rows(train_rows, check_perfect_score=True)
        va_stats = validate_dataset_rows(val_rows, check_perfect_score=True)

        for t in ALL_TASKS:
            assert tr_stats.get(t) == 4, f"Expected 4 train rows for {t}, got {tr_stats.get(t)}"
            assert va_stats.get(t) == 2, f"Expected 2 val rows for {t}, got {va_stats.get(t)}"

        # Check disjoint image paths between train and val
        train_imgs = {p for r in train_rows for p in r["images"]}
        val_imgs = {p for r in val_rows for p in r["images"]}
        assert train_imgs.isdisjoint(val_imgs), f"Train/val image overlap detected: {train_imgs & val_imgs}"

        # Check JSONL files exist and parse cleanly
        train_jsonl = out_dir / "train.jsonl"
        val_jsonl = out_dir / "val.jsonl"
        assert train_jsonl.exists() and val_jsonl.exists()

        # Verify uniform schema keys across every row (Arrow/PyArrow JSONL compatibility)
        expected_keys = {"id", "task", "split", "images", "messages", "ground_truth_json", "meta_json"}
        for p in (train_jsonl, val_jsonl):
            for line in p.read_text(encoding="utf-8").splitlines():
                obj = json.loads(line)
                assert set(obj.keys()) == expected_keys, f"Schema drift: {set(obj.keys())}"

        # Optional PyArrow JSONL load check if pyarrow is installed
        try:
            import pyarrow.json as pa_json

            pa_train = pa_json.read_json(str(train_jsonl))
            pa_val = pa_json.read_json(str(val_jsonl))
            assert pa_train.num_rows == len(train_rows)
            assert pa_val.num_rows == len(val_rows)
        except ImportError:
            pass

        print(
            f"[build_multitask_dataset] self-test PASSED: "
            f"{len(train_rows)} train + {len(val_rows)} val rows across all 8 tasks "
            f"(0 overlaps, 100% GT self-score=1.0, Arrow-uniform schema verified)"
        )


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def build_all_splits(
    *,
    sam3_train_path: Path | None,
    sam3_val_path: Path | None,
    openimages_dir: Path | None,
    output_dir: Path,
    train_counts: dict[str, int],
    val_counts: dict[str, int],
    seed: int = 42,
    pose_score_threshold: float = 0.75,
    pose_batch_size: int = 8,
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
    depth_batch_size: int = 8,
    offline_synthetic: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate all 8 tasks for both train and val splits and write JSONL + summary.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images_out_dir = output_dir / "images"
    images_out_dir.mkdir(parents=True, exist_ok=True)

    sam3_train = _load_sam3_rows(sam3_train_path, openimages_dir=openimages_dir, split="train")
    sam3_val = _load_sam3_rows(sam3_val_path, openimages_dir=openimages_dir, split="val")

    val_image_ids = {str(r.get("image_id") or Path(r["image_path"]).stem) for r in sam3_val}
    # Ensure zero leakage of val image IDs into train
    sam3_train = [
        r for r in sam3_train if str(r.get("image_id") or Path(r["image_path"]).stem) not in val_image_ids
    ]

    train_bg_paths = sorted({r["image_path"] for r in sam3_train})
    val_bg_paths = sorted({r["image_path"] for r in sam3_val})

    splits_data: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}

    for split_name, sam3_rows, bg_paths, counts, seed_offset in (
        ("train", sam3_train, train_bg_paths, train_counts, 100_000),
        ("val", sam3_val, val_bg_paths, val_counts, 900_000),
    ):
        s_base = seed + seed_offset
        all_rows: list[dict[str, Any]] = []

        if counts.get("referring_seg", 0) > 0:
            all_rows.extend(
                build_referring_seg_split(
                    sam3_rows, split=split_name, target_count=counts["referring_seg"], seed=s_base + 1
                )
            )
        if counts.get("pointing_count", 0) > 0:
            all_rows.extend(
                build_pointing_count_split(
                    sam3_rows, split=split_name, target_count=counts["pointing_count"], seed=s_base + 2
                )
            )
        if counts.get("pose_keypoints", 0) > 0:
            all_rows.extend(
                build_pose_keypoints_split(
                    sam3_rows,
                    openimages_dir=openimages_dir,
                    images_out_dir=images_out_dir,
                    split=split_name,
                    target_count=counts["pose_keypoints"],
                    seed=s_base + 3,
                    score_threshold=pose_score_threshold,
                    batch_size=pose_batch_size,
                    offline_synthetic=offline_synthetic,
                    exclude_image_ids=val_image_ids if split_name == "train" else None,
                )
            )
        if counts.get("depth_3d", 0) > 0:
            all_rows.extend(
                build_depth_3d_split(
                    sam3_rows,
                    images_out_dir=images_out_dir,
                    split=split_name,
                    target_count=counts["depth_3d"],
                    seed=s_base + 4,
                    model_id=depth_model_id,
                    batch_size=depth_batch_size,
                    offline_synthetic=offline_synthetic,
                )
            )
        if counts.get("gui_grounding", 0) > 0:
            all_rows.extend(
                build_gui_grounding_split(
                    images_out_dir=images_out_dir,
                    split=split_name,
                    target_count=counts["gui_grounding"],
                    seed=s_base + 5,
                )
            )
        if counts.get("doc_ocr_diagram", 0) > 0:
            all_rows.extend(
                build_doc_ocr_split(
                    images_out_dir=images_out_dir,
                    split=split_name,
                    target_count=counts["doc_ocr_diagram"],
                    seed=s_base + 6,
                )
            )
        if counts.get("video_tracking", 0) > 0:
            all_rows.extend(
                build_video_tracking_split(
                    bg_image_paths=bg_paths,
                    images_out_dir=images_out_dir,
                    split=split_name,
                    target_count=counts["video_tracking"],
                    seed=s_base + 7,
                )
            )
        if counts.get("open_vocab_seg", 0) > 0:
            all_rows.extend(
                build_open_vocab_seg_split(
                    sam3_rows, split=split_name, target_count=counts["open_vocab_seg"], seed=s_base + 8
                )
            )

        rng_shuf = random.Random(s_base + 99)
        rng_shuf.shuffle(all_rows)
        splits_data[split_name] = all_rows

    train_rows = splits_data["train"]
    val_rows = splits_data["val"]

    train_stats = validate_dataset_rows(train_rows, check_perfect_score=offline_synthetic)
    val_stats = validate_dataset_rows(val_rows, check_perfect_score=True)

    train_jsonl = output_dir / "train.jsonl"
    val_jsonl = output_dir / "val.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with val_jsonl.open("w", encoding="utf-8") as f:
        for row in val_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "train_per_task": train_stats,
        "val_per_task": val_stats,
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "images_dir": str(images_out_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return train_rows, val_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified 8-task Halo VLM SFT vision dataset (train.jsonl + val.jsonl)"
    )
    parser.add_argument("--sam3-train", type=Path, default=Path("/mnt/halo/data/generated/sam3_seg_train.jsonl"))
    parser.add_argument("--sam3-val", type=Path, default=Path("/mnt/halo/data/generated/sam3_seg_val.jsonl"))
    parser.add_argument("--openimages-dir", type=Path, default=Path("/mnt/halo/data/openimages/images"))
    parser.add_argument("--output-dir", type=Path, default=Path("/mnt/halo/data/multitask_vision"))
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--train-referring", type=int, default=320)
    parser.add_argument("--train-pointing", type=int, default=320)
    parser.add_argument("--train-pose", type=int, default=300)
    parser.add_argument("--train-depth", type=int, default=300)
    parser.add_argument("--train-gui", type=int, default=350)
    parser.add_argument("--train-doc", type=int, default=350)
    parser.add_argument("--train-video", type=int, default=350)
    parser.add_argument("--train-open-vocab", type=int, default=300)
    parser.add_argument("--val-per-task", type=int, default=12)

    parser.add_argument("--pose-score-threshold", type=float, default=0.75)
    parser.add_argument("--pose-batch-size", type=int, default=8)
    parser.add_argument("--depth-model-id", type=str, default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--depth-batch-size", type=int, default=8)
    parser.add_argument("--offline-synthetic", action="store_true", help="Use synthetic fallback for pose & depth")

    parser.add_argument("--hf-repo-id", type=str, default=None, help="Optional HF dataset repo to push to")
    parser.add_argument("--hf-private", action="store_true", default=False)
    parser.add_argument("--self-test", action="store_true", help="Run offline end-to-end self-test")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    train_counts = {
        "referring_seg": args.train_referring,
        "pointing_count": args.train_pointing,
        "pose_keypoints": args.train_pose,
        "depth_3d": args.train_depth,
        "gui_grounding": args.train_gui,
        "doc_ocr_diagram": args.train_doc,
        "video_tracking": args.train_video,
        "open_vocab_seg": args.train_open_vocab,
    }
    val_counts = {t: args.val_per_task for t in ALL_TASKS}

    train_rows, val_rows = build_all_splits(
        sam3_train_path=args.sam3_train,
        sam3_val_path=args.sam3_val,
        openimages_dir=args.openimages_dir,
        output_dir=args.output_dir,
        train_counts=train_counts,
        val_counts=val_counts,
        seed=args.seed,
        pose_score_threshold=args.pose_score_threshold,
        pose_batch_size=args.pose_batch_size,
        depth_model_id=args.depth_model_id,
        depth_batch_size=args.depth_batch_size,
        offline_synthetic=args.offline_synthetic,
    )

    summary_path = args.output_dir / "summary.json"
    print("\nMulti-task dataset summary:")
    print(summary_path.read_text(encoding="utf-8"))

    if args.hf_repo_id:
        push_multitask_to_hub(
            train_rows,
            val_rows,
            hf_repo_id=args.hf_repo_id,
            private=args.hf_private,
        )


if __name__ == "__main__":
    main()
