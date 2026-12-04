#!/usr/bin/env python3
"""
3-Panel Side-by-Side Real-Inference Comparison Renderer for Multi-Task Gemma 4 Vision.

Reads a real evaluation JSON produced by `scripts/vision/eval_multitask_vision.py`
(`--eval-json`) and renders crisp 3-panel comparison PNGs:
    [ 1. Ground Truth ]  |  [ 2. Base google/gemma-4-E4B-it ]  |  [ 3. Multi-Task Fine-Tuned Gemma 4 ]

for the best held-out example of each of the 7 new CV tasks:
  1. referring_seg     - Polygons, bounding boxes, and referring labels
  2. pointing_count    - Numbered center points with reading-order badges and count
  3. pose_keypoints    - COCO-17 skeletons, bounding boxes, and visible keypoints
  4. gui_grounding     - UI click crosshairs, bullseye targets, and element boxes
  5. depth_3d          - Depth-ranked 2D/3D boxes, meter labels, and front/behind relations
  6. doc_ocr_diagram   - Color-coded table/figure/text polygons and transcribed text
  7. video_tracking    - 3-frame horizontal tracking strips with track-ID-colored polygons

Displays exact computed rewards in every panel header and clear badges when Base outputs
invalid JSON or misses targets.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# Ensure repo root is importable when executed directly.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vision import unified_multitask  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Theme Palette (dark slate editorial card)
# ---------------------------------------------------------------------------

SEVEN_CV_TASKS: list[str] = [
    "referring_seg",
    "pointing_count",
    "pose_keypoints",
    "gui_grounding",
    "depth_3d",
    "doc_ocr_diagram",
    "video_tracking",
]

TASK_TITLES: dict[str, str] = {
    "referring_seg": "Referring & Reasoning Segmentation",
    "pointing_count": "Pointing & Object Counting",
    "pose_keypoints": "Pose & Keypoint Estimation",
    "gui_grounding": "GUI & Screen Grounding",
    "depth_3d": "Relative Depth & 3D Boxes",
    "doc_ocr_diagram": "Grounded Document OCR & Diagrams",
    "video_tracking": "Multi-Frame Video Instance Tracking",
    "open_vocab_seg": "Open-Vocabulary Segmentation",
}

BG_CARD = (13, 17, 23)
BG_HEADER = (22, 27, 34)
BG_PANEL_HDR = (28, 34, 44)
BG_FOOTER = (16, 21, 28)
BORDER_SUBTLE = (48, 54, 61)
TEXT_PRIMARY = (240, 246, 252)
TEXT_SECONDARY = (158, 167, 179)
TEXT_CODE = (165, 214, 255)

ACCENT_EMERALD = (46, 204, 113)
ACCENT_CYAN = (56, 189, 248)
ACCENT_AMBER = (245, 158, 11)
ACCENT_CORAL = (244, 63, 94)
ACCENT_PURPLE = (168, 85, 247)
ACCENT_INDIGO = (99, 102, 241)
ACCENT_LIME = (132, 204, 22)

OVERLAY_PALETTE: list[tuple[int, int, int]] = [
    (46, 204, 113),   # emerald
    (56, 189, 248),   # cyan
    (245, 158, 11),   # amber
    (244, 63, 94),    # coral
    (168, 85, 247),   # purple
    (132, 204, 22),   # lime
    (236, 72, 153),   # pink
]

COCO_SKELETON_EDGES: list[tuple[str, str, tuple[int, int, int]]] = [
    ("nose", "left_eye", ACCENT_CYAN),
    ("nose", "right_eye", ACCENT_CYAN),
    ("left_eye", "left_ear", ACCENT_CYAN),
    ("right_eye", "right_ear", ACCENT_CYAN),
    ("left_shoulder", "right_shoulder", ACCENT_EMERALD),
    ("left_shoulder", "left_elbow", ACCENT_AMBER),
    ("left_elbow", "left_wrist", ACCENT_AMBER),
    ("right_shoulder", "right_elbow", ACCENT_CORAL),
    ("right_elbow", "right_wrist", ACCENT_CORAL),
    ("left_shoulder", "left_hip", ACCENT_EMERALD),
    ("right_shoulder", "right_hip", ACCENT_EMERALD),
    ("left_hip", "right_hip", ACCENT_EMERALD),
    ("left_hip", "left_knee", ACCENT_PURPLE),
    ("left_knee", "left_ankle", ACCENT_PURPLE),
    ("right_hip", "right_knee", ACCENT_INDIGO),
    ("right_knee", "right_ankle", ACCENT_INDIGO),
]

OCR_TYPE_COLORS: dict[str, tuple[int, int, int]] = {
    "table": ACCENT_AMBER,
    "figure": ACCENT_PURPLE,
    "text": ACCENT_CYAN,
}


# ---------------------------------------------------------------------------
# Font & Drawing Primitives
# ---------------------------------------------------------------------------


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[tuple[str, int]] = []
    if mono:
        candidates = [
            ("/System/Library/Fonts/SFNSMono.ttf", 0),
            ("/System/Library/Fonts/Menlo.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
        ]
    elif bold:
        candidates = [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("/System/Library/Fonts/SFNS.ttf", 0),
            ("/System/Library/Fonts/Helvetica.ttc", 1),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ]
    else:
        candidates = [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/System/Library/Fonts/SFNS.ttf", 0),
            ("/System/Library/Fonts/Helvetica.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ]
    for path, idx in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    font: ImageFont.ImageFont,
    fill: tuple[int, ...],
    text_color: tuple[int, int, int] = TEXT_PRIMARY,
    outline: tuple[int, ...] | None = None,
    pad_x: int = 10,
    pad_y: int = 4,
    radius: int = 8,
) -> tuple[int, int, int, int]:
    tw, th = _text_size(draw, text, font)
    x0, y0 = xy
    x1, y1 = x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=outline, width=1 if outline else 0)
    draw.text((x0 + pad_x, y0 + pad_y - 1), text, font=font, fill=text_color)
    return (x0, y0, x1, y1)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    fill: tuple[int, ...],
    width: int = 2,
    dash_len: float = 8.0,
    gap_len: float = 5.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_len)
        draw.line([(x0 + dx * pos, y0 + dy * pos), (x0 + dx * end, y0 + dy * end)], fill=fill, width=width)
        pos += dash_len + gap_len


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    *,
    fill: tuple[int, ...],
    width: int = 2,
) -> None:
    x0, y0, x1, y1 = box
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for i in range(4):
        _draw_dashed_line(draw, pts[i], pts[(i + 1) % 4], fill=fill, width=width)


def _norm_to_px(y: float, x: float, w: int, h: int) -> tuple[float, float]:
    px = max(0.0, min(float(w - 1), float(x) * w / 1000.0))
    py = max(0.0, min(float(h - 1), float(y) * h / 1000.0))
    return (px, py)


def _norm_poly_to_px(poly: Any, w: int, h: int) -> list[tuple[float, float]]:
    if not isinstance(poly, list):
        return []
    pts: list[tuple[float, float]] = []
    for pt in poly:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                pts.append(_norm_to_px(float(pt[0]), float(pt[1]), w, h))
            except (TypeError, ValueError):
                continue
    return pts


def _norm_box_to_px(box: Any, w: int, h: int) -> tuple[float, float, float, float] | None:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        ymin, xmin, ymax, xmax = [float(v) for v in box[:4]]
    except (TypeError, ValueError):
        return None
    x0, y0 = _norm_to_px(ymin, xmin, w, h)
    x1, y1 = _norm_to_px(ymax, xmax, w, h)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def _truncate(text: str, max_len: int) -> str:
    clean = " ".join(str(text).split())
    return clean if len(clean) <= max_len else clean[: max_len - 1] + "…"


# ---------------------------------------------------------------------------
# Robust JSON Extraction for Predictions
# ---------------------------------------------------------------------------


def _extract_json_payload(raw: Any, expect_type: str) -> tuple[Any | None, bool]:
    """
    Parse a prediction (str or already-decoded JSON object/list).
    Returns `(parsed_value, is_valid_json)`.
    `expect_type` is `"list"` or `"dict"`.
    """
    if expect_type == "list" and isinstance(raw, list):
        return raw, True
    if expect_type == "dict" and isinstance(raw, dict):
        return raw, True

    text = str(raw or "").strip()
    if not text:
        return None, False

    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = [text]
    if fence:
        candidates.insert(0, fence.group(1).strip())

    open_ch, close_ch = ("[", "]") if expect_type == "list" else ("{", "}")
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if (expect_type == "list" and isinstance(obj, list)) or (expect_type == "dict" and isinstance(obj, dict)):
                return obj, True
        except Exception:
            pass
        s = cand.find(open_ch)
        e = cand.rfind(close_ch)
        if s != -1 and e != -1 and e > s:
            try:
                obj = json.loads(cand[s : e + 1])
                if (expect_type == "list" and isinstance(obj, list)) or (expect_type == "dict" and isinstance(obj, dict)):
                    return obj, True
            except Exception:
                pass
    return None, False


# ---------------------------------------------------------------------------
# Image Resolution & Resizing
# ---------------------------------------------------------------------------


def _resolve_image_path(raw_path: str, images_dir: Path | None) -> Path | None:
    p = Path(raw_path)
    if p.exists():
        return p
    if images_dir is not None:
        direct = images_dir / p.name
        if direct.exists():
            return direct
        # Search nested subdirectories if needed (e.g., images/gui/...)
        matches = list(images_dir.rglob(p.name))
        if matches:
            return matches[0]
    return None


def _load_images_for_example(image_paths: list[str], images_dir: Path | None) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    for raw in image_paths:
        resolved = _resolve_image_path(raw, images_dir)
        if resolved is None:
            raise FileNotFoundError(f"Could not find image {raw!r} (images_dir={images_dir})")
        with Image.open(resolved) as im:
            imgs.append(im.convert("RGB"))
    return imgs


def _fit_image(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize image preserving aspect ratio, letterboxed onto a dark canvas of exact `(target_w, target_h)`?
    Actually, to keep [0, 1000] overlays aligned with image pixels, resize directly to `(target_w, new_h)`
    matching aspect ratio capped at `target_h`."""
    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (target_w, target_h), (24, 28, 36))
    scale = min(target_w / w, target_h / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# Task-Specific Overlay Drawers (operate directly on a PIL RGB image copy)
# ---------------------------------------------------------------------------


def _draw_status_badge_on_image(
    img: Image.Image,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
) -> Image.Image:
    """Draw a semi-transparent center warning banner when Base outputs invalid JSON or misses."""
    base = img.convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    w, h = base.size

    # Slight dim
    draw.rectangle([0, 0, w, h], fill=(10, 14, 20, 120))

    f_title = _load_font(max(16, min(22, w // 24)), bold=True)
    f_sub = _load_font(max(12, min(15, w // 36)), mono=True)
    tw, th = _text_size(draw, title, f_title)
    sub_clean = _truncate(subtitle, 46)
    sw, sh = _text_size(draw, sub_clean, f_sub) if sub_clean else (0, 0)

    box_w = min(w - 24, max(tw, sw) + 36)
    box_h = th + (sh + 10 if sub_clean else 0) + 28
    x0 = (w - box_w) // 2
    y0 = (h - box_h) // 2
    draw.rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + box_h],
        radius=12,
        fill=(18, 22, 30, 235),
        outline=(*accent, 255),
        width=2,
    )
    draw.text((x0 + (box_w - tw) // 2, y0 + 12), title, font=f_title, fill=accent)
    if sub_clean:
        draw.text((x0 + (box_w - sw) // 2, y0 + 12 + th + 8), sub_clean, font=f_sub, fill=TEXT_SECONDARY)

    return Image.alpha_composite(base, ov).convert("RGB")


def _draw_referring_seg(img: Image.Image, payload: Any) -> tuple[Image.Image, int]:
    base = img.convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    w, h = base.size
    font = _load_font(13, bold=True)

    items = payload if isinstance(payload, list) else []
    drawn = 0
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        color = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]
        pts = _norm_poly_to_px(item.get("polygon"), w, h)
        if len(pts) >= 3:
            draw.polygon(pts, fill=(*color, 85), outline=(*color, 255))
            draw.line(pts + [pts[0]], fill=(*color, 255), width=3)
            drawn += 1
        box = _norm_box_to_px(item.get("box_2d"), w, h)
        if box is not None:
            _draw_dashed_rect(draw, box, fill=(*color, 220), width=2)
            if len(pts) < 3:
                drawn += 1
        label = str(item.get("label", "")).strip()
        if label and (box is not None or pts):
            lx = int(box[0] if box else pts[0][0])
            ly = max(4, int((box[1] if box else pts[0][1]) - 24))
            _draw_pill(draw, (lx, ly), _truncate(label, 24), font=font, fill=(*color, 225), text_color=(10, 14, 20), pad_x=7, pad_y=3, radius=6)

    return Image.alpha_composite(base, ov).convert("RGB"), drawn


def _draw_pointing_count(img: Image.Image, payload: Any) -> tuple[Image.Image, int]:
    base = img.convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    w, h = base.size
    font_num = _load_font(13, bold=True)
    font_pill = _load_font(14, bold=True)

    if not isinstance(payload, dict):
        return img.copy(), 0
    raw_pts = payload.get("points") if isinstance(payload.get("points"), list) else []
    label = str(payload.get("label", "object"))
    count = payload.get("count", len(raw_pts))

    drawn = 0
    r = max(11, min(16, min(w, h) // 36))
    for idx, pt in enumerate(raw_pts, start=1):
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        try:
            px, py = _norm_to_px(float(pt[0]), float(pt[1]), w, h)
        except (TypeError, ValueError):
            continue
        color = OVERLAY_PALETTE[(idx - 1) % len(OVERLAY_PALETTE)]
        # Outer white halo + colored circle
        draw.ellipse([px - r - 3, py - r - 3, px + r + 3, py + r + 3], fill=(255, 255, 255, 230))
        draw.ellipse([px - r, py - r, px + r, py + r], fill=(*color, 245), outline=(13, 17, 23, 255), width=2)
        num_s = str(idx)
        tw, th = _text_size(draw, num_s, font_num)
        draw.text((px - tw / 2, py - th / 2 - 1), num_s, font=font_num, fill=(10, 14, 20))
        drawn += 1

    _draw_pill(
        draw,
        (10, 10),
        f"{_truncate(label, 20)} | count={count} (pts={drawn})",
        font=font_pill,
        fill=(13, 17, 23, 225),
        outline=ACCENT_CYAN,
        text_color=TEXT_PRIMARY,
    )
    return Image.alpha_composite(base, ov).convert("RGB"), drawn


def _draw_pose_keypoints(img: Image.Image, payload: Any) -> tuple[Image.Image, int]:
    base = img.convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    w, h = base.size
    font = _load_font(12, bold=True)

    items = payload if isinstance(payload, list) else []
    drawn = 0
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        color = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]
        box = _norm_box_to_px(item.get("box_2d"), w, h)
        if box is not None:
            _draw_dashed_rect(draw, box, fill=(*color, 210), width=2)

        kps_raw = item.get("keypoints")
        if not isinstance(kps_raw, dict):
            continue
        kp_px: dict[str, tuple[float, float]] = {}
        for kname, coord in kps_raw.items():
            if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                try:
                    kp_px[str(kname)] = _norm_to_px(float(coord[0]), float(coord[1]), w, h)
                except (TypeError, ValueError):
                    continue

        # Draw skeleton limbs
        for a, b, edge_color in COCO_SKELETON_EDGES:
            if a in kp_px and b in kp_px:
                draw.line([kp_px[a], kp_px[b]], fill=(*edge_color, 240), width=4)

        # Draw keypoint joints
        for kname, (px, py) in kp_px.items():
            r = 5
            draw.ellipse([px - r - 1, py - r - 1, px + r + 1, py + r + 1], fill=(255, 255, 255, 240))
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(*color, 255))

        if kp_px or box is not None:
            drawn += 1
            if box is not None:
                _draw_pill(
                    draw,
                    (int(box[0]), max(4, int(box[1]) - 22)),
                    f"{item.get('label', 'person')} ({len(kp_px)} kps)",
                    font=font,
                    fill=(13, 17, 23, 220),
                    outline=color,
                    pad_x=6,
                    pad_y=2,
                    radius=6,
                )

    return Image.alpha_composite(base, ov).convert("RGB"), drawn


def _draw_gui_grounding(img: Image.Image, payload: Any) -> tuple[Image.Image, int]:
    base = img.convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    w, h = base.size
    font = _load_font(13, bold=True)

    if not isinstance(payload, dict):
        return img.copy(), 0

    drawn = 0
    box = _norm_box_to_px(payload.get("box_2d"), w, h)
    if box is not None:
        draw.rectangle(box, fill=(*ACCENT_CYAN, 55), outline=(*ACCENT_CYAN, 255), width=3)
        drawn += 1

    pt = payload.get("point")
    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
        try:
            px, py = _norm_to_px(float(pt[0]), float(pt[1]), w, h)
            # Crosshair + bullseye
            arm = 20
            draw.line([(px - arm, py), (px + arm, py)], fill=(*ACCENT_CORAL, 255), width=3)
            draw.line([(px, py - arm), (px, py + arm)], fill=(*ACCENT_CORAL, 255), width=3)
            draw.ellipse([px - 12, py - 12, px + 12, py + 12], outline=(*ACCENT_CORAL, 255), width=3)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 255, 255, 255), outline=(*ACCENT_CORAL, 255), width=2)
            drawn += 1
        except (TypeError, ValueError):
            pass

    elem = str(payload.get("element", "")).strip()
    if elem and drawn > 0:
        lx = int(box[0]) if box is not None else 12
        ly = max(8, int(box[1] - 26)) if box is not None else 12
        _draw_pill(draw, (lx, ly), _truncate(elem, 28), font=font, fill=(13, 17, 23, 230), outline=ACCENT_CYAN, pad_x=8, pad_y=3)

    return Image.alpha_composite(base, ov).convert("RGB"), drawn


def _draw_depth_3d(img: Image.Image, payload: Any) -> tuple[Image.Image, int]:
    base = img.convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    w, h = base.size
    font = _load_font(12, bold=True)
    font_rel = _load_font(12, mono=True)

    if not isinstance(payload, dict):
        return img.copy(), 0

    objects = payload.get("objects") if isinstance(payload.get("objects"), list) else []
    relations = payload.get("relations") if isinstance(payload.get("relations"), list) else []

    # Sort by depth_m ascending (nearest first)
    valid_objs = [o for o in objects if isinstance(o, dict)]
    valid_objs.sort(key=lambda o: float(o.get("depth_m", 999.0)) if isinstance(o.get("depth_m"), (int, float)) else 999.0)

    drawn = 0
    for rank, obj in enumerate(valid_objs, start=1):
        color = OVERLAY_PALETTE[(rank - 1) % len(OVERLAY_PALETTE)]
        box = _norm_box_to_px(obj.get("box_2d"), w, h)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        # Front face
        draw.rectangle([x0, y0, x1, y1], fill=(*color, 45), outline=(*color, 255), width=3)
        # Subtle 3D back-face perspective wireframe using yaw/depth
        box_3d = obj.get("box_3d")
        yaw = float(box_3d[6]) if isinstance(box_3d, list) and len(box_3d) >= 7 and isinstance(box_3d[6], (int, float)) else 0.0
        off_x = int(max(-24, min(24, 14 * math.cos(yaw) + 10)))
        off_y = -12
        bx0, by0, bx1, by1 = x0 + off_x, y0 + off_y, x1 + off_x, y1 + off_y
        _draw_dashed_rect(draw, (bx0, by0, bx1, by1), fill=(*color, 180), width=2)
        for (fx, fy), (rx, ry) in [
            ((x0, y0), (bx0, by0)),
            ((x1, y0), (bx1, by0)),
            ((x0, y1), (bx0, by1)),
            ((x1, y1), (bx1, by1)),
        ]:
            draw.line([(fx, fy), (rx, ry)], fill=(*color, 175), width=2)

        depth_val = obj.get("depth_m")
        depth_str = f"{float(depth_val):.2f}m" if isinstance(depth_val, (int, float)) else "?"
        lbl = f"#{rank} {_truncate(str(obj.get('label', 'obj')), 14)} ({depth_str})"
        _draw_pill(draw, (int(x0), max(4, int(y0) - 24)), lbl, font=font, fill=(13, 17, 23, 230), outline=color, pad_x=6, pad_y=2, radius=6)
        drawn += 1

    # Draw relation chips along bottom
    if relations:
        rel_strs = [
            f"{r.get('front', '?')} < {r.get('behind', '?')}"
            for r in relations[:3]
            if isinstance(r, dict)
        ]
        if rel_strs:
            _draw_pill(
                draw,
                (8, max(8, h - 30)),
                "Depth: " + "  |  ".join(rel_strs),
                font=font_rel,
                fill=(13, 17, 23, 230),
                outline=ACCENT_AMBER,
                pad_x=8,
                pad_y=3,
            )

    return Image.alpha_composite(base, ov).convert("RGB"), drawn


def _draw_doc_ocr_diagram(img: Image.Image, payload: Any) -> tuple[Image.Image, int]:
    base = img.convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    w, h = base.size
    font = _load_font(11, bold=True)

    items = payload if isinstance(payload, list) else []
    drawn = 0
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        rtype = str(item.get("type", "text")).lower()
        color = OCR_TYPE_COLORS.get(rtype, ACCENT_CYAN)
        pts = _norm_poly_to_px(item.get("polygon"), w, h)
        if len(pts) >= 3:
            draw.polygon(pts, fill=(*color, 55), outline=(*color, 255))
            draw.line(pts + [pts[0]], fill=(*color, 255), width=2)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            txt = _truncate(str(item.get("text", "")), 22)
            tag = f"{idx}:{rtype.upper()} {txt}".strip()
            _draw_pill(
                draw,
                (int(min(xs)), max(2, int(min(ys)) - 20)),
                tag,
                font=font,
                fill=(13, 17, 23, 225),
                outline=color,
                pad_x=5,
                pad_y=2,
                radius=5,
            )
            drawn += 1

    return Image.alpha_composite(base, ov).convert("RGB"), drawn


def _draw_video_tracking_strip(frames: list[Image.Image], payload: Any, panel_w: int, frame_h: int) -> tuple[Image.Image, int]:
    """Render a 3-frame horizontal strip with track-ID-colored polygons across frames."""
    n_frames = max(1, len(frames))
    gap = 6
    fw = max(120, (panel_w - gap * (n_frames - 1)) // n_frames)
    fh = frame_h

    items = payload if isinstance(payload, list) else []
    # Assign stable colors per track_id
    track_colors: dict[str, tuple[int, int, int]] = {}
    for item in items:
        if isinstance(item, dict) and item.get("track_id") is not None:
            tid = str(item["track_id"])
            if tid not in track_colors:
                track_colors[tid] = OVERLAY_PALETTE[len(track_colors) % len(OVERLAY_PALETTE)]

    strip = Image.new("RGB", (fw * n_frames + gap * (n_frames - 1), fh), BG_CARD)
    font_f = _load_font(12, bold=True)
    font_t = _load_font(11, bold=True)
    total_drawn = 0

    for f_idx, frame in enumerate(frames):
        resized = frame.resize((fw, fh), Image.Resampling.LANCZOS).convert("RGBA")
        ov = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)

        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                item_fidx = int(item.get("frame_idx", -1))
            except (TypeError, ValueError):
                continue
            if item_fidx != f_idx:
                continue
            tid = str(item.get("track_id", "trk"))
            color = track_colors.get(tid, ACCENT_EMERALD)
            pts = _norm_poly_to_px(item.get("polygon"), fw, fh)
            if len(pts) >= 3:
                draw.polygon(pts, fill=(*color, 90), outline=(*color, 255))
                draw.line(pts + [pts[0]], fill=(*color, 255), width=2)
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                _draw_pill(
                    draw,
                    (int(min(xs)), max(24, int(min(ys)) - 18)),
                    _truncate(tid, 12),
                    font=font_t,
                    fill=(*color, 230),
                    text_color=(10, 14, 20),
                    pad_x=4,
                    pad_y=1,
                    radius=4,
                )
                total_drawn += 1

        _draw_pill(draw, (6, 6), f"Frame {f_idx}", font=font_f, fill=(13, 17, 23, 220), outline=BORDER_SUBTLE, pad_x=6, pad_y=2, radius=5)
        composed = Image.alpha_composite(resized, ov).convert("RGB")
        strip.paste(composed, (f_idx * (fw + gap), 0))

    return strip, total_drawn


# ---------------------------------------------------------------------------
# Panel & 3-Panel Card Assembly
# ---------------------------------------------------------------------------


def _expect_json_type(task: str) -> str:
    return "dict" if task in ("pointing_count", "gui_grounding", "depth_3d") else "list"


def _render_single_panel_image(
    task: str,
    images: list[Image.Image],
    raw_payload: Any,
    *,
    is_gt: bool,
    panel_w: int,
    panel_h: int,
) -> tuple[Image.Image, str]:
    """Render annotated image for one panel and return `(pil_image, status_badge_text)`."""
    expect_type = _expect_json_type(task)
    parsed, is_valid = _extract_json_payload(raw_payload, expect_type)

    if task == "video_tracking":
        canvas, drawn = _draw_video_tracking_strip(images, parsed if is_valid else [], panel_w, panel_h)
    else:
        fitted = _fit_image(images[0], panel_w, panel_h)
        if not is_valid:
            canvas, drawn = fitted, 0
        elif task in ("referring_seg", "open_vocab_seg"):
            canvas, drawn = _draw_referring_seg(fitted, parsed)
        elif task == "pointing_count":
            canvas, drawn = _draw_pointing_count(fitted, parsed)
        elif task == "pose_keypoints":
            canvas, drawn = _draw_pose_keypoints(fitted, parsed)
        elif task == "gui_grounding":
            canvas, drawn = _draw_gui_grounding(fitted, parsed)
        elif task == "depth_3d":
            canvas, drawn = _draw_depth_3d(fitted, parsed)
        elif task == "doc_ocr_diagram":
            canvas, drawn = _draw_doc_ocr_diagram(fitted, parsed)
        else:
            canvas, drawn = fitted, 0

    if not is_gt and not is_valid:
        canvas = _draw_status_badge_on_image(
            canvas,
            "INVALID JSON",
            str(raw_payload or "(empty output)"),
            ACCENT_CORAL,
        )
        return canvas, "INVALID JSON"

    if not is_gt and drawn == 0:
        canvas = _draw_status_badge_on_image(
            canvas,
            "NO PREDICTIONS / MISS",
            str(raw_payload or "[]"),
            ACCENT_AMBER,
        )
        return canvas, "MISS (0 preds)"

    return canvas, "GROUND TRUTH" if is_gt else f"VALID JSON ({drawn})"


def _format_submetric_summary(task: str, metrics: dict[str, Any]) -> str:
    if not metrics:
        return ""
    priority: dict[str, list[tuple[str, str]]] = {
        "referring_seg": [("r_iou", "IoU"), ("r_count", "Cnt")],
        "open_vocab_seg": [("r_iou", "IoU"), ("r_count", "Cnt")],
        "pointing_count": [("r_point", "Pt"), ("r_count", "Cnt")],
        "pose_keypoints": [("r_oks", "OKS"), ("r_box_iou", "Box")],
        "gui_grounding": [("r_hit", "Hit"), ("r_box_iou", "Box")],
        "depth_3d": [("r_depth_rank", "Rank"), ("r_3d_iou", "3D")],
        "doc_ocr_diagram": [("r_anls", "ANLS"), ("r_poly_iou", "Poly")],
        "video_tracking": [("r_miou", "mIoU"), ("r_id_consistency", "ID")],
    }
    parts: list[str] = []
    for k, label in priority.get(task, []):
        if k in metrics:
            parts.append(f"{label}={float(metrics[k]):.2f}")
    return "  ".join(parts)


def render_three_panel_comparison(
    task: str,
    *,
    example_id: str,
    prompt: str,
    images: list[Image.Image],
    gt_payload: Any,
    base_entry: dict[str, Any] | None,
    tuned_entry: dict[str, Any],
    base_label: str = "Base google/gemma-4-E4B-it",
    tuned_label: str = "Multi-Task Fine-Tuned Gemma 4",
) -> Image.Image:
    """Compose a publication-grade 3-panel comparison PNG for one held-out example."""
    panel_w = 560 if task != "video_tracking" else 640
    panel_h = 390 if task != "video_tracking" else 220

    gt_img, gt_status = _render_single_panel_image(task, images, gt_payload, is_gt=True, panel_w=panel_w, panel_h=panel_h)
    base_pred = base_entry.get("prediction", "") if base_entry else ""
    base_img, base_status = _render_single_panel_image(task, images, base_pred, is_gt=False, panel_w=panel_w, panel_h=panel_h)
    tuned_pred = tuned_entry.get("prediction", "")
    tuned_img, tuned_status = _render_single_panel_image(task, images, tuned_pred, is_gt=False, panel_w=panel_w, panel_h=panel_h)

    img_w = max(gt_img.width, base_img.width, tuned_img.width)
    img_h = max(gt_img.height, base_img.height, tuned_img.height)

    pad = 20
    gap = 16
    top_hdr_h = 92
    panel_hdr_h = 64
    panel_ftr_h = 44
    panel_box_w = img_w + 16
    panel_box_h = panel_hdr_h + img_h + panel_ftr_h + 12

    card_w = pad * 2 + panel_box_w * 3 + gap * 2
    card_h = top_hdr_h + pad + panel_box_h + pad

    card = Image.new("RGB", (card_w, card_h), BG_CARD)
    draw = ImageDraw.Draw(card)

    # Top header bar
    draw.rectangle([0, 0, card_w, top_hdr_h], fill=BG_HEADER)
    draw.line([(0, top_hdr_h), (card_w, top_hdr_h)], fill=BORDER_SUBTLE, width=1)

    f_badge = _load_font(14, bold=True)
    f_title = _load_font(22, bold=True)
    f_prompt = _load_font(15, bold=False)
    f_phdr = _load_font(15, bold=True)
    f_pmeta = _load_font(13, mono=True)
    f_code = _load_font(12, mono=True)

    task_title = TASK_TITLES.get(task, task)
    b1 = _draw_pill(draw, (pad, 16), task.upper(), font=f_badge, fill=ACCENT_INDIGO, text_color=TEXT_PRIMARY, pad_x=10, pad_y=4)
    draw.text((b1[2] + 12, 14), f"{task_title}  ·  Held-Out Real Inference", font=f_title, fill=TEXT_PRIMARY)

    base_rew = float(base_entry.get("reward", 0.0)) if base_entry else 0.0
    tuned_rew = float(tuned_entry.get("reward", 0.0))
    delta = tuned_rew - base_rew
    delta_color = ACCENT_EMERALD if delta >= 0 else ACCENT_CORAL
    delta_text = f"Reward Δ {delta:+.3f}  ({base_rew:.3f} → {tuned_rew:.3f})"
    dw, _ = _text_size(draw, delta_text, f_badge)
    _draw_pill(draw, (card_w - pad - dw - 24, 16), delta_text, font=f_badge, fill=(20, 42, 32) if delta >= 0 else (48, 20, 26), outline=delta_color, text_color=delta_color, pad_x=12, pad_y=5)

    draw.text((pad, 54), f"Prompt ({example_id}): {_truncate(prompt, 135)}", font=f_prompt, fill=TEXT_SECONDARY)

    # Three panels
    gt_json_str = gt_payload if isinstance(gt_payload, str) else json.dumps(gt_payload, separators=(",", ":"))
    panels = [
        {
            "title": "1. Ground Truth",
            "accent": ACCENT_CYAN,
            "reward_badge": "Reference (1.000)",
            "submetrics": gt_status,
            "img": gt_img,
            "snippet": _truncate(gt_json_str, 72),
        },
        {
            "title": f"2. {base_label}",
            "accent": ACCENT_CORAL if base_status == "INVALID JSON" else ACCENT_AMBER,
            "reward_badge": f"Reward = {base_rew:.3f}",
            "submetrics": f"{base_status}  {_format_submetric_summary(task, (base_entry or {}).get('metrics', {}))}".strip(),
            "img": base_img,
            "snippet": _truncate(str(base_pred or "(empty)"), 72),
        },
        {
            "title": f"3. {tuned_label}",
            "accent": ACCENT_EMERALD if tuned_rew >= 0.5 else ACCENT_AMBER,
            "reward_badge": f"Reward = {tuned_rew:.3f}",
            "submetrics": f"{tuned_status}  {_format_submetric_summary(task, tuned_entry.get('metrics', {}))}".strip(),
            "img": tuned_img,
            "snippet": _truncate(str(tuned_pred or "(empty)"), 72),
        },
    ]

    for idx, p in enumerate(panels):
        px = pad + idx * (panel_box_w + gap)
        py = top_hdr_h + pad

        # Panel outer frame
        draw.rounded_rectangle(
            [px, py, px + panel_box_w, py + panel_box_h],
            radius=10,
            fill=BG_FOOTER,
            outline=BORDER_SUBTLE,
            width=1,
        )
        # Panel header strip
        draw.rounded_rectangle(
            [px + 1, py + 1, px + panel_box_w - 1, py + panel_hdr_h],
            radius=9,
            fill=BG_PANEL_HDR,
        )
        draw.rectangle([px + 1, py + panel_hdr_h - 8, px + panel_box_w - 1, py + panel_hdr_h], fill=BG_PANEL_HDR)
        draw.line([(px + 1, py + panel_hdr_h), (px + panel_box_w - 1, py + panel_hdr_h)], fill=BORDER_SUBTLE, width=1)

        # Panel title & reward pill
        draw.text((px + 12, py + 10), p["title"], font=f_phdr, fill=TEXT_PRIMARY)
        rw, _ = _text_size(draw, p["reward_badge"], f_pmeta)
        _draw_pill(
            draw,
            (px + panel_box_w - rw - 28, py + 8),
            p["reward_badge"],
            font=f_pmeta,
            fill=(16, 22, 30),
            outline=p["accent"],
            text_color=p["accent"],
            pad_x=8,
            pad_y=3,
            radius=6,
        )
        draw.text((px + 12, py + 38), _truncate(p["submetrics"], 64), font=f_pmeta, fill=TEXT_SECONDARY)

        # Center the panel image inside the image slot
        im = p["img"]
        ix = px + (panel_box_w - im.width) // 2
        iy = py + panel_hdr_h + 6 + (img_h - im.height) // 2
        card.paste(im, (ix, iy))

        # Panel footer raw snippet
        fy = py + panel_hdr_h + img_h + 14
        draw.line([(px + 8, fy - 4), (px + panel_box_w - 8, fy - 4)], fill=BORDER_SUBTLE, width=1)
        draw.text((px + 12, fy + 4), p["snippet"], font=f_code, fill=TEXT_CODE)

    return card


# ---------------------------------------------------------------------------
# Best-Example Selection & Batch Rendering
# ---------------------------------------------------------------------------


def _gt_has_content(gt: Any) -> bool:
    if isinstance(gt, list):
        return len(gt) > 0
    if isinstance(gt, dict):
        for k in ("points", "objects"):
            if isinstance(gt.get(k), list):
                return len(gt[k]) > 0
        return bool(gt)
    return bool(gt)


def select_best_example_per_task(
    eval_report: dict[str, Any],
    tasks: list[str],
) -> dict[str, tuple[dict[str, Any] | None, dict[str, Any]]]:
    """
    Pick the best held-out example for each requested task:
    prioritizes non-empty GT, highest Fine-Tuned reward, and largest (Tuned - Base) gain.
    """
    target_examples = eval_report.get("target", {}).get("per_example", [])
    base_examples = eval_report.get("baseline", {}).get("per_example", []) if eval_report.get("baseline") else []
    base_by_id = {str(e["id"]): e for e in base_examples}

    by_task: dict[str, list[tuple[dict[str, Any] | None, dict[str, Any]]]] = {}
    for t_ex in target_examples:
        task = unified_multitask.resolve_task_name(str(t_ex["task"]))
        b_ex = base_by_id.get(str(t_ex["id"]))
        by_task.setdefault(task, []).append((b_ex, t_ex))

    selected: dict[str, tuple[dict[str, Any] | None, dict[str, Any]]] = {}
    for task in tasks:
        candidates = by_task.get(task, [])
        if not candidates:
            continue

        def _rank_key(pair: tuple[dict[str, Any] | None, dict[str, Any]]) -> tuple[int, float, float, str]:
            b_ex, t_ex = pair
            t_rew = float(t_ex.get("reward", 0.0))
            b_rew = float(b_ex.get("reward", 0.0)) if b_ex else 0.0
            has_gt = 1 if _gt_has_content(t_ex.get("ground_truth")) else 0
            return (has_gt, round(t_rew, 6), round(t_rew - b_rew, 6), str(t_ex.get("id", "")))

        candidates.sort(key=_rank_key, reverse=True)
        selected[task] = candidates[0]
    return selected


def render_comparisons_from_eval_json(
    eval_json_path: Path,
    output_dirs: list[Path],
    *,
    images_dir: Path | None = None,
    tasks: list[str] | None = None,
    base_label: str = "Base google/gemma-4-E4B-it",
    tuned_label: str = "Multi-Task Fine-Tuned Gemma 4",
) -> list[Path]:
    """Render 3-panel comparison PNGs for each task into all `output_dirs`."""
    eval_report = json.loads(eval_json_path.read_text(encoding="utf-8"))
    target_tasks = tasks or list(SEVEN_CV_TASKS)
    selected = select_best_example_per_task(eval_report, target_tasks)

    for d in output_dirs:
        d.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for idx, task in enumerate(target_tasks, start=1):
        if task not in selected:
            print(f"[warn] No eval examples found for task {task!r}; skipping.")
            continue
        base_ex, tuned_ex = selected[task]
        image_paths = tuned_ex.get("images") or []
        pil_images = _load_images_for_example(image_paths, images_dir=images_dir)

        card = render_three_panel_comparison(
            task=task,
            example_id=str(tuned_ex["id"]),
            prompt=str(tuned_ex.get("prompt", "")),
            images=pil_images,
            gt_payload=tuned_ex.get("ground_truth", tuned_ex.get("ground_truth_json")),
            base_entry=base_ex,
            tuned_entry=tuned_ex,
            base_label=base_label,
            tuned_label=tuned_label,
        )

        fname = f"{idx}_{task}_comparison.png"
        for out_dir in output_dirs:
            out_path = out_dir / fname
            card.save(out_path)
            saved_paths.append(out_path)

        b_rew = float(base_ex.get("reward", 0.0)) if base_ex else 0.0
        t_rew = float(tuned_ex.get("reward", 0.0))
        print(f"Rendered {fname} (id={tuned_ex['id']}, Base={b_rew:.3f} -> Tuned={t_rew:.3f}, size={card.size})")

    return saved_paths


# ---------------------------------------------------------------------------
# Offline Self-Test
# ---------------------------------------------------------------------------


def _make_demo_scene(size: tuple[int, int] = (640, 440), accent: tuple[int, int, int] = (52, 84, 130)) -> Image.Image:
    im = Image.new("RGB", size, (24, 30, 42))
    d = ImageDraw.Draw(im)
    w, h = size
    for y in range(0, h, 32):
        d.line([(0, y), (w, y)], fill=(32, 40, 54), width=1)
    for x in range(0, w, 32):
        d.line([(x, 0), (x, h)], fill=(32, 40, 54), width=1)
    d.rounded_rectangle([w // 6, h // 5, w * 5 // 6, h * 4 // 5], radius=16, fill=accent, outline=(180, 200, 225), width=2)
    return im


def run_self_test() -> None:
    """Offline self-test generating synthetic eval JSON and rendering all 7 3-panel PNGs."""
    from scripts.vision import eval_multitask_vision

    with tempfile.TemporaryDirectory(prefix="render_mt_selftest_") as tmp:
        tmp_dir = Path(tmp)
        records = eval_multitask_vision._build_synthetic_self_test_records(tmp_dir)
        # Replace tiny 64x64 images with clean 640x440 scenes for realistic rendering test
        single_path = tmp_dir / "single.png"
        _make_demo_scene((640, 440), (46, 78, 122)).save(single_path)
        for i in range(3):
            _make_demo_scene((480, 320), (40 + 25 * i, 70, 110)).save(tmp_dir / f"frame_{i}.png")

        val_jsonl = tmp_dir / "val.jsonl"
        unified_multitask.save_jsonl(records, val_jsonl)
        examples = eval_multitask_vision.load_eval_examples(val_jsonl)

        # Mix of invalid JSON and empty misses for Base; accurate JSON for Tuned
        base_preds = [
            "Here is the object in the image: chair." if i % 2 == 0 else "[]"
            for i in range(len(examples))
        ]
        tuned_preds = [ex["ground_truth_json"] for ex in examples]

        report = {
            "seed": 42,
            "eval_dataset": str(val_jsonl),
            "baseline": eval_multitask_vision.evaluate_multitask_predictions(examples, base_preds),
            "target": eval_multitask_vision.evaluate_multitask_predictions(examples, tuned_preds),
        }
        eval_json = tmp_dir / "eval_multitask_base_vs_tuned.json"
        eval_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

        out_dir = tmp_dir / "comparisons"
        saved = render_comparisons_from_eval_json(eval_json, [out_dir])
        assert len(saved) == 7, f"Expected 7 comparison PNGs, got {len(saved)}"
        for p in saved:
            assert p.exists() and p.stat().st_size > 10_000, f"Invalid PNG output: {p}"
            with Image.open(p) as im:
                assert im.width > 1200 and im.height > 300, f"Unexpected dimensions for {p}: {im.size}"

        print(f"Self-test passed: rendered and validated {len(saved)}/7 3-panel comparison PNGs.")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 3-panel side-by-side real-inference comparison PNGs for all 7 CV tasks"
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline rendering self-test and exit")
    parser.add_argument("--eval-json", type=Path, default=None, help="Path to eval_multitask_vision.py JSON output")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/smoke_inspect/multitask_comparisons"),
        help="Primary output directory for rendered PNGs",
    )
    parser.add_argument(
        "--extra-output-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional additional output directory (can be passed multiple times)",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Optional local directory to resolve image basenames when eval JSON contains remote paths",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="*",
        default=None,
        help="Subset of tasks to render (default: all 7 new CV tasks)",
    )
    parser.add_argument("--base-label", type=str, default="Base google/gemma-4-E4B-it")
    parser.add_argument("--tuned-label", type=str, default="Multi-Task Fine-Tuned Gemma 4")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.eval_json:
        parser.error("--eval-json is required (unless using --self-test).")

    output_dirs = [args.output_dir, *args.extra_output_dir]
    render_comparisons_from_eval_json(
        eval_json_path=args.eval_json,
        output_dirs=output_dirs,
        images_dir=args.images_dir,
        tasks=args.tasks,
        base_label=args.base_label,
        tuned_label=args.tuned_label,
    )


if __name__ == "__main__":
    main()
