#!/usr/bin/env python3
"""
Visual Sample Renderer for Gemma 4 [0, 1000] JSON CV Capabilities.

Exercises `format_sft_example` and `score_completion` across all 7 vision modules in
`scripts/vision/` and renders high-resolution annotated sample PNGs:
  1_referring_seg.png
  2_pointing_count.png
  3_pose_keypoints.png
  4_gui_grounding.png
  5_depth_3d.png
  6_doc_ocr_diagram.png
  7_video_tracking.png

Outputs are saved to both:
  - /Users/rohanarun/halo-private/data/smoke_inspect/cv_samples/
  - /Users/rohanarun/.gemini/antigravity/brain/7ada016b-0058-4bcd-925a-dff890535d26/cv_samples/
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure repo root is importable when executed directly.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.vision import (  # noqa: E402
    depth_3d,
    doc_ocr_diagram,
    gui_grounding,
    pointing_count,
    pose_keypoints,
    referring_seg,
    video_tracking,
)

OUTPUT_DIRS = [
    REPO_ROOT / "data" / "smoke_inspect" / "cv_samples",
    Path("/Users/rohanarun/.gemini/antigravity/brain/7ada016b-0058-4bcd-925a-dff890535d26/cv_samples"),
]

# Theme palette (dark slate editorial card)
BG_CARD = (13, 17, 23)
BG_HEADER = (22, 27, 34)
BG_FOOTER = (11, 15, 20)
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
    fill: tuple[int, int, int, int] | tuple[int, int, int],
    text_color: tuple[int, int, int] = TEXT_PRIMARY,
    outline: tuple[int, int, int] | None = None,
    pad_x: int = 12,
    pad_y: int = 6,
    radius: int = 10,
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
    fill: tuple[int, int, int],
    width: int = 3,
    dash_len: float = 10.0,
    gap_len: float = 6.0,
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
        draw.line(
            [(x0 + dx * pos, y0 + dy * pos), (x0 + dx * end, y0 + dy * end)],
            fill=fill,
            width=width,
        )
        pos += dash_len + gap_len


def _draw_dashed_polygon(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    *,
    fill: tuple[int, int, int],
    width: int = 3,
    dash_len: float = 10.0,
    gap_len: float = 6.0,
) -> None:
    n = len(pts)
    for i in range(n):
        _draw_dashed_line(draw, pts[i], pts[(i + 1) % n], fill=fill, width=width, dash_len=dash_len, gap_len=gap_len)


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    *,
    fill: tuple[int, int, int],
    width: int = 2,
    dash_len: float = 8.0,
    gap_len: float = 5.0,
) -> None:
    x0, y0, x1, y1 = box
    _draw_dashed_polygon(draw, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], fill=fill, width=width, dash_len=dash_len, gap_len=gap_len)


def _norm_to_px(y: float, x: float, w: int, h: int) -> tuple[float, float]:
    return (x * w / 1000.0, y * h / 1000.0)


def _norm_poly_to_px(poly: list[list[float | int]], w: int, h: int) -> list[tuple[float, float]]:
    return [_norm_to_px(float(y), float(x), w, h) for y, x in poly]


def _norm_box_to_px(box: list[float | int], w: int, h: int) -> tuple[float, float, float, float]:
    ymin, xmin, ymax, xmax = box
    return (xmin * w / 1000.0, ymin * h / 1000.0, xmax * w / 1000.0, ymax * h / 1000.0)


def _wrap_monospace(text: str, max_chars: int, max_lines: int = 3) -> list[str]:
    lines: list[str] = []
    cur = text
    while cur and len(lines) < max_lines:
        if len(cur) <= max_chars:
            lines.append(cur)
            cur = ""
            break
        if len(lines) == max_lines - 1:
            lines.append(cur[: max_chars - 3] + "...")
            cur = ""
            break
        lines.append(cur[:max_chars])
        cur = cur[max_chars:]
    return lines


def _compose_card(
    canvas: Image.Image,
    *,
    index: int,
    task_name: str,
    title: str,
    prompt_text: str,
    accent: tuple[int, int, int],
    scores: dict[str, float],
    json_snippet: str,
    metric_pills: list[str],
) -> Image.Image:
    """Wrap a rendered scene canvas in a crisp editorial header + footer card."""
    cw, ch = canvas.size
    header_h = 112
    footer_h = 122
    pad = 18
    total_w = cw + 2 * pad
    total_h = header_h + ch + footer_h + 2 * pad

    card = Image.new("RGB", (total_w, total_h), BG_CARD)
    draw = ImageDraw.Draw(card)

    # Header panel
    draw.rectangle([0, 0, total_w, header_h], fill=BG_HEADER)
    draw.line([(0, header_h), (total_w, header_h)], fill=BORDER_SUBTLE, width=2)

    f_badge = _load_font(14, bold=True)
    f_title = _load_font(22, bold=True)
    f_prompt = _load_font(16, bold=False)
    f_reward = _load_font(20, bold=True)
    f_metric = _load_font(13, bold=True, mono=True)
    f_code_lbl = _load_font(13, bold=True)
    f_code = _load_font(13, bold=False, mono=True)
    f_score_line = _load_font(12, bold=True, mono=True)

    # Left: task badge + title + prompt
    pill_box = _draw_pill(
        draw,
        (pad, 14),
        f"{index}/7  •  {task_name.upper()}",
        font=f_badge,
        fill=accent,
        text_color=(10, 14, 20),
        pad_x=12,
        pad_y=5,
        radius=8,
    )
    draw.text((pill_box[2] + 14, 15), title, font=f_title, fill=TEXT_PRIMARY)

    prompt_disp = f"Prompt: {prompt_text}"
    if len(prompt_disp) > 96:
        prompt_disp = prompt_disp[:93] + "..."
    draw.text((pad, 58), prompt_disp, font=f_prompt, fill=TEXT_SECONDARY)

    # Right: Reward badge + sub-metrics
    reward_str = f"Reward: {scores['reward']:.3f}"
    rw, rh = _text_size(draw, reward_str, f_reward)
    r_x0 = total_w - pad - (rw + 28)
    _draw_pill(
        draw,
        (r_x0, 14),
        reward_str,
        font=f_reward,
        fill=(20, 48, 36),
        text_color=ACCENT_EMERALD,
        outline=ACCENT_EMERALD,
        pad_x=14,
        pad_y=6,
        radius=10,
    )

    metrics_line = "  |  ".join(metric_pills)
    mw, _ = _text_size(draw, metrics_line, f_metric)
    draw.text((total_w - pad - mw, 60), metrics_line, font=f_metric, fill=TEXT_SECONDARY)

    # Paste main scene canvas with crisp border
    canvas_y = header_h + pad
    card.paste(canvas.convert("RGB"), (pad, canvas_y))
    draw.rectangle(
        [pad - 1, canvas_y - 1, pad + cw, canvas_y + ch],
        outline=BORDER_SUBTLE,
        width=2,
    )

    # Footer JSON panel
    footer_y0 = header_h + ch + 2 * pad
    draw.rectangle([0, footer_y0, total_w, total_h], fill=BG_FOOTER)
    draw.line([(0, footer_y0), (total_w, footer_y0)], fill=BORDER_SUBTLE, width=2)

    draw.text((pad, footer_y0 + 10), "Gemma 4 [0, 1000] JSON Target:", font=f_code_lbl, fill=accent)
    score_summary = "score_completion -> " + json.dumps({k: round(v, 3) for k, v in scores.items()})
    sw, _ = _text_size(draw, score_summary, f_score_line)
    draw.text((total_w - pad - sw, footer_y0 + 11), score_summary, font=f_score_line, fill=ACCENT_EMERALD)

    code_box = [pad, footer_y0 + 34, total_w - pad, total_h - 12]
    draw.rounded_rectangle(code_box, radius=8, fill=(18, 23, 31), outline=BORDER_SUBTLE, width=1)

    max_chars = max(60, int((total_w - 2 * pad - 44) / 8.2))
    lines = _wrap_monospace(json_snippet, max_chars=max_chars, max_lines=3)
    for idx_l, line in enumerate(lines):
        draw.text((pad + 12, footer_y0 + 42 + idx_l * 22), line, font=f_code, fill=TEXT_CODE)

    return card


def _save_to_outputs(img: Image.Image, filename: str) -> list[Path]:
    saved: list[Path] = []
    for out_dir in OUTPUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / filename
        img.save(dest, format="PNG", optimize=True)
        saved.append(dest)
    return saved


# ============================================================================
# 1. REFERRING & REASONING SEGMENTATION (Real image + GT/Pred polygon)
# ============================================================================
def render_referring_seg() -> tuple[str, dict[str, float], list[Path]]:
    img_path = REPO_ROOT / "data" / "smoke_inspect" / "images" / "376c88a2570886f3.jpg"
    jsonl_path = REPO_ROOT / "data" / "smoke_inspect" / "sam3_seg_val_smoke.jsonl"

    dog_gt = None
    plane_gt = None
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("image_id") == "376c88a2570886f3":
                if row.get("concept") == "dog":
                    dog_gt = row["ground_truth"][0]
                elif row.get("concept") == "fixed-wing aircraft":
                    plane_gt = row["ground_truth"][0]

    assert dog_gt is not None, "Missing dog GT for 376c88a2570886f3"
    prompt = "the dog jumping in front of the floatplane"

    sft = referring_seg.format_sft_example(
        str(img_path),
        prompt,
        [dog_gt],
        image_id="376c88a2570886f3",
        prompt_type="relational",
    )

    # Create a realistic high-quality predicted polygon (slight smooth perturbation)
    pred_poly = []
    for idx, (y, x) in enumerate(sft["ground_truth"][0]["polygon"]):
        dy = int(round(6 * math.sin(idx * 0.7)))
        dx = int(round(7 * math.cos(idx * 0.5)))
        pred_poly.append([max(0, min(1000, y + dy)), max(0, min(1000, x + dx))])
    ys = [p[0] for p in pred_poly]
    xs = [p[1] for p in pred_poly]
    pred_obj = [
        {
            "label": "dog",
            "box_2d": [min(ys), min(xs), max(ys), max(xs)],
            "polygon": pred_poly,
        }
    ]
    pred_json = json.dumps(pred_obj, separators=(",", ":"))
    scores = referring_seg.score_completion(pred_json, sft["ground_truth"])

    # Render over the real photograph resized cleanly to 1200 x 800
    base = Image.open(img_path).convert("RGBA")
    cw, ch = 1200, 760
    # Center-crop/fit while preserving aspect ratio (1024x784 -> ~1.306, 1200x760 -> 1.579, let's keep exact ratio!)
    orig_w, orig_h = base.size
    cw = 1160
    ch = int(round(cw * orig_h / orig_w))
    base = base.resize((cw, ch), Image.Resampling.LANCZOS)

    overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # Subtle anchor context: floatplane
    if plane_gt is not None:
        plane_pts = _norm_poly_to_px(plane_gt["polygon"], cw, ch)
        odraw.polygon(plane_pts, fill=(148, 163, 184, 38))
        _draw_dashed_polygon(odraw, plane_pts, fill=(203, 213, 225), width=2, dash_len=8, gap_len=6)
        pb = _norm_box_to_px(plane_gt["box_2d"], cw, ch)
        _draw_pill(
            odraw,
            (int(pb[2] - 210), int(pb[1] + 10)),
            "anchor: floatplane",
            font=_load_font(14, bold=True),
            fill=(15, 23, 42, 200),
            text_color=(203, 213, 225),
            outline=(148, 163, 184),
        )

    # GT polygon fill & crisp outline
    gt_pts = _norm_poly_to_px(sft["ground_truth"][0]["polygon"], cw, ch)
    odraw.polygon(gt_pts, fill=(46, 204, 113, 85))
    odraw.line(gt_pts + [gt_pts[0]], fill=ACCENT_EMERALD, width=4)

    # Pred polygon translucent tint & dashed cyan outline
    p_pts = _norm_poly_to_px(pred_poly, cw, ch)
    odraw.polygon(p_pts, fill=(56, 189, 248, 42))
    _draw_dashed_polygon(odraw, p_pts, fill=ACCENT_CYAN, width=3, dash_len=10, gap_len=6)

    # GT box_2d subtle frame
    gb = _norm_box_to_px(sft["ground_truth"][0]["box_2d"], cw, ch)
    _draw_dashed_rect(odraw, gb, fill=(245, 158, 11), width=2, dash_len=7, gap_len=5)

    # Floating label pill on dog
    _draw_pill(
        odraw,
        (int(gb[0]), max(12, int(gb[1] - 34))),
        f"dog  •  IoU {scores['r_iou']:.3f}",
        font=_load_font(15, bold=True),
        fill=(13, 17, 23, 225),
        text_color=ACCENT_EMERALD,
        outline=ACCENT_EMERALD,
    )

    # Legend pill top-left
    f_leg = _load_font(14, bold=True)
    odraw.rounded_rectangle([16, 16, 395, 58], radius=10, fill=(13, 17, 23, 215), outline=BORDER_SUBTLE, width=1)
    odraw.rectangle([30, 30, 48, 44], fill=ACCENT_EMERALD)
    odraw.text((56, 28), "GT Polygon", font=f_leg, fill=TEXT_PRIMARY)
    odraw.rectangle([162, 30, 180, 44], fill=ACCENT_CYAN)
    odraw.text((188, 28), "Pred Polygon", font=f_leg, fill=TEXT_PRIMARY)
    odraw.rectangle([304, 30, 322, 44], fill=ACCENT_AMBER)
    odraw.text((330, 28), "box_2d", font=f_leg, fill=TEXT_PRIMARY)

    # Relational prompt banner at bottom of image
    banner_text = f'Referring Query: "{prompt}"'
    f_ban = _load_font(18, bold=True)
    bw, bh = _text_size(odraw, banner_text, f_ban)
    bx0 = (cw - bw - 36) // 2
    by0 = ch - 62
    _draw_pill(
        odraw,
        (bx0, by0),
        banner_text,
        font=f_ban,
        fill=(13, 17, 23, 225),
        text_color=TEXT_PRIMARY,
        outline=ACCENT_EMERALD,
        pad_x=18,
        pad_y=10,
        radius=12,
    )

    scene = Image.alpha_composite(base, overlay)
    card = _compose_card(
        scene,
        index=1,
        task_name="referring_seg",
        title="Referring & Reasoning Segmentation",
        prompt_text=f'Segment the object(s) matching this description: {prompt}',
        accent=ACCENT_EMERALD,
        scores=scores,
        json_snippet=sft["ground_truth_json"],
        metric_pills=[
            f"IoU: {scores['r_iou']:.3f}",
            f"Count: {scores['r_count']:.2f}",
            f"Fmt: {scores['r_format']:.2f}",
        ],
    )
    paths = _save_to_outputs(card, "1_referring_seg.png")
    return "1_referring_seg.png", scores, paths


# ============================================================================
# 2. POINTING & COUNTING (Clean studio tabletop multi-object scene)
# ============================================================================
def render_pointing_count() -> tuple[str, dict[str, float], list[Path]]:
    cw, ch = 1200, 740
    scene = Image.new("RGBA", (cw, ch), (28, 34, 46, 255))
    draw = ImageDraw.Draw(scene)

    # Warm wooden studio tabletop backdrop with subtle plank lines
    for y in range(ch):
        t = y / ch
        r = int(42 + 18 * t)
        g = int(34 + 12 * t)
        b = int(28 + 10 * t)
        draw.line([(0, y), (cw, y)], fill=(r, g, b, 255))
    for py in range(95, ch, 125):
        draw.line([(0, py), (cw, py)], fill=(26, 20, 16, 140), width=2)

    # Subtle woven mat / tray in center
    draw.rounded_rectangle([70, 55, cw - 70, ch - 55], radius=24, fill=(242, 236, 224, 255), outline=(210, 198, 178, 255), width=4)
    draw.rounded_rectangle([88, 73, cw - 88, ch - 73], radius=16, outline=(222, 212, 194, 255), width=2)

    # 7 red apples in reading order + 2 green pear distractors
    gt_points_norm = [
        [235, 220],
        [255, 490],
        [280, 765],
        [505, 315],
        [525, 615],
        [720, 225],
        [740, 760],
    ]
    distractors_norm = [
        [490, 815],
        [730, 480],
    ]

    def _draw_apple(cy_n: float, cx_n: float, radius: int = 56) -> None:
        cx, cy = _norm_to_px(cy_n, cx_n, cw, ch)
        # Soft drop shadow
        draw.ellipse([cx - radius + 8, cy - radius + 16, cx + radius + 12, cy + radius + 16], fill=(185, 175, 160, 150))
        # Apple body
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=(214, 48, 49, 255), outline=(155, 28, 30, 255), width=3)
        # Highlight crescent
        draw.ellipse([cx - radius + 14, cy - radius + 12, cx - radius + 42, cy - radius + 34], fill=(248, 130, 130, 170))
        # Stem + leaf
        draw.line([(cx, cy - radius + 6), (cx + 6, cy - radius - 16)], fill=(101, 67, 33, 255), width=5)
        draw.polygon([(cx + 5, cy - radius - 6), (cx + 28, cy - radius - 18), (cx + 22, cy - radius + 2)], fill=(46, 160, 67, 255))

    def _draw_pear(cy_n: float, cx_n: float) -> None:
        cx, cy = _norm_to_px(cy_n, cx_n, cw, ch)
        draw.ellipse([cx - 38, cy - 22, cx + 44, cy + 54], fill=(185, 175, 160, 140))
        draw.ellipse([cx - 42, cy - 18, cx + 42, cy + 50], fill=(132, 189, 58, 255), outline=(88, 138, 36, 255), width=3)
        draw.ellipse([cx - 26, cy - 52, cx + 26, cy + 2], fill=(132, 189, 58, 255), outline=(88, 138, 36, 255), width=2)
        draw.line([(cx, cy - 50), (cx + 4, cy - 66)], fill=(101, 67, 33, 255), width=4)

    for dy, dx in distractors_norm:
        _draw_pear(dy, dx)
    for ay, ax in gt_points_norm:
        _draw_apple(ay, ax)

    sft = pointing_count.format_sft_example(
        "synthetic/tabletop_apples.png",
        "red apple",
        gt_points_norm,
        width=cw,
        height=ch,
    )

    # Realistic predicted points with small L2 jitter
    pred_points = [
        [y + (4 if i % 2 == 0 else -5), x + (6 if i % 3 == 0 else -4)]
        for i, (y, x) in enumerate(sft["ground_truth"]["points"])
    ]
    pred_payload = {"label": "red apple", "points": pred_points, "count": len(pred_points)}
    scores = pointing_count.score_completion(json.dumps(pred_payload, separators=(",", ":")), sft["ground_truth"])

    # Overlay reading-order trajectory dashed line
    px_pts = [_norm_to_px(y, x, cw, ch) for y, x in pred_points]
    for i in range(len(px_pts) - 1):
        _draw_dashed_line(draw, px_pts[i], px_pts[i + 1], fill=(56, 189, 248), width=2, dash_len=8, gap_len=6)

    # Overlay GT crosshairs + numbered Pred point markers
    f_num = _load_font(16, bold=True)
    for idx, ((gy, gx), (py, px)) in enumerate(zip(sft["ground_truth"]["points"], pred_points), start=1):
        gcx, gcy = _norm_to_px(gy, gx, cw, ch)
        pcx, pcy = _norm_to_px(py, px, cw, ch)
        # GT subtle green cross
        draw.line([(gcx - 8, gcy), (gcx + 8, gcy)], fill=ACCENT_EMERALD, width=2)
        draw.line([(gcx, gcy - 8), (gcx, gcy + 8)], fill=ACCENT_EMERALD, width=2)
        # Pred concentric ring + numbered pill
        draw.ellipse([pcx - 18, pcy - 18, pcx + 18, pcy + 18], fill=(13, 17, 23, 210), outline=ACCENT_CYAN, width=3)
        num_str = str(idx)
        nw, nh = _text_size(draw, num_str, f_num)
        draw.text((pcx - nw / 2, pcy - nh / 2 - 1), num_str, font=f_num, fill=TEXT_PRIMARY)

    # Count badge top-right of tray
    _draw_pill(
        draw,
        (cw - 295, 22),
        f"COUNT: {len(pred_points)} red apples",
        font=_load_font(20, bold=True),
        fill=(13, 17, 23, 235),
        text_color=ACCENT_CYAN,
        outline=ACCENT_CYAN,
        pad_x=16,
        pad_y=8,
        radius=12,
    )

    # Legend top-left
    _draw_pill(
        draw,
        (24, 22),
        "Molmo Reading Order (#1 -> #7)  •  2 green pears ignored",
        font=_load_font(14, bold=True),
        fill=(13, 17, 23, 220),
        text_color=TEXT_PRIMARY,
        outline=BORDER_SUBTLE,
        pad_x=14,
        pad_y=8,
        radius=10,
    )

    card = _compose_card(
        scene,
        index=2,
        task_name="pointing_count",
        title="Pointing & Object Counting (Molmo-Style)",
        prompt_text=sft["messages"][1]["content"],
        accent=ACCENT_CYAN,
        scores=scores,
        json_snippet=sft["ground_truth_json"],
        metric_pills=[
            f"PointSim: {scores['r_point']:.3f}",
            f"Count: {scores['r_count']:.2f}",
            f"Exact: {int(scores['exact_count_match'])}",
        ],
    )
    paths = _save_to_outputs(card, "2_pointing_count.png")
    return "2_pointing_count.png", scores, paths


# ============================================================================
# 3. POSE & KEYPOINTS (COCO skeleton + labeled keypoints + bbox + OKS)
# ============================================================================
def render_pose_keypoints() -> tuple[str, dict[str, float], list[Path]]:
    cw, ch = 1200, 740
    scene = Image.new("RGBA", (cw, ch), (20, 26, 38, 255))
    draw = ImageDraw.Draw(scene)

    # Clean indoor athletic studio / court backdrop
    for y in range(ch):
        t = y / ch
        if y < int(ch * 0.72):
            c = (int(24 + 14 * t), int(32 + 18 * t), int(48 + 22 * t), 255)
        else:
            c = (int(44 + 12 * t), int(42 + 10 * t), int(48 + 10 * t), 255)
        draw.line([(0, y), (cw, y)], fill=c)
    draw.line([(0, int(ch * 0.72)), (cw, int(ch * 0.72))], fill=(75, 85, 105, 255), width=3)
    # Perspective floor grid
    for gx in range(-200, cw + 201, 140):
        draw.line([(cw // 2 + (gx - cw // 2) * 0.45, int(ch * 0.72)), (gx, ch)], fill=(65, 72, 88, 160), width=2)

    # Dynamic athletic runner/sprinter pose in [0, 1000] coords
    gt_kps: dict[str, list[int]] = {
        "nose": [188, 495],
        "left_eye": [174, 512],
        "right_eye": [176, 480],
        "left_ear": [182, 532],
        "right_ear": [184, 462],
        "left_shoulder": [288, 558],
        "right_shoulder": [296, 434],
        "left_elbow": [380, 650],
        "right_elbow": [402, 345],
        "left_wrist": [310, 735],
        "right_wrist": [490, 285],
        "left_hip": [520, 540],
        "right_hip": [525, 452],
        "left_knee": [682, 622],
        "right_knee": [690, 382],
        "left_ankle": [848, 692],
        "right_ankle": [858, 318],
    }
    gt_box = [132, 248, 892, 768]

    # Draw stylized human silhouette underneath skeleton so the pose reads immediately
    def _limb(k1: str, k2: str, w_px: int, col: tuple[int, int, int, int]) -> None:
        p1 = _norm_to_px(*gt_kps[k1], cw, ch)
        p2 = _norm_to_px(*gt_kps[k2], cw, ch)
        draw.line([p1, p2], fill=col, width=w_px)
        r = w_px // 2
        draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=col)
        draw.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill=col)

    sil_body = (62, 74, 96, 235)
    sil_dark = (50, 60, 80, 235)
    # Torso polygon
    torso_pts = [
        _norm_to_px(*gt_kps["right_shoulder"], cw, ch),
        _norm_to_px(*gt_kps["left_shoulder"], cw, ch),
        _norm_to_px(*gt_kps["left_hip"], cw, ch),
        _norm_to_px(*gt_kps["right_hip"], cw, ch),
    ]
    draw.polygon(torso_pts, fill=sil_body)
    # Limbs
    _limb("left_shoulder", "left_elbow", 28, sil_body)
    _limb("left_elbow", "left_wrist", 22, sil_body)
    _limb("right_shoulder", "right_elbow", 28, sil_dark)
    _limb("right_elbow", "right_wrist", 22, sil_dark)
    _limb("left_hip", "left_knee", 36, sil_body)
    _limb("left_knee", "left_ankle", 26, sil_body)
    _limb("right_hip", "right_knee", 36, sil_dark)
    _limb("right_knee", "right_ankle", 26, sil_dark)
    # Head
    nx, ny = _norm_to_px(*gt_kps["nose"], cw, ch)
    draw.ellipse([nx - 42, ny - 46, nx + 42, ny + 42], fill=sil_body, outline=(90, 105, 130, 255), width=2)

    sft = pose_keypoints.format_sft_example(
        "synthetic/athlete_pose.png",
        [{"label": "person", "box_2d": gt_box, "keypoints": gt_kps}],
        label="person",
        width=cw,
        height=ch,
    )

    # Realistic predicted keypoints (tiny jitter -> high OKS ~0.95)
    pred_kps = {
        k: [v[0] + (5 if i % 2 == 0 else -4), v[1] + (6 if i % 3 == 0 else -5)]
        for i, (k, v) in enumerate(gt_kps.items())
    }
    pred_box = [gt_box[0] + 6, gt_box[1] - 5, gt_box[2] - 4, gt_box[3] + 6]
    pred_inst = [{"label": "person", "box_2d": pred_box, "keypoints": pred_kps}]
    scores = pose_keypoints.score_completion(json.dumps(pred_inst, separators=(",", ":")), sft["ground_truth"])

    # Draw bounding box
    pb = _norm_box_to_px(pred_box, cw, ch)
    _draw_dashed_rect(draw, pb, fill=ACCENT_AMBER, width=3, dash_len=10, gap_len=6)
    _draw_pill(
        draw,
        (int(pb[0]), max(10, int(pb[1] - 34))),
        f"person  •  OKS {scores['r_oks']:.3f}  •  Box IoU {scores['r_box_iou']:.3f}",
        font=_load_font(15, bold=True),
        fill=(13, 17, 23, 230),
        text_color=ACCENT_AMBER,
        outline=ACCENT_AMBER,
    )

    # COCO skeleton edges color-coded by anatomical group
    skeleton_groups = [
        (ACCENT_AMBER, [("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"), ("right_eye", "right_ear")]),
        (ACCENT_CYAN, [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"), ("left_hip", "right_hip")]),
        (ACCENT_CORAL, [("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("left_hip", "left_knee"), ("left_knee", "left_ankle")]),
        (ACCENT_EMERALD, [("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("right_hip", "right_knee"), ("right_knee", "right_ankle")]),
    ]
    for col, edges in skeleton_groups:
        for k1, k2 in edges:
            p1 = _norm_to_px(*pred_kps[k1], cw, ch)
            p2 = _norm_to_px(*pred_kps[k2], cw, ch)
            draw.line([p1, p2], fill=col, width=5)

    # Keypoint dots + crisp non-overlapping labels
    f_kp = _load_font(12, bold=True, mono=True)
    label_offsets: dict[str, tuple[int, int]] = {
        "nose": (24, -50),
        "left_shoulder": (16, -20),
        "right_shoulder": (-124, -20),
        "left_elbow": (16, -8),
        "right_elbow": (-108, -14),
        "left_wrist": (16, -10),
        "right_wrist": (-110, -10),
        "left_hip": (18, -10),
        "right_hip": (-92, -10),
        "left_knee": (18, -10),
        "right_knee": (-104, -10),
        "left_ankle": (18, -10),
        "right_ankle": (-110, -10),
    }
    for name, pt in pred_kps.items():
        px, py = _norm_to_px(*pt, cw, ch)
        col = ACCENT_AMBER if "eye" in name or "ear" in name or name == "nose" else (ACCENT_CORAL if name.startswith("left_") else ACCENT_EMERALD)
        draw.ellipse([px - 7, py - 7, px + 7, py + 7], fill=col, outline=(13, 17, 23), width=2)
        if name in label_offsets:
            ox, oy = label_offsets[name]
            _draw_pill(
                draw,
                (int(px + ox), int(py + oy)),
                name,
                font=f_kp,
                fill=(13, 17, 23, 210),
                text_color=TEXT_PRIMARY,
                outline=col,
                pad_x=6,
                pad_y=3,
                radius=5,
            )

    # Legend bottom-right
    draw.rounded_rectangle([cw - 245, 22, cw - 20, 148], radius=10, fill=(13, 17, 23, 215), outline=BORDER_SUBTLE, width=1)
    f_lg = _load_font(13, bold=True)
    legend_rows = [
        (ACCENT_AMBER, "Head / Face (5 kps)"),
        (ACCENT_CYAN, "Torso Frame"),
        (ACCENT_CORAL, "Left Limbs (6 kps)"),
        (ACCENT_EMERALD, "Right Limbs (6 kps)"),
    ]
    for idx_r, (col, lbl) in enumerate(legend_rows):
        ry = 36 + idx_r * 26
        draw.ellipse([cw - 228, ry + 2, cw - 214, ry + 16], fill=col)
        draw.text((cw - 204, ry), lbl, font=f_lg, fill=TEXT_PRIMARY)

    card = _compose_card(
        scene,
        index=3,
        task_name="pose_keypoints",
        title="Human Pose & COCO-17 Keypoint Estimation",
        prompt_text="Detect bounding boxes and COCO-17 keypoints for all instances of: person",
        accent=ACCENT_AMBER,
        scores=scores,
        json_snippet=sft["ground_truth_json"],
        metric_pills=[
            f"OKS: {scores['r_oks']:.3f}",
            f"BoxIoU: {scores['r_box_iou']:.3f}",
            f"Fmt: {scores['r_format']:.2f}",
        ],
    )
    paths = _save_to_outputs(card, "3_pose_keypoints.png")
    return "3_pose_keypoints.png", scores, paths


# ============================================================================
# 4. GUI & SCREEN GROUNDING (Realistic Desktop/Web UI Mockup + Crosshair)
# ============================================================================
def render_gui_grounding() -> tuple[str, dict[str, float], list[Path]]:
    cw, ch = 1200, 740
    scene = Image.new("RGBA", (cw, ch), (15, 23, 42, 255))
    draw = ImageDraw.Draw(scene)

    f_ui_sm = _load_font(13, bold=False)
    f_ui_b = _load_font(15, bold=True)
    f_ui_lg = _load_font(22, bold=True)
    f_ui_xl = _load_font(28, bold=True)
    f_mono = _load_font(13, bold=False, mono=True)

    # Browser / Desktop Window Frame
    draw.rounded_rectangle([24, 20, cw - 24, ch - 20], radius=14, fill=(248, 250, 252, 255), outline=(51, 65, 85, 255), width=2)
    # Top macOS chrome bar
    draw.rounded_rectangle([24, 20, cw - 24, 68], radius=14, fill=(226, 232, 240, 255))
    draw.rectangle([24, 52, cw - 24, 68], fill=(226, 232, 240, 255))
    # Traffic lights
    for i, col in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        draw.ellipse([44 + i * 22, 37, 58 + i * 22, 51], fill=col)
    # URL bar
    draw.rounded_rectangle([260, 30, 860, 58], radius=8, fill=(255, 255, 255, 255), outline=(203, 213, 225, 255), width=1)
    draw.text((278, 36), "https://console.halo-ml.dev/models/gemma4-vision-v2", font=f_mono, fill=(71, 85, 105))

    # Left Sidebar
    draw.rectangle([24, 68, 240, ch - 20], fill=(15, 23, 42, 255))
    draw.text((46, 92), "HALO STUDIO", font=f_ui_b, fill=ACCENT_CYAN)
    nav_items = ["Overview", "Datasets", "Training Runs", "Evaluations", "Deployments", "API Keys", "Settings"]
    for idx, item in enumerate(nav_items):
        ny = 142 + idx * 46
        if item == "Deployments":
            draw.rounded_rectangle([36, ny - 6, 226, ny + 30], radius=8, fill=(30, 41, 59, 255))
            draw.text((54, ny + 2), item, font=f_ui_b, fill=TEXT_PRIMARY)
        else:
            draw.text((54, ny + 2), item, font=f_ui_sm, fill=(148, 163, 184))

    # Main Content Header + Toolbar
    draw.text((272, 92), "Gemma 4 Vision — Model Deployment", font=f_ui_lg, fill=(15, 23, 42))
    draw.text((272, 122), "Checkpoint: smpo_step_1500  •  7 CV Tasks Enabled  •  Status: Verified", font=f_ui_sm, fill=(100, 116, 139))

    # Secondary button: Export CSV
    draw.rounded_rectangle([830, 96, 962, 138], radius=8, fill=(255, 255, 255, 255), outline=(203, 213, 225, 255), width=2)
    draw.text((854, 108), "Export CSV", font=f_ui_b, fill=(51, 65, 85))

    # TARGET Primary CTA button: Deploy Model (pixel bbox: [980, 96, 1144, 138])
    btn_xyxy = [980, 96, 1144, 138]
    draw.rounded_rectangle(btn_xyxy, radius=8, fill=(79, 70, 229, 255))
    draw.text((1008, 108), "Deploy Model", font=f_ui_b, fill=(255, 255, 255))

    # KPI Cards Row
    kpis = [
        ("Val mIoU", "0.842", "+4.8% vs SFT", (16, 185, 129)),
        ("Pointing Exact", "93.4%", "Molmo-Count", (56, 189, 248)),
        ("Pose OKS@50", "0.891", "COCO-17", (245, 158, 11)),
        ("Latency (p95)", "118 ms", "FP8 TensorRT", (168, 85, 247)),
    ]
    for i, (k_lbl, k_val, k_sub, k_col) in enumerate(kpis):
        kx0 = 272 + i * 222
        draw.rounded_rectangle([kx0, 168, kx0 + 206, 274], radius=12, fill=(255, 255, 255, 255), outline=(226, 232, 240, 255), width=2)
        draw.text((kx0 + 16, 182), k_lbl, font=f_ui_sm, fill=(100, 116, 139))
        draw.text((kx0 + 16, 206), k_val, font=f_ui_xl, fill=(15, 23, 42))
        draw.text((kx0 + 16, 246), k_sub, font=f_ui_sm, fill=k_col)

    # Deployment Config Panel
    draw.rounded_rectangle([272, 300, 1144, 686], radius=12, fill=(255, 255, 255, 255), outline=(226, 232, 240, 255), width=2)
    draw.text((296, 320), "Endpoint Configuration", font=f_ui_b, fill=(15, 23, 42))
    draw.line([(296, 352), (1120, 352)], fill=(226, 232, 240, 255), width=1)

    fields = [
        ("Endpoint Name", "gemma4-vision-prod-us-west"),
        ("Accelerator", "8x NVIDIA H100 80GB (vLLM 0.8)"),
        ("Coordinate Schema", "Token-Native [0, 1000] Strict JSON"),
        ("Min / Max Replicas", "2 / 16 (Autoscaling QPS Target: 45)"),
    ]
    for idx, (fl, fv) in enumerate(fields):
        fy = 372 + idx * 72
        draw.text((296, fy), fl, font=f_ui_sm, fill=(71, 85, 105))
        draw.rounded_rectangle([296, fy + 22, 820, fy + 56], radius=6, fill=(248, 250, 252, 255), outline=(203, 213, 225, 255), width=1)
        draw.text((310, fy + 30), fv, font=f_mono, fill=(15, 23, 42))

    # Exercise gui_grounding.format_sft_example and score_completion
    instruction = "Click the 'Deploy Model' primary button in the top-right toolbar"
    sft = gui_grounding.format_sft_example(
        image_path="synthetic/halo_console_ui.png",
        instruction=instruction,
        target_element={"element": "Deploy Model button", "bbox": btn_xyxy},
        image_width=cw,
        image_height=ch,
    )
    gt = sft["ground_truth"]
    # Realistic prediction: click inside button (+3, -4 in [0,1000]), slight box offset
    pred_obj = {
        "element": "Deploy Model button",
        "point": [gt["point"][0] + 3, gt["point"][1] - 4],
        "box_2d": [gt["box_2d"][0] - 2, gt["box_2d"][1] + 2, gt["box_2d"][2] + 3, gt["box_2d"][3] - 2],
    }
    scores = gui_grounding.score_completion(json.dumps(pred_obj, separators=(",", ":")), gt)

    # Overlay translucent highlight + corner brackets + red/coral click crosshair
    overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    bx0, by0, bx1, by1 = _norm_box_to_px(pred_obj["box_2d"], cw, ch)
    odraw.rounded_rectangle([bx0 - 6, by0 - 6, bx1 + 6, by1 + 6], radius=12, fill=(56, 189, 248, 55), outline=ACCENT_CYAN, width=3)

    # Click crosshair at predicted point
    px, py = _norm_to_px(*pred_obj["point"], cw, ch)
    odraw.ellipse([px - 18, py - 18, px + 18, py + 18], fill=(244, 63, 94, 55), outline=ACCENT_CORAL, width=3)
    odraw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=ACCENT_CORAL)
    odraw.line([(px - 28, py), (px - 10, py)], fill=ACCENT_CORAL, width=3)
    odraw.line([(px + 10, py), (px + 28, py)], fill=ACCENT_CORAL, width=3)
    odraw.line([(px, py - 28), (px, py - 10)], fill=ACCENT_CORAL, width=3)
    odraw.line([(px, py + 10), (px, py + 28)], fill=ACCENT_CORAL, width=3)

    # Callout badge below button (clamped cleanly inside window)
    pill_txt = f"CLICK HIT  point={pred_obj['point']}  IoU={scores['r_box_iou']:.2f}"
    f_hit = _load_font(13, bold=True, mono=True)
    pw_hit, _ = _text_size(odraw, pill_txt, f_hit)
    _draw_pill(
        odraw,
        (min(cw - pw_hit - 56, int(bx0 - 68)), int(by1 + 14)),
        pill_txt,
        font=f_hit,
        fill=(13, 17, 23, 235),
        text_color=ACCENT_CORAL,
        outline=ACCENT_CORAL,
        pad_x=12,
        pad_y=6,
        radius=8,
    )

    scene = Image.alpha_composite(scene, overlay)
    card = _compose_card(
        scene,
        index=4,
        task_name="gui_grounding",
        title="GUI & Screen Element Grounding",
        prompt_text=sft["messages"][1]["content"],
        accent=ACCENT_INDIGO,
        scores=scores,
        json_snippet=sft["ground_truth_json"],
        metric_pills=[
            f"Hit: {scores['r_hit']:.1f}",
            f"BoxIoU: {scores['r_box_iou']:.3f}",
            f"PtDist: {scores['r_point_dist']:.3f}",
        ],
    )
    paths = _save_to_outputs(card, "4_gui_grounding.png")
    return "4_gui_grounding.png", scores, paths


# ============================================================================
# 5. RELATIVE DEPTH & 3D ORIENTED BOXES (Projected 3D wireframe cuboids)
# ============================================================================
def _project_box_3d(
    box_3d: list[float],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> list[tuple[float, float]]:
    """Project [x, y, z, w, h, d, yaw] into 8 2D pixel corners."""
    x, y, z, w, h, d, yaw = box_3d
    # 8 corners in local object frame (y is down in camera coords)
    dx, dy, dz = w / 2.0, h / 2.0, d / 2.0
    local = [
        (-dx, -dy, -dz), (dx, -dy, -dz), (dx, dy, -dz), (-dx, dy, -dz),  # front face (closer)
        (-dx, -dy, dz), (dx, -dy, dz), (dx, dy, dz), (-dx, dy, dz),      # back face (farther)
    ]
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    pts_2d: list[tuple[float, float]] = []
    for lx, ly, lz in local:
        rx = lx * cos_y + lz * sin_y + x
        ry = ly + y
        rz = -lx * sin_y + lz * cos_y + z
        rz = max(0.2, rz)
        u = fx * (rx / rz) + cx
        v = fy * (ry / rz) + cy
        pts_2d.append((u, v))
    return pts_2d


def render_depth_3d() -> tuple[str, dict[str, float], list[Path]]:
    cw, ch = 1200, 740
    scene = Image.new("RGBA", (cw, ch), (18, 24, 36, 255))
    draw = ImageDraw.Draw(scene)

    horizon_y = int(ch * 0.42)
    # Sky gradient
    for y in range(horizon_y):
        t = y / horizon_y
        draw.line([(0, y), (cw, y)], fill=(int(18 + 30 * t), int(28 + 42 * t), int(52 + 50 * t), 255))
    # Asphalt road + shoulders
    for y in range(horizon_y, ch):
        t = (y - horizon_y) / (ch - horizon_y)
        draw.line([(0, y), (cw, y)], fill=(int(34 + 14 * t), int(38 + 14 * t), int(46 + 16 * t), 255))

    # Perspective road trapezoid & dashed center lane
    vx, vy = cw * 0.50, horizon_y
    draw.polygon([(vx - 110, vy), (vx + 110, vy), (cw + 160, ch), (-160, ch)], fill=(46, 52, 62, 255))
    draw.line([(vx - 110, vy), (-160, ch)], fill=(203, 213, 225, 180), width=3)
    draw.line([(vx + 110, vy), (cw + 160, ch)], fill=(203, 213, 225, 180), width=3)
    _draw_dashed_line(draw, (vx, vy + 10), (vx, ch), fill=(245, 158, 11), width=4, dash_len=24, gap_len=18)

    # Pinhole camera intrinsics
    fx, fy = 820.0, 820.0
    cx, cy = cw * 0.50, float(horizon_y)

    # 3 objects at distinct depths (camera y increases downward; ground plane at y = +1.55m)
    gt_objects = [
        {
            "label": "traffic cone",
            "depth_m": 2.9,
            "box_3d": [-0.88, 0.96, 2.90, 0.48, 0.68, 0.48, 0.12],
            "color": ACCENT_CORAL,
        },
        {
            "label": "delivery van",
            "depth_m": 6.4,
            "box_3d": [1.35, 0.65, 6.40, 1.85, 1.80, 3.60, -0.18],
            "color": ACCENT_AMBER,
        },
        {
            "label": "sedan",
            "depth_m": 12.8,
            "box_3d": [-1.85, 0.90, 12.80, 1.85, 1.30, 4.10, 0.08],
            "color": ACCENT_CYAN,
        },
    ]

    # Compute exact projected box_2d in [0, 1000] for each object
    sft_objs: list[dict[str, Any]] = []
    for obj in gt_objects:
        corners = _project_box_3d(obj["box_3d"], fx, fy, cx, cy)
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        box_2d = [
            max(0, min(1000, int(round(min(ys) * 1000.0 / ch)))),
            max(0, min(1000, int(round(min(xs) * 1000.0 / cw)))),
            max(0, min(1000, int(round(max(ys) * 1000.0 / ch)))),
            max(0, min(1000, int(round(max(xs) * 1000.0 / cw)))),
        ]
        sft_objs.append(
            {
                "label": obj["label"],
                "depth_m": obj["depth_m"],
                "box_2d": box_2d,
                "box_3d": obj["box_3d"],
            }
        )

    sft = depth_3d.format_sft_example("synthetic/street_depth3d.png", sft_objs)

    # Realistic predicted 3D boxes (tiny depth/center perturbation -> preserves exact depth ordering!)
    pred_objs = []
    for i, o in enumerate(sft["ground_truth"]["objects"]):
        b3 = list(o["box_3d"])
        b3[0] = round(b3[0] + (0.04 if i % 2 == 0 else -0.05), 3)
        b3[2] = round(b3[2] + (0.08 if i % 2 == 0 else -0.06), 3)
        pred_objs.append(
            {
                "label": o["label"],
                "depth_m": round(o["depth_m"] + (0.08 if i % 2 == 0 else -0.06), 2),
                "box_2d": o["box_2d"],
                "box_3d": b3,
            }
        )
    pred_payload = {"objects": pred_objs, "relations": sft["ground_truth"]["relations"]}
    scores = depth_3d.score_completion(json.dumps(pred_payload, separators=(",", ":")), sft["ground_truth"])

    # Draw 3D cuboids back-to-front (painter's algorithm)
    overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # front face
        (4, 5), (5, 6), (6, 7), (7, 4),  # back face
        (0, 4), (1, 5), (2, 6), (3, 7),  # connecting depth rails
    ]
    for obj, pred_o in reversed(list(zip(gt_objects, pred_objs))):
        col = obj["color"]
        c_pts = _project_box_3d(pred_o["box_3d"], fx, fy, cx, cy)
        # Shaded back/top/front faces for crisp 3D volume
        odraw.polygon([c_pts[4], c_pts[5], c_pts[6], c_pts[7]], fill=(*col, 32))
        odraw.polygon([c_pts[0], c_pts[1], c_pts[5], c_pts[4]], fill=(*col, 48))
        odraw.polygon([c_pts[0], c_pts[1], c_pts[2], c_pts[3]], fill=(*col, 72))
        for a, b in edges:
            odraw.line([c_pts[a], c_pts[b]], fill=col, width=3)
        # Depth badge above front top edge
        top_x = int(min(p[0] for p in c_pts[:4]))
        top_y = max(16, int(min(p[1] for p in c_pts) - 36))
        _draw_pill(
            odraw,
            (top_x, top_y),
            f"{pred_o['label']}  •  {pred_o['depth_m']:.1f}m",
            font=_load_font(15, bold=True),
            fill=(13, 17, 23, 232),
            text_color=col,
            outline=col,
            pad_x=12,
            pad_y=5,
            radius=8,
        )

    # Front -> Back ordering legend panel (top-left)
    odraw.rounded_rectangle([18, 18, 465, 118], radius=12, fill=(13, 17, 23, 225), outline=BORDER_SUBTLE, width=1)
    odraw.text((34, 28), "DEPTH ORDERING (FRONT -> BACK)", font=_load_font(13, bold=True), fill=TEXT_SECONDARY)
    order_str = "traffic cone (2.9m)  <  delivery van (6.4m)  <  sedan (12.8m)"
    odraw.text((34, 52), order_str, font=_load_font(14, bold=True), fill=TEXT_PRIMARY)
    # Mini color depth bar
    bar_x0, bar_y0, bar_w, bar_h = 34, 84, 396, 16
    for i in range(bar_w):
        t = i / max(1, bar_w - 1)
        if t < 0.5:
            u = t * 2.0
            c = (
                int(ACCENT_CORAL[0] * (1 - u) + ACCENT_AMBER[0] * u),
                int(ACCENT_CORAL[1] * (1 - u) + ACCENT_AMBER[1] * u),
                int(ACCENT_CORAL[2] * (1 - u) + ACCENT_AMBER[2] * u),
                255,
            )
        else:
            u = (t - 0.5) * 2.0
            c = (
                int(ACCENT_AMBER[0] * (1 - u) + ACCENT_CYAN[0] * u),
                int(ACCENT_AMBER[1] * (1 - u) + ACCENT_CYAN[1] * u),
                int(ACCENT_AMBER[2] * (1 - u) + ACCENT_CYAN[2] * u),
                255,
            )
        odraw.line([(bar_x0 + i, bar_y0), (bar_x0 + i, bar_y0 + bar_h)], fill=c)
    f_tiny = _load_font(11, bold=True)
    odraw.text((bar_x0 + 4, bar_y0 + 1), "NEAR (2m)", font=f_tiny, fill=(13, 17, 23))
    odraw.text((bar_x0 + bar_w - 66, bar_y0 + 1), "FAR (15m)", font=f_tiny, fill=(13, 17, 23))

    scene = Image.alpha_composite(scene, overlay)
    card = _compose_card(
        scene,
        index=5,
        task_name="depth_3d",
        title="Relative Depth Ordering & 3D Oriented Cuboids",
        prompt_text=sft["messages"][1]["content"],
        accent=ACCENT_CORAL,
        scores=scores,
        json_snippet=sft["ground_truth_json"],
        metric_pills=[
            f"DepthRank: {scores['r_depth_rank']:.2f}",
            f"3D-IoU: {scores['r_3d_iou']:.3f}",
            f"Rels: {scores['r_relations']:.2f}",
        ],
    )
    paths = _save_to_outputs(card, "5_depth_3d.png")
    return "5_depth_3d.png", scores, paths


# ============================================================================
# 6. DOCUMENT OCR & DIAGRAM PARSING (Invoice + Table + Bar Chart + Polygons)
# ============================================================================
def render_doc_ocr_diagram() -> tuple[str, dict[str, float], list[Path]]:
    cw, ch = 1200, 760
    scene = Image.new("RGBA", (cw, ch), (24, 30, 42, 255))
    draw = ImageDraw.Draw(scene)

    # Realistic white document page on left-center + OCR callout sidebar on right
    page_x0, page_y0, page_x1, page_y1 = 44, 24, 796, ch - 24
    # Drop shadow
    draw.rounded_rectangle([page_x0 + 8, page_y0 + 10, page_x1 + 8, page_y1 + 10], radius=10, fill=(8, 10, 16, 180))
    draw.rounded_rectangle([page_x0, page_y0, page_x1, page_y1], radius=8, fill=(252, 252, 253, 255), outline=(203, 213, 225, 255), width=2)

    f_doc_h1 = _load_font(22, bold=True)
    f_doc_sub = _load_font(14, bold=False)
    f_doc_b = _load_font(14, bold=True)
    f_doc_sm = _load_font(13, bold=False)
    f_mono = _load_font(12, bold=False, mono=True)

    # Region 1: Header Text block
    reg_text_bbox = [76, 52, 764, 152]
    draw.text((88, 62), "ACME AI LABS — Q4 COMPUTE INVOICE", font=f_doc_h1, fill=(15, 23, 42))
    draw.text((88, 96), "Invoice #INV-2026-042  |  Date: Dec 03, 2026  |  Terms: Net 30", font=f_doc_sub, fill=(71, 85, 105))
    draw.text((88, 120), "Bill To: Halo Post-Training Team, San Francisco, CA", font=f_doc_sub, fill=(71, 85, 105))

    # Region 2: Table block
    reg_table_bbox = [76, 182, 764, 412]
    ty0 = 192
    # Table header
    draw.rectangle([88, ty0, 752, ty0 + 38], fill=(226, 232, 240, 255), outline=(148, 163, 184, 255), width=1)
    draw.text((104, ty0 + 10), "Description", font=f_doc_b, fill=(15, 23, 42))
    draw.text((430, ty0 + 10), "Hours", font=f_doc_b, fill=(15, 23, 42))
    draw.text((535, ty0 + 10), "Rate", font=f_doc_b, fill=(15, 23, 42))
    draw.text((645, ty0 + 10), "Amount", font=f_doc_b, fill=(15, 23, 42))

    rows = [
        ("H100 8x Cluster (SFT + SMPO)", "120", "$110/hr", "$13,200.00"),
        ("NVMe Dataset Storage (50 TB)", "720", "$4.50/hr", "$3,240.00"),
        ("SAM 3 Distillation Pipeline", "40", "$50.25/hr", "$2,010.00"),
        ("TOTAL DUE (USD)", "", "", "$18,450.00"),
    ]
    for r_idx, (desc, hrs, rate, amt) in enumerate(rows):
        ry = ty0 + 38 + r_idx * 42
        bg_r = (241, 245, 249, 255) if r_idx == 3 else (255, 255, 255, 255)
        draw.rectangle([88, ry, 752, ry + 42], fill=bg_r, outline=(203, 213, 225, 255), width=1)
        fn = f_doc_b if r_idx == 3 else f_doc_sm
        draw.text((104, ry + 12), desc, font=fn, fill=(15, 23, 42))
        draw.text((436, ry + 12), hrs, font=fn, fill=(51, 65, 85))
        draw.text((535, ry + 12), rate, font=fn, fill=(51, 65, 85))
        draw.text((645, ry + 12), amt, font=fn, fill=(15, 23, 42))

    # Region 3: Embedded Figure (Bar chart)
    reg_fig_bbox = [76, 444, 764, 704]
    draw.rectangle([88, 454, 752, 694], fill=(248, 250, 252, 255), outline=(203, 213, 225, 255), width=1)
    draw.text((106, 466), "Figure 1: Monthly Compute Spend ($k)", font=f_doc_b, fill=(15, 23, 42))
    # Axes
    ax_x0, ax_y0, ax_x1, ax_y1 = 136, 654, 710, 504
    draw.line([(ax_x0, ax_y1), (ax_x0, ax_y0), (ax_x1, ax_y0)], fill=(100, 116, 139, 255), width=2)
    bars = [("Sep", 9.4), ("Oct", 12.8), ("Nov", 15.2), ("Dec", 18.5)]
    for b_i, (month, val) in enumerate(bars):
        bx = ax_x0 + 48 + b_i * 134
        bh = int(val / 20.0 * 135)
        b_col = (124, 58, 237, 255) if b_i == 3 else (99, 102, 241, 255)
        draw.rounded_rectangle([bx, ax_y0 - bh, bx + 68, ax_y0], radius=4, fill=b_col)
        draw.text((bx + 14, ax_y0 - bh - 20), f"${val:.1f}k", font=f_doc_sm, fill=(15, 23, 42))
        draw.text((bx + 20, ax_y0 + 8), month, font=f_doc_sm, fill=(71, 85, 105))

    # Exercise doc_ocr_diagram.format_sft_example and score_completion
    raw_regions = [
        {
            "type": "text",
            "bbox": reg_text_bbox,
            "text": "ACME AI LABS - Q4 COMPUTE INVOICE #INV-2026-042",
        },
        {
            "type": "table",
            "bbox": reg_table_bbox,
            "text": "H100 8x Cluster $13,200 | NVMe Storage $3,240 | SAM 3 $2,010 | TOTAL DUE $18,450.00",
        },
        {
            "type": "figure",
            "bbox": reg_fig_bbox,
            "text": "Figure 1: Monthly Compute Spend ($k) Sep 9.4, Oct 12.8, Nov 15.2, Dec 18.5",
        },
    ]
    sft = doc_ocr_diagram.format_sft_example(
        image_path="synthetic/invoice_q4_p1.png",
        regions=raw_regions,
        image_width=cw,
        image_height=ch,
    )

    # Realistic prediction with tiny polygon offset and 1 minor OCR character diff
    pred_regions = json.loads(sft["ground_truth_json"])
    pred_regions[0]["text"] = "ACME AI LABS - Q4 COMPUTE INVOICE #INV-2026-042"
    pred_regions[1]["text"] = "H100 8x Cluster $13,200 | NVMe Storage $3,240 | SAM3 $2,010 | TOTAL DUE $18,450.00"
    for r in pred_regions:
        r["polygon"] = [[min(1000, max(0, y + 3)), min(1000, max(0, x - 3))] for y, x in r["polygon"]]
    scores = doc_ocr_diagram.score_completion(json.dumps(pred_regions, separators=(",", ":")), sft["ground_truth"])

    # Overlay color-coded polygons + right-hand OCR extraction callout cards
    overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    type_colors = {
        "text": ACCENT_CYAN,
        "table": ACCENT_EMERALD,
        "figure": ACCENT_PURPLE,
    }
    callout_ys = [52, 232, 464]
    for idx_r, reg in enumerate(pred_regions):
        col = type_colors[reg["type"]]
        pts = _norm_poly_to_px(reg["polygon"], cw, ch)
        odraw.polygon(pts, fill=(*col, 38))
        odraw.line(pts + [pts[0]], fill=col, width=3)
        # Tag pill on top-left of polygon
        _draw_pill(
            odraw,
            (int(pts[0][0] + 6), int(pts[0][1] - 14)),
            reg["type"].upper(),
            font=_load_font(12, bold=True),
            fill=col,
            text_color=(10, 14, 20),
            pad_x=8,
            pad_y=3,
            radius=6,
        )
        # Connector line to right sidebar callout card
        cy_card = callout_ys[idx_r]
        right_edge_x = max(p[0] for p in pts)
        mid_y = 0.5 * (min(p[1] for p in pts) + max(p[1] for p in pts))
        _draw_dashed_line(odraw, (right_edge_x, mid_y), (824, cy_card + 44), fill=col, width=2, dash_len=6, gap_len=4)

        # Callout card
        odraw.rounded_rectangle([824, cy_card, cw - 24, cy_card + 132], radius=10, fill=(13, 17, 23, 235), outline=col, width=2)
        odraw.text((840, cy_card + 12), f"EXTRACTED [{reg['type'].upper()}]", font=_load_font(13, bold=True), fill=col)
        wrapped = _wrap_monospace(reg["text"], max_chars=36, max_lines=4)
        for wl_i, wl in enumerate(wrapped):
            odraw.text((840, cy_card + 36 + wl_i * 21), wl, font=f_mono, fill=TEXT_PRIMARY)

    scene = Image.alpha_composite(scene, overlay)
    card = _compose_card(
        scene,
        index=6,
        task_name="doc_ocr_diagram",
        title="Grounded Document OCR & Diagram Parsing",
        prompt_text=sft["messages"][1]["content"],
        accent=ACCENT_PURPLE,
        scores=scores,
        json_snippet=sft["ground_truth_json"],
        metric_pills=[
            f"PolyIoU: {scores['r_poly_iou']:.3f}",
            f"ANLS: {scores['r_anls']:.3f}",
            f"Type: {scores['r_type']:.2f}",
        ],
    )
    paths = _save_to_outputs(card, "6_doc_ocr_diagram.png")
    return "6_doc_ocr_diagram.png", scores, paths


# ============================================================================
# 7. VIDEO INSTANCE TRACKING (3-frame horizontal filmstrip + trajectories)
# ============================================================================
def render_video_tracking() -> tuple[str, dict[str, float], list[Path]]:
    fw, fh = 420, 420
    gap = 18
    cw = fw * 3 + gap * 2 + 24
    ch = fh + 92  # room for filmstrip top/bottom perforations + trajectory legend

    # Define 3-frame tracks for 2 moving objects in [0, 1000]
    gt_tracks: list[dict[str, Any]] = []
    car_centers: list[tuple[int, int]] = []
    cyc_centers: list[tuple[int, int]] = []
    for f_idx in range(3):
        # obj_1: red car moving left -> right along upper lane
        cx1 = 230 + f_idx * 265
        cy1 = 365
        car_centers.append((cy1, cx1))
        car_poly = [
            [cy1 - 75, cx1 - 125],
            [cy1 - 75, cx1 + 110],
            [cy1 - 45, cx1 + 145],
            [cy1 + 75, cx1 + 145],
            [cy1 + 75, cx1 - 125],
        ]
        # obj_2: cyclist moving right -> left along lower bike lane
        cx2 = 770 - f_idx * 255
        cy2 = 710
        cyc_centers.append((cy2, cx2))
        cyc_poly = [
            [cy2 - 65, cx2 - 95],
            [cy2 - 80, cx2 + 10],
            [cy2 - 55, cx2 + 95],
            [cy2 + 65, cx2 + 85],
            [cy2 + 65, cx2 - 95],
        ]
        gt_tracks.append({"frame_idx": f_idx, "track_id": "obj_1", "label": "red car", "polygon": car_poly})
        gt_tracks.append({"frame_idx": f_idx, "track_id": "obj_2", "label": "cyclist", "polygon": cyc_poly})

    sft = video_tracking.format_sft_example(
        frame_paths=["synthetic/frame_0.png", "synthetic/frame_1.png", "synthetic/frame_2.png"],
        tracks=gt_tracks,
        concept="red car and cyclist",
    )

    # Realistic predicted tracks (consistent track_ids, tiny polygon jitter -> 0 ID switches!)
    pred_tracks = json.loads(sft["ground_truth_json"])
    for idx_t, t in enumerate(pred_tracks):
        dy = 6 if idx_t % 2 == 0 else -5
        dx = 7 if idx_t % 3 == 0 else -6
        t["polygon"] = [[max(0, min(1000, y + dy)), max(0, min(1000, x + dx))] for y, x in t["polygon"]]
    scores = video_tracking.score_completion(json.dumps(pred_tracks, separators=(",", ":")), sft["ground_truth"])

    scene = Image.new("RGBA", (cw, ch), (14, 18, 26, 255))
    draw = ImageDraw.Draw(scene)

    # Filmstrip sprocket holes top & bottom
    for sx in range(18, cw - 18, 36):
        draw.rounded_rectangle([sx, 8, sx + 18, 20], radius=3, fill=(38, 45, 58, 255))
        draw.rounded_rectangle([sx, ch - 20, sx + 18, ch - 8], radius=3, fill=(38, 45, 58, 255))

    f_hdr = _load_font(15, bold=True)
    f_tag = _load_font(13, bold=True)
    track_colors = {"obj_1": ACCENT_CORAL, "obj_2": ACCENT_CYAN}

    for f_idx in range(3):
        fx0 = 12 + f_idx * (fw + gap)
        fy0 = 48

        # Frame header pill
        _draw_pill(
            draw,
            (fx0, 24),
            f"FRAME {f_idx}   (t = {f_idx * 0.5:.1f}s)",
            font=f_hdr,
            fill=(24, 31, 44, 255),
            text_color=TEXT_PRIMARY,
            outline=BORDER_SUBTLE,
            pad_x=10,
            pad_y=3,
            radius=6,
        )

        # Draw overhead street frame
        frame = Image.new("RGBA", (fw, fh), (44, 50, 60, 255))
        fd = ImageDraw.Draw(frame)
        # Sidewalk top & bottom
        fd.rectangle([0, 0, fw, 68], fill=(74, 82, 94, 255))
        fd.rectangle([0, fh - 56, fw, fh], fill=(74, 82, 94, 255))
        # Bike lane stripe
        fd.rectangle([0, int(fh * 0.60), fw, fh - 56], fill=(38, 56, 66, 255))
        fd.line([(0, int(fh * 0.60)), (fw, int(fh * 0.60))], fill=(226, 232, 240, 200), width=2)
        # Dashed yellow road divider
        _draw_dashed_line(fd, (10, int(fh * 0.36)), (fw - 10, int(fh * 0.36)), fill=(245, 158, 11), width=3, dash_len=20, gap_len=16)

        # Draw stylized top-down red car & cyclist at frame f_idx
        cy1, cx1 = car_centers[f_idx]
        c1x, c1y = _norm_to_px(cy1, cx1, fw, fh)
        fd.rounded_rectangle([c1x - 48, c1y - 26, c1x + 52, c1y + 26], radius=10, fill=(195, 42, 54, 255), outline=(120, 22, 30, 255), width=2)
        fd.rounded_rectangle([c1x - 16, c1y - 19, c1x + 24, c1y + 19], radius=5, fill=(30, 41, 59, 255))  # windshield/roof

        cy2, cx2 = cyc_centers[f_idx]
        c2x, c2y = _norm_to_px(cy2, cx2, fw, fh)
        fd.line([(c2x - 32, c2y), (c2x + 32, c2y)], fill=(203, 213, 225, 255), width=4)  # bike frame
        fd.ellipse([c2x - 14, c2y - 14, c2x + 14, c2y + 14], fill=(14, 165, 233, 255), outline=(255, 255, 255, 255), width=2)  # helmet

        # Motion trajectory trail up to current frame
        for prev_f in range(f_idx):
            p_prev = _norm_to_px(*car_centers[prev_f], fw, fh)
            p_next = _norm_to_px(*car_centers[prev_f + 1], fw, fh)
            _draw_dashed_line(fd, p_prev, p_next, fill=ACCENT_CORAL, width=3, dash_len=8, gap_len=5)
            fd.ellipse([p_prev[0] - 4, p_prev[1] - 4, p_prev[0] + 4, p_prev[1] + 4], fill=ACCENT_CORAL)

            q_prev = _norm_to_px(*cyc_centers[prev_f], fw, fh)
            q_next = _norm_to_px(*cyc_centers[prev_f + 1], fw, fh)
            _draw_dashed_line(fd, q_prev, q_next, fill=ACCENT_CYAN, width=3, dash_len=8, gap_len=5)
            fd.ellipse([q_prev[0] - 4, q_prev[1] - 4, q_prev[0] + 4, q_prev[1] + 4], fill=ACCENT_CYAN)

        # Overlay predicted polygons for this frame
        ov = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
        ovd = ImageDraw.Draw(ov)
        for item in pred_tracks:
            if item["frame_idx"] != f_idx:
                continue
            col = track_colors[item["track_id"]]
            pts = _norm_poly_to_px(item["polygon"], fw, fh)
            ovd.polygon(pts, fill=(*col, 62))
            ovd.line(pts + [pts[0]], fill=col, width=3)
            min_x = int(min(p[0] for p in pts))
            min_y = max(6, int(min(p[1] for p in pts) - 28))
            _draw_pill(
                ovd,
                (min(fw - 138, max(6, min_x)), min_y),
                f"{item['track_id']}: {item['label']}",
                font=f_tag,
                fill=(13, 17, 23, 230),
                text_color=col,
                outline=col,
                pad_x=7,
                pad_y=3,
                radius=6,
            )

        frame = Image.alpha_composite(frame, ov)
        scene.paste(frame, (fx0, fy0))
        draw.rectangle([fx0, fy0, fx0 + fw, fy0 + fh], outline=BORDER_SUBTLE, width=2)

    # Zero ID-switch badge top-right of filmstrip
    _draw_pill(
        draw,
        (cw - 245, 22),
        f"ID SWITCHES: {int(scores['id_switches'])}  •  CONSISTENT",
        font=_load_font(13, bold=True),
        fill=(20, 48, 36, 255),
        text_color=ACCENT_EMERALD,
        outline=ACCENT_EMERALD,
        pad_x=10,
        pad_y=4,
        radius=7,
    )

    card = _compose_card(
        scene,
        index=7,
        task_name="video_tracking",
        title="Open-Vocabulary Multi-Frame Video Instance Tracking",
        prompt_text=sft["messages"][1]["content"],
        accent=ACCENT_LIME,
        scores=scores,
        json_snippet=sft["ground_truth_json"],
        metric_pills=[
            f"mIoU: {scores['r_miou']:.3f}",
            f"ID-Consist: {scores['r_id_consistency']:.2f}",
            f"Switches: {int(scores['id_switches'])}",
        ],
    )
    paths = _save_to_outputs(card, "7_video_tracking.png")
    return "7_video_tracking.png", scores, paths


def main() -> None:
    renderers = [
        render_referring_seg,
        render_pointing_count,
        render_pose_keypoints,
        render_gui_grounding,
        render_depth_3d,
        render_doc_ocr_diagram,
        render_video_tracking,
    ]
    results = []
    for fn in renderers:
        name, scores, paths = fn()
        results.append((name, scores, paths))
        sizes = [p.stat().st_size for p in paths]
        print(f"[OK] {name:24s} reward={scores['reward']:.3f}  bytes={sizes}  scores={ {k: round(v, 3) for k, v in scores.items()} }")

    print(f"\nGenerated {len(results)}/7 CV sample PNGs across {len(OUTPUT_DIRS)} output directories.")


if __name__ == "__main__":
    main()
