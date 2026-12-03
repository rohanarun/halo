#!/usr/bin/env python3
"""Render side-by-side Ground Truth (SAM 3) vs Predicted (Gemma 4) polygon segmentation overlays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

PALETTE = [
    (0, 210, 120),
    (255, 90, 90),
    (60, 160, 255),
    (255, 190, 40),
    (200, 90, 255),
    (0, 220, 220),
]


def _scale_polygon(poly: list[list[float]], width: int, height: int) -> list[tuple[float, float]]:
    """Convert [0, 1000] normalized [[y, x], ...] polygon to pixel [(x, y), ...]."""
    pts: list[tuple[float, float]] = []
    for pt in poly:
        if len(pt) != 2:
            continue
        y_norm, x_norm = float(pt[0]), float(pt[1])
        x = max(0.0, min(float(width - 1), x_norm * width / 1000.0))
        y = max(0.0, min(float(height - 1), y_norm * height / 1000.0))
        pts.append((x, y))
    return pts


def _scale_box(box_2d: list[float], width: int, height: int) -> tuple[float, float, float, float] | None:
    if not isinstance(box_2d, list) or len(box_2d) != 4:
        return None
    ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
    return (
        max(0.0, min(float(width - 1), xmin * width / 1000.0)),
        max(0.0, min(float(height - 1), ymin * height / 1000.0)),
        max(0.0, min(float(width - 1), xmax * width / 1000.0)),
        max(0.0, min(float(height - 1), ymax * height / 1000.0)),
    )


def _draw_overlay(
    image: Image.Image,
    items: list[dict[str, Any]],
    title: str,
    fill_alpha: int = 90,
) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    w, h = base.size

    for idx, item in enumerate(items):
        color = PALETTE[idx % len(PALETTE)]
        poly = item.get("polygon") or []
        pts = _scale_polygon(poly, w, h)
        if len(pts) >= 3:
            draw_ov.polygon(pts, fill=(*color, fill_alpha), outline=(*color, 255))
            # Thicker outline
            draw_ov.line(pts + [pts[0]], fill=(*color, 255), width=max(2, int(min(w, h) * 0.005)))

        box = _scale_box(item.get("box_2d"), w, h) if "box_2d" in item else None
        if box is not None:
            draw_ov.rectangle(box, outline=(*color, 220), width=max(2, int(min(w, h) * 0.003)))

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    # Add top banner
    banner_h = max(36, int(h * 0.06))
    canvas = Image.new("RGB", (w, h + banner_h), (24, 24, 28))
    canvas.paste(composed, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", max(16, int(banner_h * 0.52)))
    except Exception:
        font = ImageFont.load_default()
    draw.text((12, max(6, int(banner_h * 0.2))), title, fill=(245, 245, 245), font=font)
    return canvas


def _parse_pred_items(entry: dict[str, Any]) -> list[dict[str, Any]]:
    raw = str(entry.get("prediction", "")).strip()
    try:
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict) and "polygon" in x]
    except Exception:
        pass
    return [{"polygon": p} for p in entry.get("pred_polygons", [])]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render GT vs Gemma 4 predicted segmentation overlays")
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--only-positive", action="store_true", default=True)
    parser.add_argument("--model-label", type=str, default="Gemma 4 SFT")
    args = parser.parse_args()

    eval_data = json.loads(args.eval_json.read_text(encoding="utf-8"))
    val_rows: dict[str, dict[str, Any]] = {}
    with args.val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            val_rows[str(r["id"])] = r

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []

    for entry in eval_data["target"]["per_example"]:
        ex_id = str(entry["id"])
        if args.only_positive and entry.get("is_negative"):
            continue
        row = val_rows.get(ex_id)
        if not row:
            continue
        img_name = Path(row["image_path"]).name
        img_path = args.images_dir / img_name
        if not img_path.exists():
            print(f"Skipping {ex_id}: image not found at {img_path}")
            continue

        img = Image.open(img_path).convert("RGB")
        gt_raw = row.get("ground_truth", row.get("ground_truth_json", "[]"))
        gt_items = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
        pred_items = _parse_pred_items(entry)

        concept = entry.get("concept", row.get("concept", ""))
        u_iou = entry.get("union_iou", 0.0)
        h_iou = entry.get("hungarian_iou", 0.0)

        left = _draw_overlay(img, gt_items, f"GT (SAM 3) | '{concept}' | n={len(gt_items)}")
        right = _draw_overlay(
            img,
            pred_items,
            f"{args.model_label} | '{concept}' | n={len(pred_items)} | IoU={u_iou:.3f} (H-IoU={h_iou:.3f})",
        )

        gap = 8
        combined = Image.new("RGB", (left.width + right.width + gap, max(left.height, right.height)), (16, 16, 20))
        combined.paste(left, (0, 0))
        combined.paste(right, (left.width + gap, 0))

        out_path = args.output_dir / f"seg_{ex_id}.png"
        combined.save(out_path)
        rendered.append(out_path)
        print(f"Saved {out_path} (n_pred={len(pred_items)}, union_iou={u_iou:.3f}, hungarian_iou={h_iou:.3f})")

    print(f"Rendered {len(rendered)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
