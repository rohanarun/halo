#!/usr/bin/env python3
"""
5-Panel Cross-Model Side-by-Side Real-Inference Comparison Renderer.

Reads the 4 real eval JSONs in `data/smoke_inspect/`:
  - eval_sv13_qwen35.json     (Qwen 3.5-9B, ft-hf)
  - eval_sv13_gemma4.json     (Gemma 4 E4B, ft-gemma)
  - eval_sv13_inkling2.json   (Inkling 2 Mini, ft-inkling)
  - eval_sv13_ministral3.json (Ministral 3 8B, ft-mistral)

And renders crisp 5-panel comparison PNGs:
  1. Ground Truth | 2. Qwen 3.5-9B (ft-hf) | 3. Gemma 4 E4B (ft-gemma) | 4. Inkling 2 Mini (ft-inkling) | 5. Ministral 3 8B (ft-mistral)

for 7 diverse showcase tasks covering classic CV and reasoning-CV:
  1. referring_seg
  2. pose_keypoints
  3. gui_grounding
  4. counterfactual_physics
  5. meaningful_absence
  6. gaze_intent
  7. causal_hazard

Reuses drawing helpers from `scripts/vision/render_multitask_comparisons.py` and
`scripts/vision/reasoning/eval_and_render_reasoning.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vision import render_multitask_comparisons as rmc  # noqa: E402
from scripts.vision.reasoning import eval_and_render_reasoning as err  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "key": "qwen35",
        "title": "2. Qwen 3.5-9B (ft-hf)",
        "json": "eval_sv13_qwen35.json",
        "accent": (56, 189, 248),    # cyan
    },
    {
        "key": "gemma4",
        "title": "3. Gemma 4 E4B (ft-gemma)",
        "json": "eval_sv13_gemma4.json",
        "accent": (46, 204, 113),    # emerald
    },
    {
        "key": "inkling2",
        "title": "4. Inkling 2 Mini (ft-inkling)",
        "json": "eval_sv13_inkling2.json",
        "accent": (168, 85, 247),    # purple
    },
    {
        "key": "ministral3",
        "title": "5. Ministral 3 8B (ft-mistral)",
        "json": "eval_sv13_ministral3.json",
        "accent": (245, 158, 11),    # amber
    },
]

SHOWCASE_TASKS: list[tuple[int, str, str, str]] = [
    (1, "referring_seg", "Referring & Reasoning Segmentation", "CLASSIC CV"),
    (2, "pose_keypoints", "Pose & Keypoint Estimation", "CLASSIC CV"),
    (3, "gui_grounding", "GUI & Screen Grounding", "CLASSIC CV"),
    (4, "counterfactual_physics", "Counterfactual Physics", "REASONING-CV"),
    (5, "meaningful_absence", "Meaningful Absence", "REASONING-CV"),
    (6, "gaze_intent", "Gaze & Intent Grounding", "REASONING-CV"),
    (7, "causal_hazard", "Causal Hazard Detection", "REASONING-CV"),
]

CLASSIC_TASKS = {"referring_seg", "pose_keypoints", "gui_grounding"}
REASONING_TASKS = {"counterfactual_physics", "meaningful_absence", "gaze_intent", "causal_hazard"}

# Dark slate editorial palette (consistent with render_multitask_comparisons)
BG_CARD = rmc.BG_CARD
BG_HEADER = rmc.BG_HEADER
BG_PANEL_HDR = rmc.BG_PANEL_HDR
BG_FOOTER = rmc.BG_FOOTER
BORDER_SUBTLE = rmc.BORDER_SUBTLE
TEXT_PRIMARY = rmc.TEXT_PRIMARY
TEXT_SECONDARY = rmc.TEXT_SECONDARY

ACCENT_EMERALD = rmc.ACCENT_EMERALD
ACCENT_CYAN = rmc.ACCENT_CYAN
ACCENT_AMBER = rmc.ACCENT_AMBER
ACCENT_CORAL = rmc.ACCENT_CORAL
ACCENT_PURPLE = rmc.ACCENT_PURPLE


# ---------------------------------------------------------------------------
# Selection & Image Resolution
# ---------------------------------------------------------------------------


def _is_nonempty_gt(gt_raw: Any) -> bool:
    try:
        parsed = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
    except Exception:
        return bool(gt_raw)
    if isinstance(parsed, list):
        return len(parsed) > 0
    if isinstance(parsed, dict):
        return len(parsed) > 0
    return bool(parsed)


def pick_best_common_example(
    task: str,
    target_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]],
) -> tuple[str, float]:
    """
    Pick the held-out example ID present in all 4 models with the highest average
    tuned reward across the 4 models. Prefer non-empty GT examples so visual
    comparisons actually display rich polygons/skeletons/rays/hazards.
    """
    id_sets = [
        {eid for (tk, eid) in entries if tk == task}
        for entries in target_by_model.values()
    ]
    common_ids = sorted(set.intersection(*id_sets))
    if not common_ids:
        raise ValueError(f"No common example IDs across all 4 models for task={task!r}")

    first_model = next(iter(target_by_model.values()))
    nonempty_ids = [
        eid for eid in common_ids if _is_nonempty_gt(first_model[(task, eid)].get("ground_truth_json"))
    ]
    pool = nonempty_ids if nonempty_ids else common_ids

    best_id = ""
    best_avg = -1.0
    for eid in pool:
        avg = sum(float(entries[(task, eid)]["reward"]) for entries in target_by_model.values()) / len(target_by_model)
        if avg > best_avg:
            best_avg = avg
            best_id = eid
    return best_id, best_avg


def resolve_local_image(raw_path: str, search_roots: list[Path]) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    for root in search_roots:
        resolved = rmc._resolve_image_path(raw_path, root)
        if resolved is not None and resolved.exists():
            return resolved
    raise FileNotFoundError(f"Image not found locally: {raw_path!r} (searched {search_roots})")


# ---------------------------------------------------------------------------
# Overlay Drawing (reusing rmc & err helpers)
# ---------------------------------------------------------------------------


def _reward_color(reward: float) -> tuple[int, int, int]:
    if reward >= 0.80:
        return ACCENT_EMERALD
    if reward >= 0.40:
        return ACCENT_AMBER
    return ACCENT_CORAL


def _draw_panel_overlay(
    task: str,
    base_img: Image.Image,
    raw_payload: Any,
    gt_nonempty: bool,
    *,
    is_gt: bool,
    reward: float | None,
) -> tuple[Image.Image, list[str], tuple[str, tuple[int, int, int]] | None]:
    """
    Draw task-specific overlay onto `base_img` (already resized to display size).
    Returns `(annotated_img, footer_lines, corner_badge)`.
    """
    footer_lines: list[str] = []
    corner_badge: tuple[str, tuple[int, int, int]] | None = None

    if task in CLASSIC_TASKS:
        expect_type = rmc._expect_json_type(task)
        parsed, valid = rmc._extract_json_payload(raw_payload, expect_type)

        if not valid:
            ann = rmc._draw_status_badge_on_image(
                base_img,
                "INVALID JSON",
                rmc._truncate(str(raw_payload or "(empty)"), 42),
                ACCENT_CORAL,
            )
            return ann, [f"Invalid JSON: {rmc._truncate(str(raw_payload or ''), 90)}"], None

        if task == "referring_seg":
            ann, drawn = rmc._draw_referring_seg(base_img, parsed)
            items = parsed if isinstance(parsed, list) else []
            if drawn == 0 and gt_nonempty and not is_gt:
                ann = rmc._draw_status_badge_on_image(
                    base_img,
                    "MISS (returned [])",
                    "No matching object segmented",
                    ACCENT_CORAL,
                )
                return ann, ["Returned [] (missed target)"], None
            labels = [str(it.get("label", "obj")) for it in items if isinstance(it, dict)]
            footer_lines.append(f"Segmented: {', '.join(labels[:3])}" if labels else f"{drawn} instance(s)")

        elif task == "pose_keypoints":
            ann, drawn = rmc._draw_pose_keypoints(base_img, parsed)
            items = parsed if isinstance(parsed, list) else []
            kp_counts = [
                len(it.get("keypoints", {}))
                for it in items
                if isinstance(it, dict) and isinstance(it.get("keypoints"), dict)
            ]
            if drawn == 0 and gt_nonempty and not is_gt:
                ann = rmc._draw_status_badge_on_image(
                    base_img,
                    "MISS (no pose)",
                    "No person/keypoints predicted",
                    ACCENT_CORAL,
                )
                return ann, ["No pose keypoints predicted"], None
            footer_lines.append(f"{len(items)} person(s) | keypoints: {kp_counts[0] if kp_counts else 0}/17")

        elif task == "gui_grounding":
            ann, drawn = rmc._draw_gui_grounding(base_img, parsed)
            if drawn == 0 and gt_nonempty and not is_gt:
                ann = rmc._draw_status_badge_on_image(
                    base_img,
                    "MISS (no UI target)",
                    "No click point or box",
                    ACCENT_CORAL,
                )
                return ann, ["No UI element grounded"], None
            elem = str(parsed.get("element", "")).strip() if isinstance(parsed, dict) else ""
            pt = parsed.get("point") if isinstance(parsed, dict) else None
            pt_str = f"({int(pt[0])}, {int(pt[1])})" if isinstance(pt, list) and len(pt) >= 2 else "?"
            footer_lines.append(f"Click {pt_str}: {elem or 'target'}")
        else:
            ann = base_img.copy()

        if is_gt:
            corner_badge = ("VERIFIED GT", ACCENT_EMERALD)
        elif reward is not None:
            if reward >= 0.80:
                corner_badge = ("HIT", ACCENT_EMERALD)
            elif reward >= 0.40:
                corner_badge = ("PARTIAL", ACCENT_AMBER)
            else:
                corner_badge = ("MISS", ACCENT_CORAL)
        return ann, footer_lines, corner_badge

    # Reasoning-CV tasks: reuse `err.parse_items` and `err.draw_overlay`
    if is_gt:
        parsed_gt = json.loads(raw_payload) if isinstance(raw_payload, str) else raw_payload
        items = parsed_gt if isinstance(parsed_gt, list) else [parsed_gt]
        parse_status = "ok"
    else:
        items, parse_status = err.parse_items(str(raw_payload or ""))

    if items is None:
        ann = rmc._draw_status_badge_on_image(
            base_img,
            "INVALID JSON",
            rmc._truncate(str(raw_payload or "(empty)"), 42),
            ACCENT_CORAL,
        )
        return ann, [f"Invalid JSON: {rmc._truncate(str(raw_payload or ''), 90)}"], None

    # All 4 reasoning images are square, so `err.draw_overlay(base_img, items, base_img.size[0])`
    # preserves exact pixel alignment and draws polygons, boxes, gaze rays, and labels!
    ann, lines = err.draw_overlay(base_img, items, base_img.size[0])

    if len(items) == 0 and gt_nonempty and not is_gt:
        ann = rmc._draw_status_badge_on_image(
            base_img,
            "MISS (returned [])",
            "Predicted empty list on positive scene",
            ACCENT_CORAL,
        )
        return ann, ["Returned [] (missed hazard/target)"], None

    footer_lines = lines if lines else ([f"{len(items)} instance(s)"] if items else ["[] (none)"])

    if is_gt:
        corner_badge = ("VERIFIED GT", ACCENT_EMERALD)
    else:
        if reward is not None and reward >= 0.80:
            corner_badge = ("HIT", ACCENT_EMERALD)
        elif reward is not None and reward >= 0.40:
            corner_badge = ("PARTIAL", ACCENT_AMBER)
        else:
            corner_badge = ("WRONG TARGET" if task == "gaze_intent" and len(items) > 0 else "MISS", ACCENT_CORAL)

    return ann, footer_lines, corner_badge


# ---------------------------------------------------------------------------
# 5-Panel Card Composer
# ---------------------------------------------------------------------------


def render_5panel_card(
    task: str,
    task_title: str,
    category_tag: str,
    example_id: str,
    prompt: str,
    gt_json: str,
    image_path: Path,
    model_entries: list[dict[str, Any]],
    out_paths: list[Path],
    *,
    panel_w: int = 460,
    max_img_h: int = 520,
) -> None:
    with Image.open(image_path) as im:
        src_img = im.convert("RGB")

    # Fit image preserving aspect ratio inside (panel_w, max_img_h)
    fitted = rmc._fit_image(src_img, panel_w, max_img_h)
    img_w, img_h = fitted.size
    gt_nonempty = _is_nonempty_gt(gt_json)

    # Fonts
    f_card_title = rmc._load_font(26, bold=True)
    f_badge = rmc._load_font(13, bold=True)
    f_prompt = rmc._load_font(15, bold=False)
    f_panel_title = rmc._load_font(17, bold=True)
    f_reward_pill = rmc._load_font(14, bold=True)
    f_delta = rmc._load_font(13, mono=True)
    f_corner = rmc._load_font(14, bold=True)
    f_footer = rmc._load_font(13, bold=False)

    # Layout metrics
    n_panels = 5
    outer_pad = 20
    panel_gap = 14
    card_hdr_h = 98
    panel_hdr_h = 74
    panel_foot_h = 84 if task in ("counterfactual_physics", "causal_hazard") else 54

    total_w = 2 * outer_pad + n_panels * panel_w + (n_panels - 1) * panel_gap
    total_h = outer_pad + card_hdr_h + 14 + panel_hdr_h + img_h + panel_foot_h + outer_pad

    canvas = Image.new("RGB", (total_w, total_h), BG_CARD)
    draw = ImageDraw.Draw(canvas)

    # --- Top Card Header ---
    draw.rounded_rectangle(
        [outer_pad, outer_pad, total_w - outer_pad, outer_pad + card_hdr_h],
        radius=12,
        fill=BG_HEADER,
        outline=BORDER_SUBTLE,
        width=1,
    )
    cat_color = ACCENT_CYAN if category_tag == "CLASSIC CV" else ACCENT_PURPLE
    b_box = rmc._draw_pill(
        draw,
        (outer_pad + 16, outer_pad + 14),
        category_tag,
        font=f_badge,
        fill=(*cat_color, 255),
        text_color=(10, 14, 20),
        pad_x=10,
        pad_y=4,
        radius=6,
    )
    draw.text((b_box[2] + 14, outer_pad + 10), f"{task_title} — Cross-Model Real-Inference Comparison", font=f_card_title, fill=TEXT_PRIMARY)

    # Example ID pill on right side of header
    id_text = f"Held-Out Val ID: {example_id}"
    id_tw, _ = rmc._text_size(draw, id_text, f_delta)
    rmc._draw_pill(
        draw,
        (total_w - outer_pad - id_tw - 34, outer_pad + 14),
        id_text,
        font=f_delta,
        fill=BG_PANEL_HDR,
        outline=BORDER_SUBTLE,
        text_color=TEXT_SECONDARY,
        pad_x=10,
        pad_y=5,
        radius=6,
    )

    # Prompt line (wrapped up to 2 lines)
    prompt_clean = " ".join(prompt.split())
    wrapped_prompt = textwrap.wrap(f"Prompt: {prompt_clean}", width=175)[:2]
    for i, ln in enumerate(wrapped_prompt):
        draw.text((outer_pad + 16, outer_pad + 50 + i * 20), ln, font=f_prompt, fill=TEXT_SECONDARY)

    # --- Build 5 panel specs ---
    panels_spec: list[dict[str, Any]] = [
        {
            "title": "1. Ground Truth",
            "accent": ACCENT_EMERALD,
            "is_gt": True,
            "payload": gt_json,
            "reward": None,
            "base_reward": None,
        }
    ]
    for me in model_entries:
        panels_spec.append(
            {
                "title": me["title"],
                "accent": me["accent"],
                "is_gt": False,
                "payload": me["prediction"],
                "reward": me["reward"],
                "base_reward": me["base_reward"],
            }
        )

    panel_top = outer_pad + card_hdr_h + 14

    for idx, spec in enumerate(panels_spec):
        x0 = outer_pad + idx * (panel_w + panel_gap)
        x1 = x0 + panel_w
        y_hdr = panel_top
        y_img = y_hdr + panel_hdr_h
        y_foot = y_img + img_h
        y_bot = y_foot + panel_foot_h

        # Panel outer frame
        draw.rounded_rectangle(
            [x0, y_hdr, x1, y_bot],
            radius=10,
            fill=BG_FOOTER,
            outline=BORDER_SUBTLE,
            width=1,
        )

        # Panel header background
        draw.rectangle([x0 + 1, y_hdr + 1, x1 - 1, y_img - 1], fill=BG_PANEL_HDR)
        # Colored top accent strip
        draw.rectangle([x0 + 1, y_hdr + 1, x1 - 1, y_hdr + 5], fill=spec["accent"])

        # Row 1: Panel title
        draw.text((x0 + 12, y_hdr + 12), spec["title"], font=f_panel_title, fill=TEXT_PRIMARY)

        # Row 2: Reward + Base->Tuned delta (or GT badge)
        if spec["is_gt"]:
            rmc._draw_pill(
                draw,
                (x0 + 12, y_hdr + 40),
                "GROUND TRUTH",
                font=f_reward_pill,
                fill=ACCENT_EMERALD,
                text_color=(10, 14, 20),
                pad_x=9,
                pad_y=3,
                radius=6,
            )
            draw.text((x0 + 150, y_hdr + 44), "Verified Target", font=f_delta, fill=TEXT_SECONDARY)
        else:
            rew = float(spec["reward"])
            base_rew = spec["base_reward"]
            r_col = _reward_color(rew)
            pill_box = rmc._draw_pill(
                draw,
                (x0 + 12, y_hdr + 40),
                f"Reward {rew:.2f}",
                font=f_reward_pill,
                fill=r_col,
                text_color=(10, 14, 20),
                pad_x=9,
                pad_y=3,
                radius=6,
            )
            if base_rew is not None:
                delta = rew - float(base_rew)
                delta_str = f"Base {float(base_rew):.2f} -> {rew:.2f} ({delta:+.2f})"
                d_col = ACCENT_EMERALD if delta > 0.05 else (TEXT_SECONDARY if abs(delta) <= 0.05 else ACCENT_CORAL)
                draw.text((pill_box[2] + 10, y_hdr + 44), delta_str, font=f_delta, fill=d_col)

        # Image area background (in case portrait image is narrower than panel_w)
        draw.rectangle([x0 + 1, y_img, x1 - 1, y_foot - 1], fill=(10, 13, 18))

        # Draw task overlay directly on fitted image
        ann, footer_lines, corner_badge = _draw_panel_overlay(
            task,
            fitted,
            spec["payload"],
            gt_nonempty,
            is_gt=spec["is_gt"],
            reward=spec["reward"],
        )

        # Status badge right-aligned in Row 1 of panel header (never overlaps image content)
        if corner_badge is not None:
            badge_text, badge_col = corner_badge
            btw, _ = rmc._text_size(draw, badge_text, f_corner)
            rmc._draw_pill(
                draw,
                (x1 - btw - 28, y_hdr + 11),
                badge_text,
                font=f_corner,
                fill=badge_col,
                text_color=(10, 14, 20) if badge_col != ACCENT_CORAL else (255, 255, 255),
                pad_x=8,
                pad_y=3,
                radius=6,
            )

        # Center image horizontally inside panel
        paste_x = x0 + (panel_w - img_w) // 2
        canvas.paste(ann, (paste_x, y_img))

        # Footer divider + text
        draw.line([(x0 + 1, y_foot), (x1 - 1, y_foot)], fill=BORDER_SUBTLE, width=1)
        foot_text = " | ".join(footer_lines) if footer_lines else ""
        max_lines = 4 if panel_foot_h >= 80 else 2
        wrapped_foot = textwrap.wrap(foot_text, width=54)[:max_lines]
        foot_color = (255, 226, 140) if task in ("counterfactual_physics", "causal_hazard") and not foot_text.startswith("Returned []") else TEXT_SECONDARY
        if foot_text.startswith(("Returned []", "Invalid JSON", "No ")):
            foot_color = (255, 140, 150)
        for j, ln in enumerate(wrapped_foot):
            draw.text((x0 + 12, y_foot + 9 + j * 18), ln, font=f_footer, fill=foot_color)

    for out_path in out_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="PNG")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 5-panel cross-model comparison PNGs.")
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("/Users/rohanarun/halo-private/data/smoke_inspect"),
    )
    parser.add_argument(
        "--r2",
        action="store_true",
        help="Use Round-2 eval JSONs (*_r2.json) and default to cross_model_comparisons_r2/ output directories.",
    )
    parser.add_argument(
        "--eval-files",
        nargs="*",
        default=None,
        help="Optional explicit eval JSON overrides as key=path (keys: qwen35, gemma4, inkling2, ministral3).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        action="append",
        default=None,
        help="Output directory (can be specified multiple times).",
    )
    args = parser.parse_args()

    eval_dir: Path = args.eval_dir
    out_subdir = "cross_model_comparisons_r2" if args.r2 else "cross_model_comparisons"
    out_dirs: list[Path] = args.out_dir or [
        eval_dir / out_subdir,
        Path(f"/Users/rohanarun/.gemini/antigravity/brain/7ada016b-0058-4bcd-925a-dff890535d26/{out_subdir}"),
    ]

    overrides: dict[str, Path] = {}
    for item in args.eval_files or []:
        if "=" not in item:
            raise ValueError(f"--eval-files entry must be key=path, got: {item!r}")
        k, p = item.split("=", 1)
        overrides[k.strip()] = Path(p.strip())

    # Load all 4 eval JSONs
    target_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    base_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for spec in MODEL_SPECS:
        k = spec["key"]
        if k in overrides:
            jpath = overrides[k]
        else:
            fname = spec["json"].replace(".json", "_r2.json") if args.r2 else spec["json"]
            jpath = eval_dir / fname
        data = json.loads(jpath.read_text(encoding="utf-8"))
        target_by_model[k] = {(e["task"], e["id"]): e for e in data["target"]["per_example"]}
        base_by_model[k] = {(e["task"], e["id"]): e for e in data.get("baseline", {}).get("per_example", [])}

    search_roots = [
        eval_dir / "multitask_val_images",
        eval_dir / "reasoning_val",
        eval_dir,
    ]

    summary_rows: list[dict[str, Any]] = []

    for idx, task, task_title, category_tag in SHOWCASE_TASKS:
        best_id, avg_rew = pick_best_common_example(task, target_by_model)
        ref = target_by_model["qwen35"][(task, best_id)]
        img_path = resolve_local_image(ref["images"][0], search_roots)

        model_entries = []
        rewards_map = {}
        for spec in MODEL_SPECS:
            k = spec["key"]
            te = target_by_model[k][(task, best_id)]
            be = base_by_model[k].get((task, best_id))
            model_entries.append(
                {
                    "key": k,
                    "title": spec["title"],
                    "accent": spec["accent"],
                    "prediction": te["prediction"],
                    "reward": float(te["reward"]),
                    "base_reward": float(be["reward"]) if be is not None else None,
                }
            )
            rewards_map[k] = {
                "base": round(float(be["reward"]), 4) if be is not None else None,
                "tuned": round(float(te["reward"]), 4),
            }

        filename = f"{idx}_{task}.png"
        out_paths = [od / filename for od in out_dirs]
        render_5panel_card(
            task=task,
            task_title=task_title,
            category_tag=category_tag,
            example_id=best_id,
            prompt=ref["prompt"],
            gt_json=ref["ground_truth_json"],
            image_path=img_path,
            model_entries=model_entries,
            out_paths=out_paths,
        )
        sizes = [p.stat().st_size for p in out_paths]
        print(f"[OK] {filename} | id={best_id} | avg={avg_rew:.4f} | sizes={sizes}")
        for k, rv in rewards_map.items():
            print(f"     {k:10s}: base={rv['base']} -> tuned={rv['tuned']}")
        summary_rows.append(
            {
                "filename": filename,
                "task": task,
                "example_id": best_id,
                "avg_tuned_reward": round(avg_rew, 4),
                "models": rewards_map,
            }
        )

    print("\nRendered all", len(summary_rows), "cross-model comparison PNGs.")


if __name__ == "__main__":
    main()
