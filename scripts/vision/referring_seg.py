#!/usr/bin/env python3
"""
Referring & Reasoning Segmentation module for Gemma 4 token-native [0, 1000] JSON vision post-training.

Features:
- Relational (spatial ordering & pairwise relative) and functional/affordance prompt synthesis
  over SAM 3 instance masks.
- Halo VLM SFT formatter (`format_sft_example`) emitting [0, 1000] normalized JSON lists of
  {"label", "box_2d", "polygon"}.
- Verifiable Hungarian mask IoU reward (`score_completion`) reusing
  `scripts/segmentation/polygon_seg_reward.py`.
- Offline `--self-test` CLI requiring zero GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.segmentation.polygon_seg_reward import (  # noqa: E402
    RewardConfig,
    score_completion as _score_polygon_completion,
)

TASK_NAME = "referring_seg"

SYSTEM_PROMPT = (
    "You are a precise referring and reasoning image segmentation assistant. "
    "Given a natural-language referring or functional description, return a JSON list "
    "of all matching instances. Each item must have keys 'label', 'box_2d' "
    "([ymin, xmin, ymax, xmax]), and 'polygon' ([[y, x], ...]) with integer coordinates "
    "normalized to [0, 1000]. If no matching object is present, return []."
)

# Functional / affordance reasoning templates keyed by lowercase object category.
FUNCTIONAL_AFFORDANCE_TEMPLATES: dict[str, list[str]] = {
    "mug": ["the object you could drink a hot beverage from", "the container with a handle for hot drinks"],
    "cup": ["the vessel used for drinking", "the object you would pour a drink into"],
    "chair": ["the piece of furniture you can sit on", "the seat in the scene"],
    "sofa": ["the cushioned furniture for multiple people to sit on"],
    "couch": ["the cushioned furniture for lounging or sitting"],
    "table": ["the flat surface you can place items or eat on"],
    "knife": ["the sharp tool used for cutting or slicing"],
    "fork": ["the utensil with prongs used for eating"],
    "spoon": ["the utensil used for scooping soup or stirring"],
    "laptop": ["the portable computer used for typing or coding"],
    "keyboard": ["the input device used for typing text"],
    "bottle": ["the sealed container used for holding liquids"],
    "lamp": ["the fixture that provides artificial light"],
    "umbrella": ["the item used to shield against rain or sun"],
    "backpack": ["the bag worn on the shoulders to carry belongings"],
    "bicycle": ["the human-powered two-wheeled vehicle"],
    "car": ["the four-wheeled motor vehicle for transporting passengers"],
    "dog": ["the domesticated canine animal"],
    "cat": ["the small feline pet"],
    "book": ["the bound pages you can read"],
    "phone": ["the handheld device used for calling or messaging"],
    "scissors": ["the tool with two blades used for cutting paper"],
}


def _is_finite_num(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _clamp_int_1000(val: float) -> int:
    return int(max(0, min(1000, round(val))))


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


def _normalize_polygon(
    polygon: list[list[float | int]],
    *,
    width: int | None = None,
    height: int | None = None,
    coords_in_pixels: bool = False,
) -> list[list[int]]:
    if len(polygon) < 3:
        raise ValueError(f"Polygon must have at least 3 vertices, got {len(polygon)}")
    norm: list[list[int]] = []
    for pt in polygon:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Invalid polygon vertex: {pt!r}")
        y, x = pt
        if not (_is_finite_num(y) and _is_finite_num(x)):
            raise ValueError(f"Non-finite polygon vertex: {pt!r}")
        yf, xf = float(y), float(x)
        if coords_in_pixels:
            if not width or not height or width <= 0 or height <= 0:
                raise ValueError("Positive width and height are required when coords_in_pixels=True.")
            yf = yf * 1000.0 / float(height)
            xf = xf * 1000.0 / float(width)
        yi, xi = _clamp_int_1000(yf), _clamp_int_1000(xf)
        if not norm or norm[-1] != [yi, xi]:
            norm.append([yi, xi])
    if len(norm) >= 2 and norm[0] == norm[-1]:
        norm.pop()
    if len(norm) < 3:
        raise ValueError("Polygon collapsed to fewer than 3 distinct vertices after normalization.")
    return norm


def _box_center_and_area(box: list[int | float]) -> tuple[float, float, float]:
    ymin, xmin, ymax, xmax = [float(v) for v in box]
    cy = 0.5 * (ymin + ymax)
    cx = 0.5 * (xmin + xmax)
    area = max(0.0, ymax - ymin) * max(0.0, xmax - xmin)
    return cy, cx, area


def _clean_instance(
    inst: dict[str, Any],
    *,
    width: int | None = None,
    height: int | None = None,
    coords_in_pixels: bool = False,
) -> dict[str, Any]:
    label = str(inst.get("label", "")).strip()
    if not label:
        raise ValueError("Each referring_seg instance must have a non-empty 'label'.")
    box_2d = _normalize_box(
        inst["box_2d"],
        width=width,
        height=height,
        coords_in_pixels=coords_in_pixels,
    )
    polygon = _normalize_polygon(
        inst["polygon"],
        width=width,
        height=height,
        coords_in_pixels=coords_in_pixels,
    )
    return {"label": label, "box_2d": box_2d, "polygon": polygon}


def synthesize_referring_prompts(
    instances: list[dict[str, Any]],
    max_prompts: int = 8,
) -> list[dict[str, Any]]:
    """
    Synthesize relational, spatial-superlative, and functional referring prompts from SAM 3 instances.

    Each input instance should have keys 'label', 'box_2d' ([ymin, xmin, ymax, xmax] in [0, 1000]),
    'polygon' ([[y, x], ...]), and optionally 'function' (custom affordance string).

    Returns a list of dicts:
        {"prompt": str, "prompt_type": "spatial" | "relational" | "functional", "target_instances": list[dict]}
    """
    if not instances or max_prompts <= 0:
        return []

    cleaned = [_clean_instance(inst) for inst in instances]
    functions = [str(inst.get("function", "")).strip() for inst in instances]
    geom = [_box_center_and_area(inst["box_2d"]) for inst in cleaned]

    by_label: dict[str, list[int]] = {}
    for idx, inst in enumerate(cleaned):
        by_label.setdefault(inst["label"].lower(), []).append(idx)

    results: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    def _add(prompt: str, prompt_type: str, target_indices: list[int]) -> None:
        if len(results) >= max_prompts:
            return
        key = prompt.strip().lower()
        if key in seen_prompts:
            return
        seen_prompts.add(key)
        results.append(
            {
                "prompt": prompt,
                "prompt_type": prompt_type,
                "target_instances": [cleaned[i] for i in target_indices],
            }
        )

    # 1. Spatial superlatives when multiple instances share a label.
    for label_key, idxs in by_label.items():
        display_label = cleaned[idxs[0]]["label"]
        if len(idxs) >= 2:
            leftmost = min(idxs, key=lambda i: geom[i][1])
            rightmost = max(idxs, key=lambda i: geom[i][1])
            largest = max(idxs, key=lambda i: geom[i][2])
            smallest = min(idxs, key=lambda i: geom[i][2])
            if geom[rightmost][1] - geom[leftmost][1] >= 40.0:
                _add(f"the leftmost {display_label}", "spatial", [leftmost])
                _add(f"the rightmost {display_label}", "spatial", [rightmost])
            if geom[largest][2] > 1.25 * max(1.0, geom[smallest][2]):
                _add(f"the largest {display_label}", "spatial", [largest])
                _add(f"the smallest {display_label}", "spatial", [smallest])

    # 2. Pairwise relational prompts between distinct-label objects (unambiguous anchor).
    unique_anchors = [idxs[0] for idxs in by_label.values() if len(idxs) == 1]
    for i, target in enumerate(cleaned):
        cy_t, cx_t, _ = geom[i]
        for j in unique_anchors:
            if i == j:
                continue
            anchor = cleaned[j]
            if anchor["label"].lower() == target["label"].lower():
                continue
            cy_a, cx_a, _ = geom[j]
            dx = cx_t - cx_a
            dy = cy_t - cy_a
            if abs(dx) >= abs(dy) and abs(dx) >= 60.0:
                rel = "to the right of" if dx > 0 else "to the left of"
            elif abs(dy) > abs(dx) and abs(dy) >= 60.0:
                rel = "below" if dy > 0 else "above"
            else:
                rel = "next to"
            # Verify uniqueness among same-label candidates for this relation.
            same_label = by_label[target["label"].lower()]
            if len(same_label) == 1:
                _add(
                    f"the {target['label']} {rel} the {anchor['label']}",
                    "relational",
                    [i],
                )
            else:
                if rel == "to the right of":
                    matching = [k for k in same_label if geom[k][1] > cx_a + 30.0]
                elif rel == "to the left of":
                    matching = [k for k in same_label if geom[k][1] < cx_a - 30.0]
                elif rel == "below":
                    matching = [k for k in same_label if geom[k][0] > cy_a + 30.0]
                elif rel == "above":
                    matching = [k for k in same_label if geom[k][0] < cy_a - 30.0]
                else:
                    matching = [i]
                if matching == [i]:
                    _add(
                        f"the {target['label']} {rel} the {anchor['label']}",
                        "relational",
                        [i],
                    )
            if len(results) >= max_prompts:
                break
        if len(results) >= max_prompts:
            break

    # 3. Functional / reasoning prompts from explicit 'function' field or affordance templates.
    for i, inst in enumerate(cleaned):
        if functions[i]:
            _add(functions[i], "functional", [i])
            continue
        label_words = inst["label"].lower().split()
        matched_templates: list[str] | None = None
        if inst["label"].lower() in FUNCTIONAL_AFFORDANCE_TEMPLATES:
            matched_templates = FUNCTIONAL_AFFORDANCE_TEMPLATES[inst["label"].lower()]
        else:
            for w in reversed(label_words):
                if w in FUNCTIONAL_AFFORDANCE_TEMPLATES:
                    matched_templates = FUNCTIONAL_AFFORDANCE_TEMPLATES[w]
                    break
        if matched_templates:
            same_label_idxs = by_label[inst["label"].lower()]
            _add(matched_templates[0], "functional", same_label_idxs)

    return results[:max_prompts]


def format_sft_example(
    image_path: str,
    prompt: str,
    instances: list[dict[str, Any]],
    *,
    image_id: str | None = None,
    width: int | None = None,
    height: int | None = None,
    coords_in_pixels: bool = False,
    prompt_type: str = "referring",
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Format a referring/reasoning segmentation example for Halo VLM SFT."""
    cleaned = [
        _clean_instance(inst, width=width, height=height, coords_in_pixels=coords_in_pixels)
        for inst in instances
    ]
    cleaned.sort(key=lambda d: (d["box_2d"][0], d["box_2d"][1]))
    target_json = json.dumps(cleaned, separators=(",", ":"))
    user_text = f"Segment the object(s) matching this description: {prompt.strip()}"

    record: dict[str, Any] = {
        "task": TASK_NAME,
        "id": f"{image_id or Path(image_path).stem}__{TASK_NAME}",
        "image_id": image_id or Path(image_path).stem,
        "image_path": image_path,
        "images": [image_path],
        "prompt": prompt.strip(),
        "prompt_type": prompt_type,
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


def score_completion(
    prediction: Any,
    ground_truth: list[dict[str, Any]] | str,
    *,
    cfg: RewardConfig | None = None,
) -> dict[str, float]:
    """
    Score a referring/reasoning segmentation completion via Hungarian mask IoU.

    Reuses `scripts/segmentation/polygon_seg_reward.py` and guarantees outputs in [0.0, 1.0].
    Returns {"reward", "r_format", "r_iou", "r_count"}.
    """
    reward_cfg = cfg if cfg is not None else RewardConfig()
    try:
        scores = _score_polygon_completion(prediction, ground_truth, cfg=reward_cfg)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {"reward": 0.0, "r_format": 0.0, "r_iou": 0.0, "r_count": 0.0}

    return {
        "reward": float(max(0.0, min(1.0, scores["reward"]))),
        "r_format": float(max(0.0, min(1.0, scores["r_format"]))),
        "r_iou": float(max(0.0, min(1.0, scores["r_iou"]))),
        "r_count": float(max(0.0, min(1.0, scores["r_count"]))),
    }


def _run_self_test() -> None:
    sample_instances = [
        {
            "label": "red mug",
            "box_2d": [200, 100, 450, 300],
            "polygon": [[200, 100], [200, 300], [450, 300], [450, 100]],
        },
        {
            "label": "red mug",
            "box_2d": [220, 650, 470, 850],
            "polygon": [[220, 650], [220, 850], [470, 850], [470, 650]],
        },
        {
            "label": "laptop",
            "box_2d": [500, 350, 850, 750],
            "polygon": [[500, 350], [500, 750], [850, 750], [850, 350]],
        },
    ]

    synthesized = synthesize_referring_prompts(sample_instances, max_prompts=6)
    assert len(synthesized) >= 3, f"Expected >= 3 synthesized prompts, got {len(synthesized)}"
    prompt_types = {p["prompt_type"] for p in synthesized}
    assert "spatial" in prompt_types, f"Expected spatial prompt in {synthesized}"
    assert "functional" in prompt_types, f"Expected functional prompt in {synthesized}"

    first = synthesized[0]
    sft = format_sft_example(
        "images/desk.jpg",
        first["prompt"],
        first["target_instances"],
        prompt_type=first["prompt_type"],
        width=1000,
        height=1000,
    )
    assert sft["task"] == TASK_NAME
    assert len(sft["messages"]) == 3
    assert sft["messages"][0]["content"] == SYSTEM_PROMPT
    assert sft["ground_truth_json"] == sft["messages"][2]["content"]

    # Pixel coordinate normalization check
    px_sft = format_sft_example(
        "images/desk.jpg",
        "the laptop",
        [
            {
                "label": "laptop",
                "box_2d": [250, 200, 500, 600],
                "polygon": [[250, 200], [250, 600], [500, 600], [500, 200]],
            }
        ],
        width=800,
        height=500,
        coords_in_pixels=True,
    )
    assert px_sft["ground_truth"][0]["box_2d"] == [500, 250, 1000, 750]

    gt = first["target_instances"]
    exact = score_completion(json.dumps(gt), gt)
    assert exact["reward"] > 0.99, f"Expected exact ~1.0, got {exact}"

    shifted_gt = [
        {
            "label": gt[0]["label"],
            "box_2d": [min(1000, v + 30) for v in gt[0]["box_2d"]],
            "polygon": [[min(1000, y + 30), min(1000, x + 30)] for y, x in gt[0]["polygon"]],
        }
    ]
    shifted = score_completion(json.dumps(shifted_gt), gt)
    assert 0.3 < shifted["reward"] < exact["reward"], f"Unexpected shifted score: {shifted}"

    fenced = score_completion(f"```json\n{json.dumps(gt)}\n```", gt)
    assert 0.5 < fenced["reward"] < exact["reward"], f"Expected fenced discount, got {fenced}"

    neg_ok = score_completion("[]", [])
    assert neg_ok["reward"] == 1.0, f"Expected 1.0 for correct empty negative, got {neg_ok}"

    neg_halluc = score_completion(json.dumps(gt), [])
    assert neg_halluc["r_iou"] == 0.0 and neg_halluc["reward"] < 0.5

    malformed = score_completion("not valid json at all", gt)
    assert malformed["reward"] == 0.0, f"Expected 0.0 for malformed JSON, got {malformed}"

    oob = score_completion(
        json.dumps(
            [
                {
                    "label": "red mug",
                    "box_2d": [-50, 100, 1200, 300],
                    "polygon": [[-50, 100], [200, 1200], [450, 300]],
                }
            ]
        ),
        gt,
    )
    assert oob["reward"] == 0.0, f"Expected 0.0 for out-of-range coords, got {oob}"

    print(f"[{TASK_NAME}] self-test PASSED ({len(synthesized)} prompts synthesized, exact={exact['reward']:.3f}, shifted={shifted['reward']:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Referring & Reasoning Segmentation module")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
