#!/usr/bin/env python3
"""
Unified multi-task integration for all 8 Gemma 4 token-native [0, 1000] JSON vision tasks:
  1. open_vocab_seg   - Open-vocabulary instance polygon segmentation (scripts/segmentation/)
  2. referring_seg    - Referring & reasoning segmentation (scripts/vision/referring_seg.py)
  3. pointing_count   - Pointing & object counting (scripts/vision/pointing_count.py)
  4. pose_keypoints   - Human/hand/object pose & keypoints (scripts/vision/pose_keypoints.py)
  5. gui_grounding    - GUI & screen grounding (scripts/vision/gui_grounding.py)
  6. depth_3d         - Relative depth & 3D oriented boxes (scripts/vision/depth_3d.py)
  7. doc_ocr_diagram  - Grounded document OCR & diagram parsing (scripts/vision/doc_ocr_diagram.py)
  8. video_tracking   - Multi-frame open-vocab instance tracking (scripts/vision/video_tracking.py)

Provides:
  - TASK_REGISTRY: canonical mapping task_name -> {system_prompt, format_sft_example, score_completion}
  - Task router (`route_task`, `resolve_task_name`)
  - Multi-task JSONL dataset mixer with configurable per-task sampling weights
  - Unified single-example and batch reward dispatcher (`score_completion`, `unified_multitask_reward`)
  - Offline CLI (`--self-test`, `--list-tasks`, `mix`)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

# Support direct execution (`python3 scripts/vision/unified_multitask.py --self-test`)
# from any working directory as well as package imports (`from scripts.vision import ...`).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.segmentation import polygon_seg_reward
from scripts.vision import (
    depth_3d,
    doc_ocr_diagram,
    gui_grounding,
    pointing_count,
    pose_keypoints,
    referring_seg,
    video_tracking,
)

# ---------------------------------------------------------------------------
# Task 1: Base Open-Vocabulary Polygon Segmentation adapter
# Matches scripts/segmentation/generate_sam3_seg_data.py without importing torch/SAM3.
# ---------------------------------------------------------------------------

OPEN_VOCAB_SEG_TASK_NAME = "open_vocab_seg"

OPEN_VOCAB_SEG_SYSTEM_PROMPT = (
    "You are a precise image segmentation assistant. "
    "Return a JSON list of all instances matching the requested concept. "
    "Each item must have keys 'label', 'box_2d' ([ymin, xmin, ymax, xmax]), "
    "and 'polygon' ([[y, x], ...]) with integer coordinates normalized to [0, 1000]. "
    "If the concept is not present, return []."
)


def _clamp_int_coord(val: float | int) -> int:
    return max(0, min(1000, int(round(float(val)))))


def format_open_vocab_seg_example(
    image_path: str,
    concept: str,
    instances: list[dict[str, Any]],
    *,
    image_id: str | None = None,
    width: int | None = None,
    height: int | None = None,
    is_negative: bool | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Format an open-vocab segmentation example for Halo VLM SFT."""
    normalized: list[dict[str, Any]] = []
    for inst in instances:
        label = str(inst.get("label", concept)).strip() or concept
        raw_box = inst["box_2d"]
        box = [_clamp_int_coord(v) for v in raw_box[:4]]
        raw_poly = inst["polygon"]
        poly = [[_clamp_int_coord(pt[0]), _clamp_int_coord(pt[1])] for pt in raw_poly]
        normalized.append({"label": label, "box_2d": box, "polygon": poly})

    normalized.sort(key=lambda d: (d["box_2d"][0], d["box_2d"][1]))
    target_json = json.dumps(normalized, separators=(",", ":"))
    user_text = f"Segment all instances of: {concept}"
    img_id = image_id or Path(image_path).stem
    neg_flag = (len(normalized) == 0) if is_negative is None else bool(is_negative)

    record: dict[str, Any] = {
        "id": f"{img_id}__{concept.replace(' ', '_')}",
        "task": OPEN_VOCAB_SEG_TASK_NAME,
        "image_id": img_id,
        "image_path": image_path,
        "images": [image_path],
        "concept": concept,
        "is_negative": neg_flag,
        "num_instances": len(normalized),
        "messages": [
            {"role": "system", "content": OPEN_VOCAB_SEG_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": target_json},
        ],
        "ground_truth": normalized,
        "ground_truth_json": target_json,
    }
    if width is not None:
        record["width"] = int(width)
    if height is not None:
        record["height"] = int(height)
    if meta is not None:
        record["meta"] = meta
    return record


def score_open_vocab_seg_completion(
    prediction: Any,
    ground_truth: list[dict[str, Any]] | str,
    **kwargs: Any,
) -> dict[str, float]:
    """Score open-vocabulary segmentation output using scripts/segmentation/polygon_seg_reward.py."""
    return polygon_seg_reward.score_completion(prediction, ground_truth, **kwargs)


# ---------------------------------------------------------------------------
# Unified Task Registry (all 8 Gemma 4 vision tasks)
# ---------------------------------------------------------------------------

TASK_REGISTRY: dict[str, dict[str, Any]] = {
    OPEN_VOCAB_SEG_TASK_NAME: {
        "system_prompt": OPEN_VOCAB_SEG_SYSTEM_PROMPT,
        "format_sft_example": format_open_vocab_seg_example,
        "score_completion": score_open_vocab_seg_completion,
    },
    referring_seg.TASK_NAME: {
        "system_prompt": referring_seg.SYSTEM_PROMPT,
        "format_sft_example": referring_seg.format_sft_example,
        "score_completion": referring_seg.score_completion,
    },
    pointing_count.TASK_NAME: {
        "system_prompt": pointing_count.SYSTEM_PROMPT,
        "format_sft_example": pointing_count.format_sft_example,
        "score_completion": pointing_count.score_completion,
    },
    pose_keypoints.TASK_NAME: {
        "system_prompt": pose_keypoints.SYSTEM_PROMPT,
        "format_sft_example": pose_keypoints.format_sft_example,
        "score_completion": pose_keypoints.score_completion,
    },
    gui_grounding.TASK_NAME: {
        "system_prompt": gui_grounding.SYSTEM_PROMPT,
        "format_sft_example": gui_grounding.format_sft_example,
        "score_completion": gui_grounding.score_completion,
    },
    depth_3d.TASK_NAME: {
        "system_prompt": depth_3d.SYSTEM_PROMPT,
        "format_sft_example": depth_3d.format_sft_example,
        "score_completion": depth_3d.score_completion,
    },
    doc_ocr_diagram.TASK_NAME: {
        "system_prompt": doc_ocr_diagram.SYSTEM_PROMPT,
        "format_sft_example": doc_ocr_diagram.format_sft_example,
        "score_completion": doc_ocr_diagram.score_completion,
    },
    video_tracking.TASK_NAME: {
        "system_prompt": video_tracking.SYSTEM_PROMPT,
        "format_sft_example": video_tracking.format_sft_example,
        "score_completion": video_tracking.score_completion,
    },
}

TASK_ALIASES: dict[str, str] = {
    "segmentation": OPEN_VOCAB_SEG_TASK_NAME,
    "sam3_seg": OPEN_VOCAB_SEG_TASK_NAME,
    "open_vocab_segmentation": OPEN_VOCAB_SEG_TASK_NAME,
    "referring_segmentation": referring_seg.TASK_NAME,
    "pointing_counting": pointing_count.TASK_NAME,
    "counting": pointing_count.TASK_NAME,
    "pose": pose_keypoints.TASK_NAME,
    "keypoints": pose_keypoints.TASK_NAME,
    "gui": gui_grounding.TASK_NAME,
    "screen_grounding": gui_grounding.TASK_NAME,
    "depth_3d_boxes": depth_3d.TASK_NAME,
    "depth": depth_3d.TASK_NAME,
    "ocr": doc_ocr_diagram.TASK_NAME,
    "doc_ocr": doc_ocr_diagram.TASK_NAME,
    "tracking": video_tracking.TASK_NAME,
    "video": video_tracking.TASK_NAME,
}

DEFAULT_TASK_WEIGHTS: dict[str, float] = {
    OPEN_VOCAB_SEG_TASK_NAME: 0.25,
    referring_seg.TASK_NAME: 0.15,
    pointing_count.TASK_NAME: 0.10,
    pose_keypoints.TASK_NAME: 0.10,
    gui_grounding.TASK_NAME: 0.10,
    depth_3d.TASK_NAME: 0.10,
    doc_ocr_diagram.TASK_NAME: 0.10,
    video_tracking.TASK_NAME: 0.10,
}

_SYSTEM_PROMPT_TO_TASK: dict[str, str] = {
    spec["system_prompt"].strip(): name for name, spec in TASK_REGISTRY.items()
}


def list_tasks() -> list[str]:
    """Return the canonical list of all 8 registered Gemma 4 vision tasks."""
    return list(TASK_REGISTRY.keys())


def resolve_task_name(task_name: str) -> str:
    """Resolve a canonical task name or alias; raises KeyError if unknown."""
    key = task_name.strip().lower()
    if key in TASK_REGISTRY:
        return key
    if key in TASK_ALIASES:
        return TASK_ALIASES[key]
    raise KeyError(
        f"Unknown vision task {task_name!r}. Valid tasks: {', '.join(TASK_REGISTRY.keys())}"
    )


def get_task_spec(task_name: str) -> dict[str, Any]:
    """Return the registry entry for `task_name`."""
    return TASK_REGISTRY[resolve_task_name(task_name)]


def format_task_example(task_name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Dispatch `format_sft_example` for a registered vision task."""
    spec = get_task_spec(task_name)
    return spec["format_sft_example"](*args, **kwargs)


# ---------------------------------------------------------------------------
# Task Router
# ---------------------------------------------------------------------------


def _extract_messages_text(messages: list[dict[str, Any]]) -> tuple[str, str]:
    sys_parts: list[str] = []
    usr_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).lower()
        content = msg.get("content", "")
        if isinstance(content, list):
            text = " ".join(
                str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("text")
            )
        else:
            text = str(content)
        if role == "system":
            sys_parts.append(text)
        elif role == "user":
            usr_parts.append(text)
    return "\n".join(sys_parts).strip(), "\n".join(usr_parts).strip()


def route_task(record_or_prompt: dict[str, Any] | str) -> str:
    """
    Route an SFT record, chat payload, or raw user prompt to one of the 8 registered tasks.

    Resolution order:
      1. Explicit `task` / `task_type` field on dict inputs.
      2. Exact system prompt match against `TASK_REGISTRY`.
      3. Multi-frame image list (`len(images) > 1`) -> `video_tracking`.
      4. Deterministic keyword/intent routing on prompt text.
    """
    if isinstance(record_or_prompt, dict):
        for field in ("task", "task_type"):
            if record_or_prompt.get(field):
                return resolve_task_name(str(record_or_prompt[field]))

        messages = record_or_prompt.get("messages")
        sys_text = ""
        user_text = ""
        if isinstance(messages, list):
            sys_text, user_text = _extract_messages_text(messages)
            if sys_text in _SYSTEM_PROMPT_TO_TASK:
                return _SYSTEM_PROMPT_TO_TASK[sys_text]

        images = record_or_prompt.get("images")
        if isinstance(images, list) and len(images) > 1:
            return video_tracking.TASK_NAME

        prompt_text = user_text or str(record_or_prompt.get("prompt", ""))
        combined = f"{sys_text}\n{prompt_text}".lower()
    else:
        combined = str(record_or_prompt).lower()

    # Ordered from most specific to most general
    if any(k in combined for k in ("track_id", "keyframes", "track ", "across frames", "video")):
        return video_tracking.TASK_NAME
    if any(k in combined for k in ("click", "ui element", "gui", "button", "screen", "menu item", "icon")):
        return gui_grounding.TASK_NAME
    if any(k in combined for k in ("depth_m", "box_3d", "3d box", "depth order", "in front of", "behind", "3d oriented")):
        return depth_3d.TASK_NAME
    if any(k in combined for k in ("keypoint", "pose", "skeleton", "wrist", "elbow", "shoulder", "nose", "landmark")):
        return pose_keypoints.TASK_NAME
    if any(k in combined for k in ("how many", "count ", "point to", "points", "counting")):
        return pointing_count.TASK_NAME
    if any(k in combined for k in ("ocr", "document", "diagram", "transcribe", "layout", "figure", "receipt", "invoice", "spreadsheet")):
        return doc_ocr_diagram.TASK_NAME
    if any(
        k in combined
        for k in (
            "referring",
            "reasoning segmentation",
            "closest to",
            "leftmost",
            "rightmost",
            "holding",
            "used for",
            "standing next to",
            "which object",
        )
    ):
        return referring_seg.TASK_NAME

    return OPEN_VOCAB_SEG_TASK_NAME


# ---------------------------------------------------------------------------
# Unified Reward Dispatcher
# ---------------------------------------------------------------------------


def score_completion(
    task_name: str,
    prediction: Any,
    ground_truth: Any,
    **kwargs: Any,
) -> dict[str, float]:
    """
    Dispatch reward scoring to the appropriate task module.

    Always returns a dict of floats with `"reward"` clamped to [0.0, 1.0].
    """
    resolved = resolve_task_name(task_name)
    scorer = TASK_REGISTRY[resolved]["score_completion"]
    if prediction is None:
        prediction = ""
    result = scorer(prediction, ground_truth, **kwargs)
    out: dict[str, float] = {}
    for k, v in result.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv):
                fv = 0.0
            out[k] = fv
    raw_reward = out.get("reward", 0.0)
    out["reward"] = max(0.0, min(1.0, raw_reward))
    return out


def unified_multitask_reward(
    completions: list[Any],
    tasks: list[str] | None = None,
    ground_truth: list[Any] | None = None,
    ground_truth_json: list[str] | None = None,
    prompts: list[Any] | None = None,
    **kwargs: Any,
) -> list[float]:
    """
    Batch reward callable compatible with Halo/TRL RL and offline SMPO pair builders.

    Accepts per-example `tasks` (or infers each task from `prompts` via `route_task`)
    and either `ground_truth` or `ground_truth_json`.
    """
    targets = ground_truth if ground_truth is not None else ground_truth_json
    if targets is None:
        raise ValueError("Expected `ground_truth` or `ground_truth_json` column.")
    if len(completions) != len(targets):
        raise ValueError(
            f"Mismatched batch sizes: {len(completions)} completions vs {len(targets)} targets."
        )

    if tasks is None:
        if prompts is None or len(prompts) != len(completions):
            raise ValueError("Provide `tasks` or matching `prompts` for task routing.")
        resolved_tasks = [route_task(p) for p in prompts]
    else:
        if len(tasks) != len(completions):
            raise ValueError(
                f"Mismatched batch sizes: {len(completions)} completions vs {len(tasks)} tasks."
            )
        resolved_tasks = [resolve_task_name(t) for t in tasks]

    rewards: list[float] = []
    for task_name, comp, gt in zip(resolved_tasks, completions, targets):
        rewards.append(score_completion(task_name, comp, gt)["reward"])
    return rewards


def evaluate_predictions(
    records: list[dict[str, Any]],
    predictions: list[Any],
) -> dict[str, Any]:
    """Evaluate predictions across a mixed multi-task dataset and return per-task + macro metrics."""
    if len(records) != len(predictions):
        raise ValueError(f"Expected {len(records)} predictions, got {len(predictions)}.")

    per_task_scores: dict[str, list[dict[str, float]]] = {}
    for rec, pred in zip(records, predictions):
        task = route_task(rec)
        gt = rec.get("ground_truth", rec.get("ground_truth_json"))
        scored = score_completion(task, pred, gt)
        per_task_scores.setdefault(task, []).append(scored)

    per_task_summary: dict[str, dict[str, float]] = {}
    for task, items in sorted(per_task_scores.items()):
        keys = sorted({k for item in items for k in item.keys()})
        summary: dict[str, float] = {"count": float(len(items))}
        for k in keys:
            vals = [item[k] for item in items if k in item]
            summary[f"mean_{k}"] = sum(vals) / len(vals)
        per_task_summary[task] = summary

    macro_reward = (
        sum(s["mean_reward"] for s in per_task_summary.values()) / len(per_task_summary)
        if per_task_summary
        else 0.0
    )
    all_rewards = [item["reward"] for items in per_task_scores.values() for item in items]
    micro_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0

    return {
        "total_examples": len(records),
        "num_tasks": len(per_task_summary),
        "macro_reward": macro_reward,
        "micro_reward": micro_reward,
        "per_task": per_task_summary,
    }


# ---------------------------------------------------------------------------
# Multi-Task JSONL Dataset Mixer
# ---------------------------------------------------------------------------


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts, skipping blank lines."""
    p = Path(path)
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{line_no}: expected JSON object, got {type(obj).__name__}")
            records.append(obj)
    return records


def save_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write records to a JSONL file (creating parent directories as needed)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def normalize_sft_record(
    record: dict[str, Any],
    default_task: str | None = None,
) -> dict[str, Any]:
    """
    Normalize a task record to the canonical Halo VLM SFT schema:
      - `task`: canonical task name from TASK_REGISTRY
      - `images`: list[str]
      - `messages`: list[{role, content}]
      - `ground_truth_json`: str
    """
    out = dict(record)
    if out.get("task"):
        task = resolve_task_name(str(out["task"]))
    elif default_task is not None:
        task = resolve_task_name(default_task)
    else:
        task = route_task(out)
    out["task"] = task

    if "images" not in out:
        if "image_path" in out:
            out["images"] = [str(out["image_path"])]
        elif "frame_paths" in out:
            out["images"] = [str(fp) for fp in out["frame_paths"]]
        else:
            out["images"] = []
    elif isinstance(out["images"], str):
        out["images"] = [out["images"]]

    if "ground_truth_json" not in out and "ground_truth" in out:
        gt = out["ground_truth"]
        out["ground_truth_json"] = gt if isinstance(gt, str) else json.dumps(gt, separators=(",", ":"))
    elif "ground_truth" not in out and "ground_truth_json" in out:
        try:
            out["ground_truth"] = json.loads(out["ground_truth_json"])
        except (TypeError, json.JSONDecodeError):
            out["ground_truth"] = out["ground_truth_json"]

    return out


def _allocate_quotas(weights: dict[str, float], total: int) -> dict[str, int]:
    """Largest-remainder quota allocation guaranteeing sum(quotas.values()) == total."""
    if total <= 0:
        return {k: 0 for k in weights}
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("Task sampling weights must sum to a positive value.")

    exact = {k: (w / weight_sum) * total for k, w in weights.items()}
    floors = {k: int(math.floor(v)) for k, v in exact.items()}
    remainder = total - sum(floors.values())
    order = sorted(weights.keys(), key=lambda k: (exact[k] - floors[k], k), reverse=True)
    for k in order[:remainder]:
        floors[k] += 1
    return floors


def mix_multitask_datasets(
    sources: dict[str, list[dict[str, Any]] | str | Path],
    *,
    weights: dict[str, float] | None = None,
    total_samples: int | None = None,
    seed: int = 42,
    shuffle: bool = True,
    allow_oversample: bool = True,
) -> list[dict[str, Any]]:
    """
    Mix per-task datasets into a unified Halo VLM SFT dataset with configurable per-task weights.

    Args:
        sources: mapping of task_name -> list of records or path to a JSONL file.
        weights: optional per-task sampling weights (need not sum to 1.0). Defaults to
            `DEFAULT_TASK_WEIGHTS` restricted to the provided tasks.
        total_samples: target number of mixed records. Defaults to the sum of all source lengths.
        seed: RNG seed for deterministic sampling and shuffling.
        shuffle: whether to shuffle the final mixed list.
        allow_oversample: if True, cycles/samples with replacement when a task's quota exceeds
            its source pool size; if False, caps each task at `len(pool)`.
    """
    if not sources:
        return []

    pools: dict[str, list[dict[str, Any]]] = {}
    for raw_task, src in sources.items():
        task = resolve_task_name(raw_task)
        rows = load_jsonl(src) if isinstance(src, (str, Path)) else list(src)
        if not rows:
            continue
        pools[task] = [normalize_sft_record(r, default_task=task) for r in rows]

    if not pools:
        return []

    active_weights: dict[str, float] = {}
    for task in pools:
        if weights is not None:
            # Allow weights keyed by either canonical name or alias
            resolved_w: float | None = None
            for wk, wv in weights.items():
                if resolve_task_name(wk) == task:
                    resolved_w = float(wv)
                    break
            w = resolved_w if resolved_w is not None else DEFAULT_TASK_WEIGHTS.get(task, 1.0)
        else:
            w = DEFAULT_TASK_WEIGHTS.get(task, 1.0)
        if w < 0:
            raise ValueError(f"Negative sampling weight for task {task!r}: {w}")
        active_weights[task] = w

    target_total = sum(len(v) for v in pools.values()) if total_samples is None else int(total_samples)
    quotas = _allocate_quotas(active_weights, target_total)

    rng = random.Random(seed)
    mixed: list[dict[str, Any]] = []
    for task in sorted(pools.keys()):
        quota = quotas[task]
        if quota <= 0:
            continue
        pool = pools[task]
        n = len(pool)
        if quota <= n:
            chosen = rng.sample(pool, quota)
        elif allow_oversample:
            full_repeats, rem = divmod(quota, n)
            chosen = []
            for _ in range(full_repeats):
                chunk = list(pool)
                rng.shuffle(chunk)
                chosen.extend(chunk)
            if rem > 0:
                chosen.extend(rng.sample(pool, rem))
        else:
            chosen = list(pool)
            rng.shuffle(chosen)
        mixed.extend(chosen)

    if shuffle:
        rng.shuffle(mixed)
    return mixed


def mix_jsonl_files(
    task_to_path: dict[str, str | Path],
    output_path: str | Path,
    *,
    weights: dict[str, float] | None = None,
    total_samples: int | None = None,
    seed: int = 42,
    shuffle: bool = True,
    allow_oversample: bool = True,
) -> dict[str, Any]:
    """Mix per-task JSONL files on disk and write a unified Halo VLM SFT JSONL file."""
    mixed = mix_multitask_datasets(
        task_to_path,
        weights=weights,
        total_samples=total_samples,
        seed=seed,
        shuffle=shuffle,
        allow_oversample=allow_oversample,
    )
    save_jsonl(mixed, output_path)

    counts: dict[str, int] = {}
    for rec in mixed:
        t = rec["task"]
        counts[t] = counts.get(t, 0) + 1
    total = len(mixed)
    ratios = {t: round(c / total, 4) for t, c in sorted(counts.items())} if total else {}
    return {
        "output_path": str(output_path),
        "total_samples": total,
        "per_task_counts": dict(sorted(counts.items())),
        "per_task_ratios": ratios,
    }


# ---------------------------------------------------------------------------
# Offline End-to-End Self-Test (all 8 tasks, zero GPU)
# ---------------------------------------------------------------------------


def _build_all_8_synthetic_examples() -> dict[str, tuple[dict[str, Any], str, str]]:
    """
    Build one realistic (sft_record, degraded_prediction_json, out_of_range_json) tuple
    for each of the 8 Gemma 4 vision tasks.
    """
    # 1. open_vocab_seg
    ex_seg = format_task_example(
        OPEN_VOCAB_SEG_TASK_NAME,
        image_path="/tmp/img_seg.png",
        concept="red mug",
        instances=[
            {
                "label": "red mug",
                "box_2d": [200, 200, 600, 600],
                "polygon": [[200, 200], [200, 600], [600, 600], [600, 200]],
            }
        ],
    )
    deg_seg = json.dumps(
        [
            {
                "label": "red mug",
                "box_2d": [260, 260, 660, 660],
                "polygon": [[260, 260], [260, 660], [660, 660], [660, 260]],
            }
        ]
    )
    oor_seg = json.dumps(
        [
            {
                "label": "red mug",
                "box_2d": [-50, 200, 1200, 600],
                "polygon": [[-50, 200], [200, 1200], [600, 600]],
            }
        ]
    )

    # 2. referring_seg
    ex_ref = format_task_example(
        referring_seg.TASK_NAME,
        image_path="/tmp/img_ref.png",
        prompt="the ceramic mug closest to the laptop",
        instances=[
            {
                "label": "the ceramic mug closest to the laptop",
                "box_2d": [220, 240, 640, 520],
                "polygon": [[220, 240], [220, 520], [640, 520], [640, 240]],
            }
        ],
    )
    deg_ref = json.dumps(
        [
            {
                "label": "the ceramic mug closest to the laptop",
                "box_2d": [280, 300, 700, 580],
                "polygon": [[280, 300], [280, 580], [700, 580], [700, 300]],
            }
        ]
    )
    oor_ref = json.dumps(
        [
            {
                "label": "mug",
                "box_2d": [0, 0, 1500, 1500],
                "polygon": [[0, 0], [0, 1500], [1500, 0]],
            }
        ]
    )

    # 3. pointing_count
    ex_pt = format_task_example(
        pointing_count.TASK_NAME,
        image_path="/tmp/img_pt.png",
        label="apple",
        points=[[180, 210], [290, 340], [410, 520]],
    )
    deg_pt = json.dumps({"label": "apple", "points": [[195, 225], [305, 355]], "count": 2})
    oor_pt = json.dumps({"label": "apple", "points": [[-10, 1200]], "count": 1})

    # 4. pose_keypoints
    ex_pose = format_task_example(
        pose_keypoints.TASK_NAME,
        image_path="/tmp/img_pose.png",
        instances=[
            {
                "label": "person",
                "box_2d": [100, 200, 850, 700],
                "keypoints": {
                    "nose": [180, 440],
                    "left_shoulder": [300, 360],
                    "right_shoulder": [300, 520],
                    "left_wrist": [480, 310],
                    "right_wrist": [490, 580],
                },
            }
        ],
    )
    deg_pose = json.dumps(
        [
            {
                "label": "person",
                "box_2d": [110, 210, 860, 710],
                "keypoints": {
                    "nose": [210, 470],
                    "left_shoulder": [330, 390],
                    "right_shoulder": [330, 550],
                },
            }
        ]
    )
    oor_pose = json.dumps(
        [
            {
                "label": "person",
                "box_2d": [-10, 200, 1100, 700],
                "keypoints": {"nose": [1500, -20]},
            }
        ]
    )

    # 5. gui_grounding
    ex_gui = format_task_example(
        gui_grounding.TASK_NAME,
        image_path="/tmp/img_gui.png",
        instruction="Click the Save Changes button",
        target_element={
            "element": "Save Changes",
            "point": [775, 550],
            "box_2d": [750, 500, 800, 600],
        },
    )
    deg_gui = json.dumps(
        {"element": "Save Changes", "point": [770, 540], "box_2d": [740, 490, 810, 610]}
    )
    oor_gui = json.dumps(
        {"element": "Save Changes", "point": [1200, -5], "box_2d": [900, 900, 1100, 1200]}
    )

    # 6. depth_3d
    ex_depth = format_task_example(
        depth_3d.TASK_NAME,
        image_path="/tmp/img_depth.png",
        objects=[
            {
                "label": "chair",
                "box_2d": [400, 200, 800, 450],
                "depth_m": 1.8,
                "box_3d": [-0.5, 0.0, 1.8, 0.7, 0.9, 0.7, 0.1],
            },
            {
                "label": "table",
                "box_2d": [350, 500, 750, 850],
                "depth_m": 3.4,
                "box_3d": [0.8, 0.0, 3.4, 1.2, 0.8, 0.9, 0.0],
            },
        ],
        relations=[{"front": "chair", "behind": "table"}],
    )
    gt_d = ex_depth["ground_truth"]
    deg_depth = json.dumps(
        {
            "objects": [
                {**gt_d["objects"][0], "depth_m": 4.0},
                {**gt_d["objects"][1], "depth_m": 1.5},
            ],
            "relations": [{"front": "table", "behind": "chair"}],
        }
    )
    oor_depth = json.dumps(
        {
            "objects": [
                {
                    "label": "chair",
                    "box_2d": [-20, 0, 1200, 500],
                    "depth_m": 2.0,
                    "box_3d": [0, 0, 2, -1, 1, 1, 0],
                }
            ]
        }
    )

    # 7. doc_ocr_diagram
    ex_doc = format_task_example(
        doc_ocr_diagram.TASK_NAME,
        image_path="/tmp/img_doc.png",
        regions=[
            {
                "type": "text",
                "polygon": [[100, 100], [100, 900], [250, 900], [250, 100]],
                "text": "Quarterly Results Summary",
            },
            {
                "type": "table",
                "polygon": [[400, 100], [400, 800], [700, 800], [700, 100]],
                "text": "Total: $42.00",
            },
        ],
    )
    deg_doc_obj = json.loads(ex_doc["ground_truth_json"])
    deg_doc_obj[0]["text"] = "Quarterly Result Sumary"
    deg_doc = json.dumps(deg_doc_obj)
    oor_doc = json.dumps(
        [{"type": "text", "polygon": [[0, 0], [0, 1200], [100, 100]], "text": "bad"}]
    )

    # 8. video_tracking
    ex_vid = format_task_example(
        video_tracking.TASK_NAME,
        frame_paths=["/tmp/f0.png", "/tmp/f1.png", "/tmp/f2.png"],
        tracks=[
            {
                "frame_idx": 0,
                "track_id": "obj_1",
                "label": "car",
                "polygon": [[200, 100], [200, 300], [400, 300], [400, 100]],
            },
            {
                "frame_idx": 0,
                "track_id": "obj_2",
                "label": "cyclist",
                "polygon": [[500, 600], [500, 750], [750, 750], [750, 600]],
            },
            {
                "frame_idx": 1,
                "track_id": "obj_1",
                "label": "car",
                "polygon": [[210, 150], [210, 350], [410, 350], [410, 150]],
            },
            {
                "frame_idx": 1,
                "track_id": "obj_2",
                "label": "cyclist",
                "polygon": [[510, 620], [510, 770], [760, 770], [760, 620]],
            },
            {
                "frame_idx": 2,
                "track_id": "obj_1",
                "label": "car",
                "polygon": [[220, 200], [220, 400], [420, 400], [420, 200]],
            },
            {
                "frame_idx": 2,
                "track_id": "obj_2",
                "label": "cyclist",
                "polygon": [[520, 640], [520, 790], [770, 790], [770, 640]],
            },
        ],
        concept="car and cyclist",
    )
    deg_vid_obj = json.loads(ex_vid["ground_truth_json"])
    for item in deg_vid_obj:
        if item["frame_idx"] >= 1:
            item["track_id"] = "obj_2" if item["track_id"] == "obj_1" else "obj_1"
    deg_vid = json.dumps(deg_vid_obj)
    oor_vid = json.dumps(
        [
            {
                "frame_idx": 0,
                "track_id": "obj_1",
                "label": "car",
                "polygon": [[-5, 10], [50, 50], [100, 10]],
            }
        ]
    )

    return {
        OPEN_VOCAB_SEG_TASK_NAME: (ex_seg, deg_seg, oor_seg),
        referring_seg.TASK_NAME: (ex_ref, deg_ref, oor_ref),
        pointing_count.TASK_NAME: (ex_pt, deg_pt, oor_pt),
        pose_keypoints.TASK_NAME: (ex_pose, deg_pose, oor_pose),
        gui_grounding.TASK_NAME: (ex_gui, deg_gui, oor_gui),
        depth_3d.TASK_NAME: (ex_depth, deg_depth, oor_depth),
        doc_ocr_diagram.TASK_NAME: (ex_doc, deg_doc, oor_doc),
        video_tracking.TASK_NAME: (ex_vid, deg_vid, oor_vid),
    }


def run_self_test() -> None:
    """Exercise all 8 vision tasks end-to-end offline (zero GPU)."""
    expected_tasks = [
        "open_vocab_seg",
        "referring_seg",
        "pointing_count",
        "pose_keypoints",
        "gui_grounding",
        "depth_3d",
        "doc_ocr_diagram",
        "video_tracking",
    ]
    assert list_tasks() == expected_tasks, f"Unexpected task list: {list_tasks()}"
    for t in expected_tasks:
        spec = TASK_REGISTRY[t]
        assert isinstance(spec["system_prompt"], str) and spec["system_prompt"].strip()
        assert callable(spec["format_sft_example"])
        assert callable(spec["score_completion"])

    # 1. Per-task SFT formatting, routing, and reward edge cases
    examples = _build_all_8_synthetic_examples()
    all_records: list[dict[str, Any]] = []
    all_exact_preds: list[str] = []
    all_tasks: list[str] = []
    all_gts: list[Any] = []

    for task, (ex, deg_pred, oor_pred) in examples.items():
        # Halo VLM SFT schema check
        assert ex["task"] == task
        assert isinstance(ex["images"], list) and len(ex["images"]) >= 1
        assert isinstance(ex["messages"], list) and len(ex["messages"]) == 3
        assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
        assert "ground_truth" in ex and "ground_truth_json" in ex

        # Routing check: explicit record, record without task field (system prompt match)
        assert route_task(ex) == task
        ex_no_task = {k: v for k, v in ex.items() if k != "task"}
        assert route_task(ex_no_task) == task, f"Failed system-prompt routing for {task}"

        # Reward check: exact, degraded, malformed, empty, out-of-range
        gt = ex["ground_truth"]
        s_exact = score_completion(task, ex["ground_truth_json"], gt)
        assert abs(s_exact["reward"] - 1.0) < 1e-6, f"[{task}] exact != 1.0: {s_exact}"

        s_deg = score_completion(task, deg_pred, gt)
        assert 0.0 < s_deg["reward"] < s_exact["reward"], f"[{task}] degraded out of range: {s_deg}"

        s_oor = score_completion(task, oor_pred, gt)
        assert 0.0 <= s_oor["reward"] < s_exact["reward"], f"[{task}] OOR not penalized: {s_oor}"

        for bad in ("", "not valid json", "{broken"):
            s_bad = score_completion(task, bad, gt)
            assert s_bad["reward"] == 0.0, f"[{task}] malformed {bad!r} -> {s_bad}"

        all_records.append(ex)
        all_exact_preds.append(ex["ground_truth_json"])
        all_tasks.append(task)
        all_gts.append(gt)

    # 2. Natural-language prompt routing spot checks
    nl_cases = [
        ("Segment all instances of: yellow taxi", "open_vocab_seg"),
        ("Segment the mug closest to the laptop", "referring_seg"),
        ("How many apples are on the table? Point to each one.", "pointing_count"),
        ("Detect human pose keypoints for every person.", "pose_keypoints"),
        ("Click the Submit button on the screen.", "gui_grounding"),
        ("Estimate relative depth_m and 3D oriented boxes.", "depth_3d"),
        ("Parse all document OCR text, table, and diagram regions.", "doc_ocr_diagram"),
        ("Track the red car across 3 video keyframes with track_id.", "video_tracking"),
    ]
    for prompt_str, expected in nl_cases:
        routed = route_task(prompt_str)
        assert routed == expected, f"Prompt {prompt_str!r} routed to {routed!r}, expected {expected!r}"

    # 3. Batch reward dispatcher & multi-task evaluation
    batch_rewards = unified_multitask_reward(
        all_exact_preds,
        tasks=all_tasks,
        ground_truth=all_gts,
    )
    assert len(batch_rewards) == 8 and all(abs(r - 1.0) < 1e-6 for r in batch_rewards)

    eval_summary = evaluate_predictions(all_records, all_exact_preds)
    assert eval_summary["num_tasks"] == 8
    assert abs(eval_summary["macro_reward"] - 1.0) < 1e-6

    # 4. Multi-task JSONL dataset mixer (disk round-trip + weighted quotas + determinism)
    custom_weights = {
        "open_vocab_seg": 4.0,
        "referring_seg": 2.0,
        "pointing_count": 1.0,
        "pose_keypoints": 1.0,
        "gui_grounding": 1.0,
        "depth_3d": 1.0,
        "doc_ocr_diagram": 1.0,
        "video_tracking": 1.0,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        task_files: dict[str, Path] = {}
        for task, (ex, _, _) in examples.items():
            p = tmp / f"{task}.jsonl"
            save_jsonl([ex, {**ex, "id": f"{ex['id']}_2"}], p)
            task_files[task] = p

        out_a = tmp / "mixed_a.jsonl"
        out_b = tmp / "mixed_b.jsonl"
        stats_a = mix_jsonl_files(task_files, out_a, weights=custom_weights, total_samples=24, seed=123)
        stats_b = mix_jsonl_files(task_files, out_b, weights=custom_weights, total_samples=24, seed=123)

        assert stats_a["total_samples"] == 24
        assert stats_a["per_task_counts"]["open_vocab_seg"] == 8
        assert stats_a["per_task_counts"]["referring_seg"] == 4
        assert stats_a["per_task_counts"]["video_tracking"] == 2
        assert load_jsonl(out_a) == load_jsonl(out_b), "Mixer must be deterministic for fixed seed"

        reloaded = load_jsonl(out_a)
        assert len(reloaded) == 24
        assert set(r["task"] for r in reloaded) == set(expected_tasks)

    print(
        f"[unified_multitask] self-test PASSED: 8/8 tasks verified "
        f"(macro_reward={eval_summary['macro_reward']:.3f}, mixed_jsonl={stats_a['total_samples']} rows)"
    )


def _parse_kv_pairs(items: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected TASK=VALUE pair, got {item!r}")
        k, v = item.split("=", 1)
        parsed[k.strip()] = v.strip()
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified multi-task router, JSONL dataset mixer, and reward dispatcher for 8 Gemma 4 vision tasks."
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline end-to-end self-test across all 8 tasks")
    parser.add_argument("--list-tasks", action="store_true", help="Print all 8 registered task names")

    subparsers = parser.add_subparsers(dest="command")
    mix_p = subparsers.add_parser("mix", help="Mix per-task JSONL datasets with configurable weights")
    mix_p.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        metavar="TASK=PATH",
        help="Per-task input JSONL files, e.g. open_vocab_seg=a.jsonl referring_seg=b.jsonl",
    )
    mix_p.add_argument(
        "--weights",
        nargs="*",
        default=[],
        metavar="TASK=WEIGHT",
        help="Optional per-task sampling weights, e.g. open_vocab_seg=0.4 referring_seg=0.2",
    )
    mix_p.add_argument("--output", required=True, help="Output mixed JSONL path")
    mix_p.add_argument("--total-samples", type=int, default=None, help="Target number of mixed samples")
    mix_p.add_argument("--seed", type=int, default=42, help="Random seed")
    mix_p.add_argument("--no-oversample", action="store_true", help="Disable oversampling small pools")

    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.list_tasks:
        for t in list_tasks():
            print(t)
        return

    if args.command == "mix":
        task_paths = _parse_kv_pairs(args.inputs)
        weight_map = (
            {k: float(v) for k, v in _parse_kv_pairs(args.weights).items()}
            if args.weights
            else None
        )
        stats = mix_jsonl_files(
            task_paths,
            args.output,
            weights=weight_map,
            total_samples=args.total_samples,
            seed=args.seed,
            allow_oversample=not args.no_oversample,
        )
        print(json.dumps(stats, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
