#!/usr/bin/env python3
"""
Deterministic multi-task evaluation script for Gemma 4 token-native [0, 1000] JSON vision tasks.

Evaluates a baseline model (`--baseline-model google/gemma-4-E4B-it`) and/or a fine-tuned model
(`--model-name-or-path` + optional `--adapter-path`) on a multi-task JSONL dataset
(`--eval-dataset`, e.g., `/mnt/halo/data/multitask_vision/val.jsonl`, optional `--max-per-task 8`).

Handles BOTH single-image (`len(images) == 1`) and multi-frame (`len(images) == 3` for
`video_tracking`) prompts with Gemma 4's `processor.apply_chat_template` by inserting one
`{"type": "image"}` content block per image in the user message.

Uses greedy decoding (`temperature=0.0`, `max_new_tokens=1024`), scores every prediction with
`scripts/vision/unified_multitask.score_completion(task, pred, gt)`, prints a crisp per-task
Base vs Tuned comparison table, and saves full JSON (`--output-json`) with `baseline` and
`target` `per_task` metrics and `per_example` predictions + ground truth + image paths.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

# Ensure repo root is importable when executed directly from any working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vision import unified_multitask  # noqa: E402


# ---------------------------------------------------------------------------
# Dataset loading & prompt extraction
# ---------------------------------------------------------------------------


def _strip_image_placeholders(text: str) -> str:
    """Remove literal `<image>` tags if present so chat template image blocks are not duplicated."""
    cleaned = text.replace("<image>", "").replace("<|image|>", "")
    lines = [line.rstrip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line.strip() or len(lines) == 1).strip()


def _extract_prompt_fields(row: dict[str, Any], task: str) -> tuple[str, str]:
    """Extract (system_prompt, user_prompt) strings from an SFT JSONL record."""
    sys_parts: list[str] = []
    usr_parts: list[str] = []

    messages = row.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip().lower()
            content = msg.get("content", "")
            if isinstance(content, list):
                text = "\n".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") in (None, "text") and part.get("text")
                )
            else:
                text = str(content)
            text = _strip_image_placeholders(text)
            if not text:
                continue
            if role == "system":
                sys_parts.append(text)
            elif role == "user":
                usr_parts.append(text)

    system_prompt = "\n".join(sys_parts).strip()
    if not system_prompt:
        system_prompt = unified_multitask.get_task_spec(task)["system_prompt"]

    user_prompt = "\n".join(usr_parts).strip()
    if not user_prompt:
        for key in ("prompt", "instruction", "query", "concept"):
            val = row.get(key)
            if val:
                user_prompt = _strip_image_placeholders(str(val))
                break

    return system_prompt, user_prompt


def _extract_image_paths(row: dict[str, Any]) -> list[str]:
    """Extract ordered list of image paths for single-image or multi-frame examples."""
    images = row.get("images")
    if isinstance(images, list) and images:
        return [str(p) for p in images]
    if isinstance(images, str) and images.strip():
        return [images.strip()]
    if row.get("frame_paths") and isinstance(row["frame_paths"], list):
        return [str(p) for p in row["frame_paths"]]
    if row.get("image_path"):
        return [str(row["image_path"])]
    if row.get("image"):
        return [str(row["image"])]
    return []


def _extract_ground_truth(row: dict[str, Any]) -> tuple[Any, str]:
    """Return `(ground_truth_obj, ground_truth_json_str)` from an SFT record."""
    if "ground_truth" in row and row["ground_truth"] is not None:
        gt_obj = row["ground_truth"]
        if isinstance(gt_obj, str):
            gt_json = gt_obj
            try:
                gt_obj = json.loads(gt_obj)
            except (TypeError, json.JSONDecodeError):
                pass
        else:
            gt_json = str(row.get("ground_truth_json") or json.dumps(gt_obj, separators=(",", ":")))
        return gt_obj, gt_json

    if "ground_truth_json" in row and row["ground_truth_json"] is not None:
        gt_json = str(row["ground_truth_json"])
        try:
            gt_obj = json.loads(gt_json)
        except (TypeError, json.JSONDecodeError):
            gt_obj = gt_json
        return gt_obj, gt_json

    # Fallback: last assistant message content
    messages = row.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "assistant":
                content = msg.get("content", "")
                gt_json = str(content)
                try:
                    gt_obj = json.loads(gt_json)
                except (TypeError, json.JSONDecodeError):
                    gt_obj = gt_json
                return gt_obj, gt_json

    return [], "[]"


def load_eval_examples(
    dataset_path: str | Path,
    *,
    max_per_task: int | None = None,
    max_samples: int | None = None,
    tasks_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load multi-task eval examples from a JSONL file with optional per-task capping."""
    allowed_tasks: set[str] | None = None
    if tasks_filter:
        allowed_tasks = {unified_multitask.resolve_task_name(t) for t in tasks_filter}

    raw_rows = unified_multitask.load_jsonl(dataset_path)
    per_task_counts: dict[str, int] = defaultdict(int)
    examples: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        task = unified_multitask.route_task(row)
        if allowed_tasks is not None and task not in allowed_tasks:
            continue
        if max_per_task is not None and per_task_counts[task] >= max_per_task:
            continue

        system_prompt, user_prompt = _extract_prompt_fields(row, task)
        images = _extract_image_paths(row)
        gt_obj, gt_json = _extract_ground_truth(row)
        ex_id = str(row.get("id") or f"{task}_{idx:05d}")

        examples.append(
            {
                "id": ex_id,
                "task": task,
                "images": images,
                "system_prompt": system_prompt,
                "prompt": user_prompt,
                "ground_truth": gt_obj,
                "ground_truth_json": gt_json,
            }
        )
        per_task_counts[task] += 1

        if max_samples is not None and len(examples) >= max_samples:
            break

    return examples


# ---------------------------------------------------------------------------
# Gemma 4 chat template construction & inference (single-image & multi-frame)
# ---------------------------------------------------------------------------


def build_gemma4_chat_messages(
    system_prompt: str,
    user_prompt: str,
    num_images: int,
) -> list[dict[str, Any]]:
    """
    Construct Gemma 4 chat messages with one `{"type": "image"}` content block per image.

    Works cleanly for both single-image tasks (`num_images == 1`) and multi-frame
    tasks such as `video_tracking` (`num_images == 3`).
    """
    user_content: list[dict[str, Any]] = [{"type": "image"} for _ in range(max(0, num_images))]
    user_content.append({"type": "text", "text": user_prompt})

    chat_messages: list[dict[str, Any]] = []
    if system_prompt:
        chat_messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    chat_messages.append({"role": "user", "content": user_content})
    return chat_messages


def prepare_processor_inputs(
    processor: Any,
    pil_images: list[Image.Image],
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, dict[str, Any]]:
    """
    Apply Gemma 4 chat template and call `processor(...)` for 1 or N images.

    Returns `(prompt_text, processor_inputs_dict)`.
    """
    chat_messages = build_gemma4_chat_messages(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        num_images=len(pil_images),
    )
    prompt_text = processor.apply_chat_template(
        chat_messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    if len(pil_images) == 0:
        inputs = processor(text=[prompt_text], return_tensors="pt")
    elif len(pil_images) == 1:
        inputs = processor(text=[prompt_text], images=[pil_images[0]], return_tensors="pt")
    else:
        # Multi-frame (e.g., video_tracking with 3 frames): pass nested list for batch_size=1,
        # falling back to flat list with scalar text if a processor variant expects that.
        try:
            inputs = processor(text=[prompt_text], images=[pil_images], return_tensors="pt")
        except (ValueError, TypeError):
            inputs = processor(text=prompt_text, images=pil_images, return_tensors="pt")

    return prompt_text, inputs


def load_vlm_model(
    model_name_or_path: str,
    adapter_path: str | None,
    device: Any,
    dtype: Any,
) -> tuple[Any, Any]:
    """Load Gemma 4 VLM and processor, optionally merging a LoRA adapter."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(model_name_or_path)
    except Exception:
        if not adapter_path:
            raise
        from peft import PeftConfig

        peft_cfg = PeftConfig.from_pretrained(adapter_path)
        processor = AutoProcessor.from_pretrained(peft_cfg.base_model_name_or_path)

    attn_impl = (
        "eager"
        if ("E2B" in model_name_or_path or "E4B" in model_name_or_path or "gemma-4" in model_name_or_path.lower())
        else "sdpa"
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    return model, processor


def generate_prediction(
    model: Any,
    processor: Any,
    pil_images: list[Image.Image],
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    """Run greedy (or sampled) generation for a single-image or multi-frame example."""
    import torch

    _, inputs = prepare_processor_inputs(
        processor=processor,
        pil_images=pil_images,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    target_device = next(model.parameters()).device
    inputs = {
        k: v.to(target_device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }
    prompt_len = int(inputs["input_ids"].shape[1])

    pad_token_id = getattr(processor, "tokenizer", processor).pad_token_id
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": pad_token_id,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    tokenizer = getattr(processor, "tokenizer", processor)
    return tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Scoring & Aggregation
# ---------------------------------------------------------------------------


def evaluate_multitask_predictions(
    examples: list[dict[str, Any]],
    predictions: list[str],
) -> dict[str, Any]:
    """
    Score all predictions using `unified_multitask.score_completion(task, pred, gt)` and
    produce structured `summary`, `per_task`, and `per_example` outputs.
    """
    if len(examples) != len(predictions):
        raise ValueError(f"Expected {len(examples)} predictions, got {len(predictions)}.")

    per_task_scores: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_example: list[dict[str, Any]] = []

    for ex, pred_text in zip(examples, predictions):
        task = unified_multitask.resolve_task_name(str(ex["task"]))
        gt_obj = ex["ground_truth"]
        gt_json = ex.get("ground_truth_json")
        if gt_json is None:
            gt_json = gt_obj if isinstance(gt_obj, str) else json.dumps(gt_obj, separators=(",", ":"))

        metrics = unified_multitask.score_completion(task, pred_text, gt_obj)
        reward = float(metrics.get("reward", 0.0))
        r_format = float(metrics.get("r_format", 0.0))
        format_valid = r_format >= 1.0 - 1e-9

        per_task_scores[task].append(metrics)
        per_example.append(
            {
                "id": str(ex["id"]),
                "task": task,
                "images": list(ex.get("images", [])),
                "prompt": str(ex.get("prompt", "")),
                "system_prompt": str(ex.get("system_prompt", "")),
                "ground_truth": gt_obj,
                "ground_truth_json": str(gt_json),
                "prediction": str(pred_text)[:8000],
                "reward": round(reward, 6),
                "r_format": round(r_format, 6),
                "format_valid": bool(format_valid),
                "metrics": {k: round(float(v), 6) for k, v in metrics.items()},
            }
        )

    canonical_order = unified_multitask.list_tasks()
    ordered_tasks = [t for t in canonical_order if t in per_task_scores]
    for t in sorted(per_task_scores.keys()):
        if t not in ordered_tasks:
            ordered_tasks.append(t)

    per_task: dict[str, dict[str, Any]] = {}
    for task in ordered_tasks:
        items = per_task_scores[task]
        n = len(items)
        keys = sorted({k for item in items for k in item.keys()})
        task_summary: dict[str, Any] = {
            "count": n,
            "mean_reward": round(sum(float(item.get("reward", 0.0)) for item in items) / n, 6),
            "format_valid_rate": round(
                sum(1 for item in items if float(item.get("r_format", 0.0)) >= 1.0 - 1e-9) / n,
                6,
            ),
        }
        for k in keys:
            vals = [float(item[k]) for item in items if k in item]
            task_summary[f"mean_{k}"] = round(sum(vals) / len(vals), 6)
        per_task[task] = task_summary

    macro_reward = (
        sum(float(v["mean_reward"]) for v in per_task.values()) / len(per_task)
        if per_task
        else 0.0
    )
    macro_format_valid = (
        sum(float(v["format_valid_rate"]) for v in per_task.values()) / len(per_task)
        if per_task
        else 0.0
    )
    all_rewards = [float(e["reward"]) for e in per_example]
    all_valid = [1.0 if e["format_valid"] else 0.0 for e in per_example]
    micro_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
    micro_format_valid = sum(all_valid) / len(all_valid) if all_valid else 0.0

    return {
        "summary": {
            "total_examples": len(per_example),
            "num_tasks": len(per_task),
            "macro_reward": round(macro_reward, 6),
            "micro_reward": round(micro_reward, 6),
            "macro_format_valid_rate": round(macro_format_valid, 6),
            "micro_format_valid_rate": round(micro_format_valid, 6),
        },
        "per_task": per_task,
        "per_example": per_example,
    }


def _load_pil_images(image_paths: list[str], images_root: Path | None = None) -> list[Image.Image]:
    pil_images: list[Image.Image] = []
    for raw_path in image_paths:
        p = Path(raw_path)
        if not p.exists() and images_root is not None:
            candidate = images_root / p.name
            if candidate.exists():
                p = candidate
        if not p.exists():
            raise FileNotFoundError(f"Image file not found: {raw_path} (resolved: {p})")
        with Image.open(p) as im:
            pil_images.append(im.convert("RGB"))
    return pil_images


def run_model_eval(
    model_name_or_path: str,
    adapter_path: str | None,
    examples: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    temperature: float,
    device: Any,
    dtype: Any,
    images_root: Path | None = None,
) -> dict[str, Any]:
    """Run inference for one model over all examples and return scored report dict."""
    import torch

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(iterable: Any, **_: Any) -> Any:  # type: ignore[no-redef]
            return iterable

    t0 = time.perf_counter()
    model, processor = load_vlm_model(model_name_or_path, adapter_path, device, dtype)

    predictions: list[str] = []
    desc = f"Eval {Path(model_name_or_path).name}"
    if adapter_path:
        desc += f"+{Path(adapter_path).name}"

    for ex in tqdm(examples, desc=desc):
        pil_images = _load_pil_images(ex["images"], images_root=images_root)
        pred_text = generate_prediction(
            model=model,
            processor=processor,
            pil_images=pil_images,
            system_prompt=ex["system_prompt"],
            user_prompt=ex["prompt"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        predictions.append(pred_text)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = evaluate_multitask_predictions(examples, predictions)
    result["model"] = model_name_or_path
    result["adapter"] = adapter_path
    result["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return result


# ---------------------------------------------------------------------------
# Pretty Printing
# ---------------------------------------------------------------------------


def print_comparison_table(
    baseline_res: dict[str, Any] | None,
    target_res: dict[str, Any],
) -> None:
    """Print a crisp per-task Base vs Fine-Tuned comparison table."""
    target_pt = target_res["per_task"]
    base_pt = baseline_res["per_task"] if baseline_res else None

    if base_pt is not None:
        print("\n=== Multi-Task Vision Evaluation: Base vs Fine-Tuned ===")
        header = (
            f"{'Task':18s} | {'N':>3s} | {'Base Rew':>8s} | {'Tuned Rew':>9s} | "
            f"{'Delta':>8s} | {'Base Fmt':>8s} | {'Tuned Fmt':>9s}"
        )
        print(header)
        print("-" * len(header))
        for task, t_m in target_pt.items():
            b_m = base_pt.get(task, {"mean_reward": 0.0, "format_valid_rate": 0.0})
            n = int(t_m["count"])
            b_r = float(b_m["mean_reward"])
            t_r = float(t_m["mean_reward"])
            b_f = float(b_m["format_valid_rate"])
            t_f = float(t_m["format_valid_rate"])
            print(
                f"{task:18s} | {n:3d} | {b_r:8.4f} | {t_r:9.4f} | "
                f"{t_r - b_r:+8.4f} | {b_f:8.1%} | {t_f:9.1%}"
            )
        print("-" * len(header))
        b_s = baseline_res["summary"]
        t_s = target_res["summary"]
        print(
            f"{'MACRO AVG':18s} | {int(t_s['total_examples']):3d} | "
            f"{float(b_s['macro_reward']):8.4f} | {float(t_s['macro_reward']):9.4f} | "
            f"{float(t_s['macro_reward']) - float(b_s['macro_reward']):+8.4f} | "
            f"{float(b_s['macro_format_valid_rate']):8.1%} | {float(t_s['macro_format_valid_rate']):9.1%}"
        )
        print(
            f"{'MICRO AVG':18s} | {int(t_s['total_examples']):3d} | "
            f"{float(b_s['micro_reward']):8.4f} | {float(t_s['micro_reward']):9.4f} | "
            f"{float(t_s['micro_reward']) - float(b_s['micro_reward']):+8.4f} | "
            f"{float(b_s['micro_format_valid_rate']):8.1%} | {float(t_s['micro_format_valid_rate']):9.1%}"
        )
    else:
        print("\n=== Multi-Task Vision Evaluation ===")
        header = f"{'Task':18s} | {'N':>3s} | {'Reward':>8s} | {'Fmt Valid':>9s}"
        print(header)
        print("-" * len(header))
        for task, t_m in target_pt.items():
            print(
                f"{task:18s} | {int(t_m['count']):3d} | "
                f"{float(t_m['mean_reward']):8.4f} | {float(t_m['format_valid_rate']):8.1%}"
            )
        print("-" * len(header))
        t_s = target_res["summary"]
        print(
            f"{'MACRO AVG':18s} | {int(t_s['total_examples']):3d} | "
            f"{float(t_s['macro_reward']):8.4f} | {float(t_s['macro_format_valid_rate']):8.1%}"
        )


# ---------------------------------------------------------------------------
# Offline Self-Test
# ---------------------------------------------------------------------------


class _MockGemma4Processor:
    """Minimal offline mock verifying single-image and multi-frame chat template handling."""

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert not tokenize
        assert add_generation_prompt
        parts: list[str] = []
        for msg in messages:
            parts.append(f"<start_of_turn>{msg['role']}\n")
            content = msg["content"]
            if isinstance(content, list):
                for block in content:
                    if block.get("type") == "image":
                        parts.append("<|image|>")
                    elif block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
            else:
                parts.append(str(content))
            parts.append("<end_of_turn>\n")
        parts.append("<start_of_turn>model\n")
        return "".join(parts)

    def __call__(
        self,
        *,
        text: Any,
        images: Any = None,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        assert return_tensors == "pt"
        prompt_str = text[0] if isinstance(text, list) else text
        n_tokens = prompt_str.count("<|image|>")
        if images is None:
            n_imgs = 0
        elif isinstance(images, list) and images and isinstance(images[0], list):
            n_imgs = len(images[0])
        elif isinstance(images, list):
            n_imgs = len(images)
        else:
            n_imgs = 1
        if n_tokens != n_imgs:
            raise ValueError(f"Image token mismatch: {n_tokens} tokens vs {n_imgs} images")
        return {"input_ids": [[1, 2, 3]], "num_images": n_imgs}


def _build_synthetic_self_test_records(tmp_dir: Path) -> list[dict[str, Any]]:
    """Build one synthetic SFT record for each of the 8 tasks (with real tiny PNGs)."""
    from scripts.vision import (
        depth_3d,
        doc_ocr_diagram,
        gui_grounding,
        pointing_count,
        pose_keypoints,
        referring_seg,
        video_tracking,
    )

    img_single = tmp_dir / "single.png"
    Image.new("RGB", (64, 64), (40, 80, 120)).save(img_single)
    frames = []
    for i in range(3):
        fp = tmp_dir / f"frame_{i}.png"
        Image.new("RGB", (64, 64), (30 + 30 * i, 60, 100)).save(fp)
        frames.append(str(fp))

    records: list[dict[str, Any]] = [
        unified_multitask.format_open_vocab_seg_example(
            str(img_single),
            "chair",
            [{"label": "chair", "box_2d": [100, 100, 500, 500], "polygon": [[100, 100], [100, 500], [500, 500], [500, 100]]}],
            image_id="ov1",
        ),
        referring_seg.format_sft_example(
            str(img_single),
            "the leftmost red mug",
            [{"label": "mug", "box_2d": [200, 100, 500, 400], "polygon": [[200, 100], [200, 400], [500, 400], [500, 100]]}],
            image_id="ref1",
        ),
        pointing_count.format_sft_example(
            str(img_single),
            "apple",
            [[250, 250], [250, 650], [650, 450]],
            image_id="cnt1",
        ),
        pose_keypoints.format_sft_example(
            str(img_single),
            [
                {
                    "label": "person",
                    "box_2d": [100, 200, 900, 700],
                    "keypoints": {
                        "nose": [180, 450],
                        "left_shoulder": [300, 520],
                        "right_shoulder": [300, 380],
                        "left_hip": [560, 500],
                        "right_hip": [560, 400],
                    },
                }
            ],
            label="person",
            image_id="pose1",
        ),
        gui_grounding.format_sft_example(
            str(img_single),
            "Click the Submit button",
            {"element": "Submit button", "point": [750, 600], "box_2d": [700, 500, 800, 700]},
            example_id="gui1",
        ),
        depth_3d.format_sft_example(
            str(img_single),
            [
                {"label": "cup", "depth_m": 0.9, "box_2d": [500, 200, 800, 400], "box_3d": [-0.3, 0.1, 0.9, 0.1, 0.12, 0.1, 0.0]},
                {"label": "laptop", "depth_m": 2.1, "box_2d": [200, 450, 600, 850], "box_3d": [0.2, 0.0, 2.1, 0.35, 0.25, 0.25, 0.1]},
            ],
            prompt="Order the cup and laptop from nearest to farthest.",
            relations=[{"front": "cup", "behind": "laptop"}],
            example_id="dep1",
        ),
        doc_ocr_diagram.format_sft_example(
            str(img_single),
            [
                {"type": "text", "polygon": [[80, 80], [80, 600], [160, 600], [160, 80]], "text": "INVOICE #1042"},
                {"type": "table", "polygon": [[220, 80], [220, 900], [600, 900], [600, 80]], "text": "Item | Qty | Total"},
            ],
            example_id="ocr1",
        ),
        video_tracking.format_sft_example(
            frames,
            [
                {"frame_idx": 0, "track_id": "car_1", "label": "car", "polygon": [[400, 100], [400, 300], [600, 300], [600, 100]]},
                {"frame_idx": 1, "track_id": "car_1", "label": "car", "polygon": [[400, 350], [400, 550], [600, 550], [600, 350]]},
                {"frame_idx": 2, "track_id": "car_1", "label": "car", "polygon": [[400, 600], [400, 800], [600, 800], [600, 600]]},
            ],
            concept="car",
            example_id="vid1",
        ),
    ]
    return records


def run_self_test() -> None:
    """Offline self-test verifying JSONL loading, 1-image & 3-image chat templates, scoring, and JSON output."""
    with tempfile.TemporaryDirectory(prefix="eval_mt_selftest_") as tmp:
        tmp_dir = Path(tmp)
        records = _build_synthetic_self_test_records(tmp_dir)
        val_jsonl = tmp_dir / "val.jsonl"
        unified_multitask.save_jsonl(records, val_jsonl)

        examples = load_eval_examples(val_jsonl, max_per_task=4)
        assert len(examples) == 8, f"Expected 8 examples, got {len(examples)}"

        # Verify single-image and 3-frame video_tracking processor input construction
        mock_proc = _MockGemma4Processor()
        for ex in examples:
            pil_imgs = _load_pil_images(ex["images"])
            prompt_text, inputs = prepare_processor_inputs(
                mock_proc,
                pil_imgs,
                ex["system_prompt"],
                ex["prompt"],
            )
            expected_n = 3 if ex["task"] == "video_tracking" else 1
            assert len(pil_imgs) == expected_n, f"{ex['task']}: expected {expected_n} images"
            assert prompt_text.count("<|image|>") == expected_n, f"{ex['task']}: image token count mismatch"
            assert inputs["num_images"] == expected_n

        # Mock Base (bad JSON / misses) vs Tuned (exact GT)
        base_preds = ["Sorry, I cannot output JSON coordinates." for _ in examples]
        tuned_preds = [ex["ground_truth_json"] for ex in examples]

        base_res = evaluate_multitask_predictions(examples, base_preds)
        tuned_res = evaluate_multitask_predictions(examples, tuned_preds)

        assert base_res["summary"]["macro_reward"] < 0.05, f"Unexpected base reward: {base_res['summary']}"
        assert tuned_res["summary"]["macro_reward"] > 0.98, f"Unexpected tuned reward: {tuned_res['summary']}"
        assert len(tuned_res["per_task"]) == 8
        assert len(tuned_res["per_example"]) == 8

        out_json = tmp_dir / "eval_report.json"
        report = {
            "seed": 42,
            "eval_dataset": str(val_jsonl),
            "baseline": base_res,
            "target": tuned_res,
        }
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        reloaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert reloaded["target"]["summary"]["num_tasks"] == 8

        print("Self-test passed (8/8 tasks, single-image + 3-frame chat template verified):")
        print_comparison_table(base_res, tuned_res)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Base vs Fine-Tuned Gemma 4 across all 8 multi-task vision capabilities"
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline unit test and exit")
    parser.add_argument("--model-name-or-path", type=str, default=None, help="Target model checkpoint or HF Hub ID")
    parser.add_argument("--adapter-path", type=str, default=None, help="Optional LoRA adapter for target model")
    parser.add_argument("--baseline-model", type=str, default=None, help="Optional baseline model (e.g. google/gemma-4-E4B-it)")
    parser.add_argument("--eval-dataset", type=str, default=None, help="Path to multi-task eval JSONL")
    parser.add_argument("--images-root", type=Path, default=None, help="Optional fallback directory for image filenames")
    parser.add_argument("--max-per-task", type=int, default=None, help="Optional cap on examples per task (e.g. 8)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on total examples")
    parser.add_argument("--tasks", type=str, nargs="*", default=None, help="Optional subset of task names")
    parser.add_argument("--output-json", type=Path, default=None, help="Path to save full evaluation JSON")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 for greedy decoding")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.model_name_or_path or not args.eval_dataset:
        parser.error("--model-name-or-path and --eval-dataset are required (unless using --self-test).")

    import torch

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    examples = load_eval_examples(
        args.eval_dataset,
        max_per_task=args.max_per_task,
        max_samples=args.max_samples,
        tasks_filter=args.tasks,
    )
    task_counts: dict[str, int] = defaultdict(int)
    for ex in examples:
        task_counts[ex["task"]] += 1
    print(f"Loaded {len(examples)} eval examples from {args.eval_dataset}: {dict(sorted(task_counts.items()))}")

    report: dict[str, Any] = {
        "seed": args.seed,
        "eval_dataset": str(args.eval_dataset),
        "max_per_task": args.max_per_task,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "tasks": sorted(task_counts.keys()),
    }

    baseline_res: dict[str, Any] | None = None
    if args.baseline_model:
        baseline_res = run_model_eval(
            model_name_or_path=args.baseline_model,
            adapter_path=None,
            examples=examples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            device=device,
            dtype=dtype,
            images_root=args.images_root,
        )
        report["baseline"] = baseline_res

    target_res = run_model_eval(
        model_name_or_path=args.model_name_or_path,
        adapter_path=args.adapter_path,
        examples=examples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        device=device,
        dtype=dtype,
        images_root=args.images_root,
    )
    report["target"] = target_res

    print_comparison_table(baseline_res, target_res)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved multi-task evaluation report to {args.output_json}")


if __name__ == "__main__":
    main()
