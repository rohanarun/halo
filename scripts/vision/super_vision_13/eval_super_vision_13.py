#!/usr/bin/env python3
"""Universal Base-vs-Tuned evaluator for the 13 Super-Vision tasks, for ANY Hugging Face VLM.

Works with any ``AutoModelForImageTextToText`` + ``AutoProcessor`` checkpoint (Gemma 4, Qwen3.5, Ministral-3,
Inkling-2, ...), optionally merging a PEFT LoRA adapter. Handles 1-image prompts and the 3-frame ``video_tracking``
prompt (one ``{"type": "image"}`` block per image). Scores:
  * 8 tasks via ``scripts/vision/unified_multitask.score_completion`` (open_vocab_seg, referring_seg, pointing_count,
    pose_keypoints, gui_grounding, depth_3d, doc_ocr_diagram, video_tracking)
  * 5 tasks via ``scripts/vision/reasoning`` verifiers (counterfactual_physics, meaningful_absence, sql_over_pixels,
    gaze_intent, causal_hazard)
and prints a 13-task Base vs Tuned table plus macro average, saving full JSON.

Example (1xH200):
    python scripts/vision/super_vision_13/eval_super_vision_13.py \\
        --baseline-model google/gemma-4-E4B-it \\
        --model-name-or-path rohanarun/Super-Vision \\
        --eval-dataset rohanarun/Super-Vision-13-dataset --split validation --max-per-task 0 \\
        --output-json bench146_gemma4.json
Offline check:  python scripts/vision/super_vision_13/eval_super_vision_13.py --self-test
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vision import eval_multitask_vision as emv  # noqa: E402
from scripts.vision import reasoning, unified_multitask  # noqa: E402

UNIFIED_TASKS: tuple[str, ...] = tuple(unified_multitask.list_tasks())
REASONING_TASKS: tuple[str, ...] = tuple(reasoning.REASONING_TASKS)
ALL_TASKS: tuple[str, ...] = (*UNIFIED_TASKS, *REASONING_TASKS)
assert len(ALL_TASKS) == 13, ALL_TASKS


# ---------------------------------------------------------------------------
# Scoring + data
# ---------------------------------------------------------------------------


def score_one(task: str, prediction: str, ground_truth_json: Any) -> dict[str, float]:
    """Score one completion with the right verifier; never raises. Result always has `reward` in [0, 1]."""
    gt: Any = ground_truth_json
    if isinstance(gt, str):
        try:
            gt = json.loads(gt)
        except (TypeError, json.JSONDecodeError):
            pass
    try:
        if task in UNIFIED_TASKS:
            out = unified_multitask.score_completion(task, prediction or "", gt)
        else:
            out = reasoning.score_reasoning_completion(task, prediction or "", ground_truth_json)
        out = {k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    except Exception as exc:  # a malformed prediction must never kill an eval run
        print(f"[warn] scorer failed for {task}: {type(exc).__name__}: {exc}", file=sys.stderr)
        out = {}
    out["reward"] = max(0.0, min(1.0, out.get("reward", 0.0)))
    return out


def _iter_dataset_rows(path: str | Path, split: str = "validation"):
    """Yield rows from a local JSONL file or a Hugging Face Hub dataset."""
    p = Path(path)
    if p.exists():
        yield from unified_multitask.load_jsonl(p)
        return

    from datasets import load_dataset

    candidates: list[str] = []
    for cand in (split, "validation", "val", "test", "train"):
        if cand and cand not in candidates:
            candidates.append(cand)

    last_exc: Exception | None = None
    for cand in candidates:
        try:
            ds = load_dataset(str(path), split=cand)
            for row in ds:
                yield dict(row)
            return
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(
        f"Failed to load dataset {path!r} (not a local file, and HF splits {candidates} all failed): {last_exc}"
    ) from last_exc


def _extract_images(row: dict[str, Any]) -> list[Any]:
    """Extract ordered images (PIL.Image objects, HF image dicts, or path strings)."""
    images = row.get("images")
    if isinstance(images, list) and images:
        return list(images)
    if isinstance(images, Image.Image):
        return [images]
    if isinstance(images, str) and images.strip():
        return [images.strip()]
    single = row.get("image")
    if isinstance(single, Image.Image):
        return [single]
    return emv._extract_image_paths(row)


def _to_pil_images(images: list[Any], images_root: Path | None = None) -> list[Image.Image]:
    """Convert a list of PIL Images, HF image dicts, or path strings into RGB PIL Images."""
    pil_images: list[Image.Image] = []
    for item in images:
        if isinstance(item, Image.Image):
            pil_images.append(item.convert("RGB"))
        elif isinstance(item, dict):
            if item.get("bytes"):
                with Image.open(io.BytesIO(item["bytes"])) as im:
                    pil_images.append(im.convert("RGB"))
            elif item.get("path"):
                pil_images.extend(emv._load_pil_images([item["path"]], images_root=images_root))
            else:
                raise ValueError(f"Unsupported image dict keys: {sorted(item.keys())}")
        else:
            pil_images.extend(emv._load_pil_images([str(item)], images_root=images_root))
    return pil_images


def _serialize_images(images: list[Any]) -> list[str]:
    """Convert image entries (paths or PIL Images) to JSON-serializable strings."""
    out: list[str] = []
    for item in images:
        if isinstance(item, Image.Image):
            out.append(f"<PIL.Image {item.size[0]}x{item.size[1]}>")
        elif isinstance(item, dict):
            out.append(str(item.get("path") or "<image-bytes>"))
        else:
            out.append(str(item))
    return out


def load_examples(
    path: str | Path,
    max_per_task: int | None,
    tasks: list[str] | None,
    split: str = "validation",
) -> list[dict[str, Any]]:
    wanted = set(tasks) if tasks else None
    counts: dict[str, int] = defaultdict(int)
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(_iter_dataset_rows(path, split=split)):
        if isinstance(row.get("messages"), str):
            try:
                row = {**row, "messages": json.loads(row["messages"])}
            except (TypeError, json.JSONDecodeError):
                pass
        task = str(row.get("task") or unified_multitask.route_task(row))
        if task not in ALL_TASKS:
            task = unified_multitask.resolve_task_name(task)
        if wanted and task not in wanted:
            continue
        if max_per_task is not None and max_per_task > 0 and counts[task] >= max_per_task:
            continue
        counts[task] += 1
        system_prompt, user_prompt = emv._extract_prompt_fields(row, task) if task in UNIFIED_TASKS else _prompts(row)
        gt_obj, gt_json = emv._extract_ground_truth(row)
        out.append(
            {
                "id": str(row.get("id") or f"{task}_{idx:05d}"),
                "task": task,
                "images": _extract_images(row),
                "system_prompt": system_prompt,
                "prompt": user_prompt,
                "ground_truth": gt_obj,
                "ground_truth_json": gt_json,
            }
        )
    return out


def _prompts(row: dict[str, Any]) -> tuple[str, str]:
    sys_parts, usr_parts = [], []
    for m in row.get("messages") or []:
        if not isinstance(m, dict):
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            raw = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") in (None, "text") and part.get("text")
            )
        else:
            raw = content if isinstance(content, str) else str(content)
        text = emv._strip_image_placeholders(raw)
        if m.get("role") == "system":
            sys_parts.append(text)
        elif m.get("role") == "user":
            usr_parts.append(text)
    return "\n".join(sys_parts).strip(), "\n".join(usr_parts).strip()


def aggregate(examples: list[dict[str, Any]], predictions: list[str]) -> dict[str, Any]:
    if len(examples) != len(predictions):
        raise ValueError(f"{len(examples)} examples vs {len(predictions)} predictions")
    buckets: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_example = []
    for ex, pred in zip(examples, predictions):
        m = score_one(ex["task"], pred, ex["ground_truth_json"])
        buckets[ex["task"]].append(m)
        per_example.append(
            {
                "id": ex["id"],
                "task": ex["task"],
                "images": _serialize_images(ex["images"]),
                "prompt": ex["prompt"],
                "ground_truth_json": ex["ground_truth_json"],
                "prediction": str(pred)[:8000],
                "reward": round(m["reward"], 6),
                "r_format": round(m.get("r_format", 0.0), 6),
                "format_valid": m.get("r_format", 0.0) >= 1.0 - 1e-9,
                "metrics": {k: round(v, 6) for k, v in m.items()},
            }
        )
    per_task: dict[str, dict[str, Any]] = {}
    for t in ALL_TASKS:
        items = buckets.get(t)
        if not items:
            continue
        n = len(items)
        per_task[t] = {
            "count": n,
            "mean_reward": round(sum(i["reward"] for i in items) / n, 6),
            "format_valid_rate": round(sum(1 for i in items if i.get("r_format", 0.0) >= 1.0 - 1e-9) / n, 6),
        }
    macro = sum(v["mean_reward"] for v in per_task.values()) / len(per_task) if per_task else 0.0
    macro_fmt = sum(v["format_valid_rate"] for v in per_task.values()) / len(per_task) if per_task else 0.0
    micro = sum(e["reward"] for e in per_example) / len(per_example) if per_example else 0.0
    return {
        "summary": {
            "total_examples": len(per_example),
            "num_tasks": len(per_task),
            "macro_reward": round(macro, 6),
            "micro_reward": round(micro, 6),
            "macro_format_valid_rate": round(macro_fmt, 6),
        },
        "per_task": per_task,
        "per_example": per_example,
    }


def format_table(base: dict[str, Any] | None, tuned: dict[str, Any]) -> str:
    lines = []
    hdr = f"{'#':>2} {'task':<24} {'n':>3} " + (f"{'Base':>8} {'Tuned':>8} {'Delta':>8}  {'fmt Base->Tuned':>17}" if base else f"{'Tuned':>8} {'fmt':>6}")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for i, t in enumerate(ALL_TASKS, 1):
        tt = tuned["per_task"].get(t)
        if tt is None:
            lines.append(f"{i:>2} {t:<24} {'-':>3}  (no examples)")
            continue
        if base:
            bt = base["per_task"].get(t)
            if bt is None:
                lines.append(f"{i:>2} {t:<24} {tt['count']:>3} {'-':>8} {tt['mean_reward']:>8.4f}")
                continue
            d = tt["mean_reward"] - bt["mean_reward"]
            fmt = f"{bt['format_valid_rate'] * 100:.0f}% -> {tt['format_valid_rate'] * 100:.0f}%"
            lines.append(f"{i:>2} {t:<24} {tt['count']:>3} {bt['mean_reward']:>8.4f} {tt['mean_reward']:>8.4f} {d:>+8.4f}  {fmt:>17}")
        else:
            lines.append(f"{i:>2} {t:<24} {tt['count']:>3} {tt['mean_reward']:>8.4f} {tt['format_valid_rate'] * 100:>5.0f}%")
    lines.append("-" * len(hdr))
    ts = tuned["summary"]
    if base:
        bs = base["summary"]
        d = ts["macro_reward"] - bs["macro_reward"]
        fmt = f"{bs['macro_format_valid_rate'] * 100:.0f}% -> {ts['macro_format_valid_rate'] * 100:.0f}%"
        lines.append(f"{'':>2} {'MACRO (13-task)':<24} {ts['total_examples']:>3} {bs['macro_reward']:>8.4f} {ts['macro_reward']:>8.4f} {d:>+8.4f}  {fmt:>17}")
    else:
        lines.append(f"{'':>2} {'MACRO (13-task)':<24} {ts['total_examples']:>3} {ts['macro_reward']:>8.4f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Model loading + inference (any HF VLM)
# ---------------------------------------------------------------------------


def resolve_attn(model_id: str, override: str | None) -> str | None:
    """`None` -> let transformers pick. Gemma 4 needs eager (E2B/E4B) / sdpa (26B-A4B)."""
    if override and override != "auto":
        return override
    low = model_id.lower()
    if "gemma-4" in low:
        return "sdpa" if "26b" in low or "31b" in low else "eager"
    return None


def _resolve_model_and_adapter(model_id: str, adapter: str | None) -> tuple[str, str | None]:
    """Auto-detect when `model_id` is a PEFT adapter repo/dir (adapter_config.json without config.json)."""
    if adapter:
        return model_id, adapter

    p = Path(model_id)
    if p.is_dir():
        adapter_cfg = p / "adapter_config.json"
        if adapter_cfg.is_file() and not (p / "config.json").is_file():
            data = json.loads(adapter_cfg.read_text(encoding="utf-8"))
            base = data.get("base_model_name_or_path")
            if base:
                return str(base), model_id
        return model_id, None

    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        return model_id, None
    except Exception:
        try:
            from peft import PeftConfig

            peft_cfg = PeftConfig.from_pretrained(model_id)
            if peft_cfg.base_model_name_or_path:
                return str(peft_cfg.base_model_name_or_path), model_id
        except Exception:
            pass
    return model_id, None


def load_model(model_id: str, adapter: str | None, attn: str | None, dtype_name: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id, adapter = _resolve_model_and_adapter(model_id, adapter)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    try:
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    except Exception:
        if not adapter:
            raise
        from peft import PeftConfig

        processor = AutoProcessor.from_pretrained(PeftConfig.from_pretrained(adapter).base_model_name_or_path, trust_remote_code=True)
    kwargs: dict[str, Any] = {"torch_dtype": dtype, "trust_remote_code": True}
    a = resolve_attn(model_id, attn)
    if a:
        kwargs["attn_implementation"] = a
    kwargs["device_map"] = "auto" if torch.cuda.is_available() else None
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(model, adapter)
        try:
            model = peft_model.merge_and_unload()
        except Exception as exc:
            print(f"[warn] merge_and_unload failed ({type(exc).__name__}: {exc}); evaluating with active PEFT adapter", file=sys.stderr)
            model = peft_model
    model.eval()
    return model, processor


def run_model(
    model_id: str,
    adapter: str | None,
    examples: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    import torch

    t0 = time.perf_counter()
    model, processor = load_model(model_id, adapter, args.attn_implementation, args.dtype)
    preds: list[str] = []
    tag = model_id + (f"+{Path(adapter).name}" if adapter else "")
    for i, ex in enumerate(examples):
        imgs = _to_pil_images(ex["images"], images_root=args.images_root)
        try:
            pred = emv.generate_prediction(model, processor, imgs, ex["system_prompt"], ex["prompt"], args.max_new_tokens, args.temperature)
        except Exception as exc:  # OOM / processor error on one row must not lose the whole run
            print(f"[warn] {tag} {ex['id']}: {type(exc).__name__}: {exc}", file=sys.stderr)
            pred = ""
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        preds.append(pred)
        if (i + 1) % 10 == 0 or i + 1 == len(examples):
            print(f"  {tag}: {i + 1}/{len(examples)}", flush=True)
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    res = aggregate(examples, preds)
    res.update(model=model_id, adapter=adapter, elapsed_sec=round(time.perf_counter() - t0, 2))
    return res


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    examples = load_examples(args.eval_dataset, args.max_per_task, args.tasks, split=args.split)
    present = sorted({e["task"] for e in examples}, key=ALL_TASKS.index)
    print(f"Loaded {len(examples)} examples over {len(present)}/13 tasks")
    report: dict[str, Any] = {
        "eval_dataset": str(args.eval_dataset),
        "split": args.split,
        "max_per_task": args.max_per_task,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "tasks": list(ALL_TASKS),
    }
    base = run_model(args.baseline_model, None, examples, args) if args.baseline_model else None
    if base:
        report["baseline"] = base
    tuned = run_model(args.model_name_or_path, args.adapter_path, examples, args)
    report["target"] = tuned
    print()
    print(format_table(base, tuned))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.output_json}")
    return report


# ---------------------------------------------------------------------------
# Offline self-test (no model download, no GPU)
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return "[]"


class _FakeProcessor:
    """Mimics HF processors: records the number of image blocks / images it was handed."""

    tokenizer = _FakeTokenizer()

    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        n = sum(1 for m in messages for p in m["content"] if p.get("type") == "image")
        return f"<img>{n}"

    def __call__(self, text=None, images=None, return_tensors="pt"):
        import torch

        n_blocks = int(text[0].split("<img>")[1]) if isinstance(text, list) else int(text.split("<img>")[1])
        flat = images[0] if images and isinstance(images[0], list) else (images or [])
        self.calls.append((n_blocks, len(flat)))
        return {"input_ids": torch.ones((1, 5), dtype=torch.long)}


class _FakeModel:
    def parameters(self):
        import torch

        yield torch.zeros(1)

    def generate(self, **kw):
        import torch

        return torch.ones((1, 8), dtype=torch.long)


def run_self_test() -> None:
    from scripts.vision.super_vision_13 import merge_13task_dataset as merge

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mt_train, mt_val, rs_train, rs_val = merge.make_synthetic_sources(td_p)
        rows, _ = merge.merge_split(mt_val, rs_val, "val")
        merge.write_jsonl(rows, td_p / "val.jsonl")

        examples = load_examples(td_p / "val.jsonl", max_per_task=2, tasks=None)
        got = {e["task"] for e in examples}
        assert got == set(ALL_TASKS), f"missing tasks: {set(ALL_TASKS) - got}"
        vt = [e for e in examples if e["task"] == "video_tracking"]
        assert vt and all(len(e["images"]) == 3 for e in vt), "video_tracking must carry 3 frames"
        assert all(len(e["images"]) == 1 for e in examples if e["task"] != "video_tracking")
        assert all(e["system_prompt"] and e["prompt"] for e in examples)

        # oracle (GT) predictions -> high reward on all 13; empty -> 0 on all 13
        oracle = aggregate(examples, [e["ground_truth_json"] for e in examples])
        empty = aggregate(examples, ["" for _ in examples])
        assert oracle["summary"]["num_tasks"] == 13
        for t in ALL_TASKS:
            assert oracle["per_task"][t]["mean_reward"] > 0.9, (t, oracle["per_task"][t])
            assert empty["per_task"][t]["mean_reward"] == 0.0, (t, empty["per_task"][t])
        assert oracle["summary"]["macro_reward"] > 0.9 and empty["summary"]["macro_reward"] == 0.0

        table = format_table(empty, oracle)
        assert all(t in table for t in ALL_TASKS) and "MACRO" in table
        print(table)

        # processor plumbing for 1-image and 3-frame prompts (needs torch; skipped if unavailable)
        try:
            import torch  # noqa: F401
        except Exception:
            print("[eval_super_vision_13] torch unavailable: skipped generation plumbing check")
        else:
            proc, model = _FakeProcessor(), _FakeModel()
            for ex in (examples[0], vt[0]):
                imgs = emv._load_pil_images(ex["images"])
                out = emv.generate_prediction(model, proc, imgs, ex["system_prompt"], ex["prompt"], 8, 0.0)
                assert out == "[]"
            assert proc.calls[0] == (1, 1) and proc.calls[1] == (3, 3), proc.calls

        # JSON round trip
        rep = {"baseline": empty, "target": oracle}
        out_json = td_p / "r.json"
        out_json.write_text(json.dumps(rep))
        assert json.loads(out_json.read_text())["target"]["summary"]["num_tasks"] == 13

        # max_per_task=0 means unlimited
        all_examples = load_examples(td_p / "val.jsonl", max_per_task=0, tasks=None)
        assert len(all_examples) >= len(examples)

        # PIL Image objects in ex["images"] work in both _to_pil_images and JSON serialization
        pil_ex = {**examples[0], "images": _to_pil_images(examples[0]["images"])}
        assert len(_to_pil_images(pil_ex["images"])) == len(examples[0]["images"])
        pil_agg = aggregate([pil_ex], [pil_ex["ground_truth_json"]])
        json.dumps(pil_agg)

        # local PEFT adapter auto-detection
        fake_adapter = td_p / "fake_adapter"
        fake_adapter.mkdir()
        (fake_adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "thinkingmachines/Inkling-2-Mini"}), encoding="utf-8"
        )
        assert _resolve_model_and_adapter(str(fake_adapter), None) == (
            "thinkingmachines/Inkling-2-Mini",
            str(fake_adapter),
        )

        assert resolve_attn("google/gemma-4-E4B-it", None) == "eager"
        assert resolve_attn("google/gemma-4-26B-A4B-it", None) == "sdpa"
        assert resolve_attn("Qwen/Qwen3.5-9B", None) is None
        assert resolve_attn("Qwen/Qwen3.5-9B", "flash_attention_2") == "flash_attention_2"
    print("[eval_super_vision_13] self-test OK (13 tasks scored, 1-image + 3-frame prompts, table, JSON)")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline-model", default=None, help="base HF model id (omit to evaluate only the target)")
    ap.add_argument("--model-name-or-path", default=None, help="target HF model id/path (base of adapter, or merged)")
    ap.add_argument("--adapter-path", default=None, help="optional PEFT LoRA adapter merged into the target")
    ap.add_argument("--eval-dataset", type=str, default="rohanarun/Super-Vision-13-dataset")
    ap.add_argument("--split", default="validation", help="HF dataset split (used when --eval-dataset is a Hub repo)")
    ap.add_argument("--images-root", type=Path, default=None, help="fallback dir to resolve images by basename")
    ap.add_argument("--max-per-task", type=int, default=8)
    ap.add_argument("--tasks", nargs="*", default=None, help="subset of the 13 task names")
    ap.add_argument("--attn-implementation", default="auto", help="auto|eager|sdpa|flash_attention_2")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--output-json", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if not args.self_test and not args.model_name_or_path:
        ap.error("--model-name-or-path is required (unless --self-test)")
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    run_eval(args)


if __name__ == "__main__":
    main()
