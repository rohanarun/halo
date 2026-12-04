#!/usr/bin/env python3
"""
Evaluate Base `google/gemma-4-E4B-it` vs fine-tuned Super-Vision v2 on the 5 reasoning-CV tasks and render
crisp 3-panel real-inference comparison PNGs: `1. Ground Truth | 2. Base Gemma 4 | 3. Super-Vision v2`.

  --mode eval    run inference (greedy, temperature 0.0, max_new_tokens 1024), print per-task Base vs Tuned table,
                 save JSON (baseline/target -> summary, per_task, per_example)
  --mode render  read that JSON and draw one best held-out example per task (polygons, gaze rays, hazard reason
                 banners, INVALID JSON / MISS / FALSE POSITIVE badges on Base)
  --mode both    eval then render
  --self-test    offline: synthetic scenes + mock predictions, no model, no GPU
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vision import reasoning  # noqa: E402

REASONING_TASKS = reasoning.REASONING_TASKS
TASK_TITLES = {
    "counterfactual_physics": "Counterfactual Physics",
    "meaningful_absence": "Meaningful Absence",
    "sql_over_pixels": "SQL-Over-Pixels",
    "gaze_intent": "Gaze & Intent Grounding",
    "causal_hazard": "Causal Hazard",
    "open_vocab_seg": "Open-Vocab Segmentation (replay)",
}
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
PALETTE = [(231, 76, 60), (46, 204, 113), (52, 152, 219), (241, 196, 15), (155, 89, 182), (230, 126, 34)]


# ---------------------------------------------------------------------------
# Data loading + scoring
# ---------------------------------------------------------------------------


def load_examples(path: str | Path, max_per_task: int | None = None, tasks: list[str] | None = None) -> list[dict[str, Any]]:
    counts: dict[str, int] = defaultdict(int)
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            t = row["task"]
            if tasks and t not in tasks:
                continue
            if max_per_task is not None and counts[t] >= max_per_task:
                continue
            counts[t] += 1
            msgs = row["messages"]
            out.append(
                {
                    "id": row["id"],
                    "task": t,
                    "images": list(row["images"]),
                    "system_prompt": msgs[0]["content"] if msgs[0]["role"] == "system" else "",
                    "prompt": next(m["content"] for m in msgs if m["role"] == "user"),
                    "ground_truth_json": row["ground_truth_json"],
                }
            )
    return out


def aggregate(
    examples: list[dict[str, Any]],
    predictions: list[str],
    scorer: Callable[[str, str, str], dict[str, float]] | None = None,
) -> dict[str, Any]:
    scorer = scorer or reasoning.score_reasoning_completion
    per_example, buckets = [], defaultdict(list)
    for ex, pred in zip(examples, predictions):
        m = scorer(ex["task"], pred, ex["ground_truth_json"])
        m = {k: float(v) for k, v in m.items() if isinstance(v, (int, float))}
        buckets[ex["task"]].append(m)
        per_example.append(
            {
                "id": ex["id"], "task": ex["task"], "images": ex["images"], "prompt": ex["prompt"],
                "ground_truth_json": ex["ground_truth_json"], "prediction": pred[:8000],
                "reward": round(m.get("reward", 0.0), 6), "r_format": round(m.get("r_format", 0.0), 6),
                "format_valid": m.get("r_format", 0.0) >= 0.999, "metrics": {k: round(v, 6) for k, v in m.items()},
            }
        )
    per_task = {}
    order = [t for t in (*REASONING_TASKS, "open_vocab_seg") if t in buckets]
    for t in order:
        items = buckets[t]
        n = len(items)
        d: dict[str, Any] = {
            "count": n,
            "mean_reward": round(sum(i.get("reward", 0.0) for i in items) / n, 6),
            "format_valid_rate": round(sum(1 for i in items if i.get("r_format", 0.0) >= 0.999) / n, 6),
        }
        negs = [i for i in items if i.get("is_negative", 0.0) >= 0.5]
        if negs:  # 0% FPR bookkeeping for safe / empty-GT scenes
            d["negative_count"] = len(negs)
            d["negative_accuracy"] = round(sum(i.get("neg_correct", 0.0) for i in negs) / len(negs), 6)
            d["false_positive_rate"] = round(sum(i.get("false_positive", 0.0) for i in negs) / len(negs), 6)
        per_task[t] = d
    macro = sum(v["mean_reward"] for v in per_task.values()) / max(1, len(per_task))
    macro_fmt = sum(v["format_valid_rate"] for v in per_task.values()) / max(1, len(per_task))
    return {
        "summary": {"total_examples": len(per_example), "num_tasks": len(per_task), "macro_reward": round(macro, 6),
                    "macro_format_valid_rate": round(macro_fmt, 6)},
        "per_task": per_task,
        "per_example": per_example,
    }


def print_table(base: dict[str, Any] | None, tuned: dict[str, Any]) -> None:
    hdr = f"{'Task':24s} | {'N':>3s} | {'Base':>7s} | {'Tuned':>7s} | {'Delta':>7s} | {'Base fmt':>8s} | {'Tuned fmt':>9s}"
    print("\n=== Super-Vision v2 Reasoning Eval: Base vs Tuned (mean verifier reward) ===")
    print(hdr)
    print("-" * len(hdr))
    for t, tm in tuned["per_task"].items():
        bm = base["per_task"].get(t) if base else None
        b = bm["mean_reward"] if bm else float("nan")
        bf = bm["format_valid_rate"] if bm else float("nan")
        print(f"{t:24s} | {tm['count']:3d} | {b:7.4f} | {tm['mean_reward']:7.4f} | {tm['mean_reward'] - b:+7.4f} | {bf:8.1%} | {tm['format_valid_rate']:9.1%}")
    print("-" * len(hdr))
    ts = tuned["summary"]
    bs = base["summary"] if base else {"macro_reward": float("nan"), "macro_format_valid_rate": float("nan")}
    print(f"{'MACRO AVG':24s} | {ts['total_examples']:3d} | {bs['macro_reward']:7.4f} | {ts['macro_reward']:7.4f} | "
          f"{ts['macro_reward'] - bs['macro_reward']:+7.4f} | {bs['macro_format_valid_rate']:8.1%} | {ts['macro_format_valid_rate']:9.1%}")
    ch_t = tuned["per_task"].get("causal_hazard", {})
    if "negative_accuracy" in ch_t:
        ch_b = base["per_task"].get("causal_hazard", {}) if base else {}
        print(f"causal_hazard safe-scene negatives: Base acc={ch_b.get('negative_accuracy', float('nan')):.1%} "
              f"FPR={ch_b.get('false_positive_rate', float('nan')):.1%} | Tuned acc={ch_t['negative_accuracy']:.1%} FPR={ch_t['false_positive_rate']:.1%}")


def run_inference_eval(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from scripts.vision import eval_multitask_vision as emv

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    examples = load_examples(args.eval_dataset, args.max_per_task, args.tasks)
    print(f"Loaded {len(examples)} examples: { {t: sum(1 for e in examples if e['task'] == t) for t in sorted({e['task'] for e in examples})} }")

    def run(model_id: str, adapter: str | None) -> dict[str, Any]:
        model, processor = emv.load_vlm_model(model_id, adapter, device, dtype)
        preds = []
        for i, ex in enumerate(examples):
            imgs = emv._load_pil_images(ex["images"], images_root=args.images_root)
            preds.append(emv.generate_prediction(model, processor, imgs, ex["system_prompt"], ex["prompt"], args.max_new_tokens, args.temperature))
            if (i + 1) % 10 == 0:
                print(f"  {model_id}{'+' + adapter if adapter else ''}: {i + 1}/{len(examples)}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        res = aggregate(examples, preds)
        res["model"], res["adapter"] = model_id, adapter
        return res

    report: dict[str, Any] = {"eval_dataset": str(args.eval_dataset), "max_per_task": args.max_per_task,
                              "max_new_tokens": args.max_new_tokens, "temperature": args.temperature}
    base = run(args.baseline_model, None) if args.baseline_model else None
    if base:
        report["baseline"] = base
    tuned = run(args.model_name_or_path, args.adapter_path)
    report["target"] = tuned
    print_table(base, tuned)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.output_json}")
    return report


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_FONT_CACHE: dict[tuple[int, bool], ImageFont.ImageFont] = {}


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    cands = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]
    f = None
    for c in cands:
        try:
            f = ImageFont.truetype(c, size)
            break
        except Exception:
            continue
    _FONT_CACHE[key] = f or ImageFont.load_default()
    return _FONT_CACHE[key]


def parse_items(text: str) -> tuple[list[Any] | None, str]:
    """Tolerant JSON-list parse. Returns (items | None, status) with status in ok|fenced|invalid."""
    s = (text or "").strip()
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return v, "ok"
        if isinstance(v, dict):
            return [v], "ok"
    except json.JSONDecodeError:
        pass
    m = _FENCE_RE.search(s)
    cand = m.group(1).strip() if m else None
    if cand is None:
        l, r = s.find("["), s.rfind("]")
        cand = s[l: r + 1] if l != -1 and r > l else None
    if cand:
        try:
            v = json.loads(cand)
            if isinstance(v, list):
                return v, "fenced"
        except json.JSONDecodeError:
            pass
    return None, "invalid"


def _px(pt: Any, w: int, h: int) -> tuple[float, float] | None:
    try:
        return float(pt[1]) * w / 1000.0, float(pt[0]) * h / 1000.0
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def _pill(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, bg: tuple[int, int, int], fg=(255, 255, 255), size=20):
    f = _font(size, True)
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    x, y = xy
    draw.rounded_rectangle([x, y, x + (r - l) + 22, y + (b - t) + 14], radius=10, fill=bg)
    draw.text((x + 11 - l, y + 7 - t), text, font=f, fill=fg)
    return (r - l) + 22, (b - t) + 14


def draw_overlay(img: Image.Image, items: list[Any] | None, size: int) -> tuple[Image.Image, list[str]]:
    """Draw polygons / boxes / gaze rays. Returns annotated image + banner lines (hazard reasons etc.)."""
    img = img.convert("RGB").resize((size, size), Image.LANCZOS)
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    lines: list[str] = []
    w = h = size
    rays = []
    for k, it in enumerate(items or []):
        if not isinstance(it, dict):
            continue
        col = PALETTE[k % len(PALETTE)]
        poly = it.get("polygon")
        if isinstance(poly, list) and len(poly) >= 3:
            pts = [_px(p, w, h) for p in poly]
            if all(p is not None for p in pts):
                od.polygon(pts, fill=(*col, 95), outline=(*col, 255))
                od.line(pts + [pts[0]], fill=(*col, 255), width=3)
        box = it.get("box_2d")
        if isinstance(box, list) and len(box) == 4:
            a, b = _px([box[0], box[1]], w, h), _px([box[2], box[3]], w, h)
            if a and b:
                od.rectangle([a, b], outline=(*col, 255), width=2)
        ray = it.get("gaze_ray")
        if isinstance(ray, list) and len(ray) == 2:
            a, b = _px(ray[0], w, h), _px(ray[1], w, h)
            if a and b:
                rays.append((a, b, col))
        tag = str(it.get("hazard_type") or it.get("label") or "").strip()
        reason = str(it.get("reason") or "").strip()
        if isinstance(ray, list) and tag and not reason:
            lines.append(f"Gaze ray -> looking at: {tag}")
        elif tag or reason:
            lines.append((f"[{tag.upper()}] " if it.get("hazard_type") else f"{tag}: ") + reason if reason else f"{tag}")
    img = Image.alpha_composite(base, overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    for (a, b, col) in rays:
        d.line([a, b], fill=(255, 255, 255), width=8)
        d.line([a, b], fill=(255, 40, 40), width=4)
        import math
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        hd = [b, (b[0] - 22 * math.cos(ang - 0.4), b[1] - 22 * math.sin(ang - 0.4)), (b[0] - 22 * math.cos(ang + 0.4), b[1] - 22 * math.sin(ang + 0.4))]
        d.polygon(hd, fill=(255, 40, 40), outline=(255, 255, 255))
        d.ellipse([a[0] - 8, a[1] - 8, a[0] + 8, a[1] + 8], fill=(255, 220, 0), outline=(0, 0, 0), width=2)
    for k, it in enumerate(items or []):
        if isinstance(it, dict) and isinstance(it.get("box_2d"), list) and len(it["box_2d"]) == 4 and it.get("label"):
            a = _px([it["box_2d"][0], it["box_2d"][1]], w, h)
            if a:
                col = PALETTE[k % len(PALETTE)]
                f = _font(15, True)
                txt = str(it["label"])[:28]
                l, t, r, b = d.textbbox((0, 0), txt, font=f)
                y0 = max(0, a[1] - (b - t) - 8)
                d.rectangle([a[0], y0, a[0] + (r - l) + 8, y0 + (b - t) + 6], fill=col)
                d.text((a[0] + 4 - l, y0 + 3 - t), txt, font=f, fill=(255, 255, 255))
    return img, lines


def _status_badge(role: str, items: list[Any] | None, parse_status: str, gt_items: list[Any], reward: float | None) -> tuple[str, tuple[int, int, int]] | None:
    if role == "gt":
        return None
    if items is None:
        return "INVALID JSON", (192, 57, 43)
    if len(gt_items) == 0:
        return ("CORRECT: [] (SAFE)", (39, 174, 96)) if len(items) == 0 else ("FALSE POSITIVE", (192, 57, 43))
    if len(items) == 0:
        return "MISS (returned [])", (192, 57, 43)
    if reward is not None and reward < 0.30:
        return "MISS", (192, 57, 43)
    if reward is not None and reward >= 0.80:
        return "HIT", (39, 174, 96)
    return "PARTIAL", (230, 126, 34)


def render_comparison(
    image_path: Path,
    prompt: str,
    task: str,
    gt_json: str,
    base_pred: str | None,
    tuned_pred: str,
    base_reward: float | None,
    tuned_reward: float | None,
    out_path: Path,
    panel: int = 640,
) -> Path:
    img = Image.open(image_path).convert("RGB")
    gt_items = json.loads(gt_json) if isinstance(json.loads(gt_json), list) else [json.loads(gt_json)]
    panels = [
        ("1. Ground Truth", "gt", gt_items, "ok", None, (44, 62, 80)),
        ("2. Base Gemma 4", "base", *parse_items(base_pred or "")[:1], parse_items(base_pred or "")[1], base_reward, (127, 140, 141)),
        ("3. Super-Vision v2", "tuned", *parse_items(tuned_pred)[:1], parse_items(tuned_pred)[1], tuned_reward, (41, 128, 185)),
    ]
    pad, head, foot, top = 14, 58, 150, 74
    W = 3 * panel + 4 * pad
    H = top + head + panel + foot + pad
    canvas = Image.new("RGB", (W, H), (24, 28, 34))
    d = ImageDraw.Draw(canvas)
    d.text((pad, 12), f"{TASK_TITLES.get(task, task)}", font=_font(26, True), fill=(255, 255, 255))
    for i, ln in enumerate(textwrap.wrap("Prompt: " + prompt, width=190)[:1]):
        d.text((pad, 46 + i * 20), ln, font=_font(15), fill=(180, 190, 200))
    for k, (title, role, items, status, reward, hcol) in enumerate(panels):
        x0 = pad + k * (panel + pad)
        d.rectangle([x0, top, x0 + panel, top + head], fill=hcol)
        d.text((x0 + 14, top + 13), title, font=_font(28, True), fill=(255, 255, 255))
        if reward is not None:
            rt = f"reward {reward:.2f}"
            d.text((x0 + panel - 14 - d.textlength(rt, font=_font(22, True)), top + 17), rt, font=_font(22, True), fill=(255, 255, 255))
        ann, lines = draw_overlay(img, items, panel)
        canvas.paste(ann, (x0, top + head))
        badge = _status_badge(role, items, status, gt_items, reward)
        if badge:
            _pill(d, (x0 + 12, top + head + 12), badge[0], badge[1], size=24)
        elif role == "gt":
            _pill(d, (x0 + 12, top + head + 12), "VERIFIED GT" if gt_items else "GT: [] (SAFE)", (39, 174, 96), size=20)
        if status == "fenced":
            _pill(d, (x0 + panel - 170, top + head + 12), "MARKDOWN FENCE", (230, 126, 34), size=15)
        # footer banner with reasons / raw output
        fy = top + head + panel
        d.rectangle([x0, fy, x0 + panel, fy + foot], fill=(38, 44, 52))
        if role == "base" and items is None:
            text = "Raw output: " + (base_pred or "").replace("\n", " ")[:260]
            colr = (255, 150, 140)
        elif lines:
            text = "  |  ".join(lines)
            colr = (255, 226, 140)
        elif not items:
            text = "No hazards / instances: []"
            colr = (170, 220, 170)
        else:
            text = f"{len(items)} instance(s)"
            colr = (200, 210, 220)
        for j, ln in enumerate(textwrap.wrap(text, width=52)[:6]):
            d.text((x0 + 12, fy + 10 + j * 22), ln, font=_font(17), fill=colr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def pick_best(report: dict[str, Any], task: str) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    tuned = [e for e in report["target"]["per_example"] if e["task"] == task]
    if not tuned:
        return None
    base_by_id = {e["id"]: e for e in report.get("baseline", {}).get("per_example", [])}

    def key(e):
        b = base_by_id.get(e["id"])
        gt_pos = json.loads(e["ground_truth_json"]) != []
        return (e["reward"] - (b["reward"] if b else 0.0) + (0.05 if gt_pos else 0.0), e["reward"])

    best = max(tuned, key=key)
    return best, base_by_id.get(best["id"])


def resolve_image(path: str, roots: list[Path]) -> Path:
    p = Path(path)
    if p.exists():
        return p
    for r in roots:
        for cand in (r / p.name, r / "/".join(p.parts[-3:])):
            if cand.exists():
                return cand
    raise FileNotFoundError(path)


def render_all(report: dict[str, Any], out_dirs: list[Path], images_roots: list[Path]) -> list[Path]:
    outs = []
    for n, task in enumerate(REASONING_TASKS, 1):
        picked = pick_best(report, task)
        if not picked:
            print(f"[render] no examples for {task}")
            continue
        tuned, base = picked
        img = resolve_image(tuned["images"][0], images_roots)
        for od in out_dirs:
            p = render_comparison(
                img, tuned["prompt"], task, tuned["ground_truth_json"],
                base["prediction"] if base else None, tuned["prediction"],
                base["reward"] if base else None, tuned["reward"],
                od / f"{n}_{task}_comparison.png",
            )
            outs.append(p)
        print(f"[render] {task}: {tuned['id']} base={base['reward'] if base else None} tuned={tuned['reward']}")
    return outs


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _self_test() -> None:
    import random

    from scripts.segmentation import polygon_seg_reward as psr
    from scripts.vision.reasoning import causal_hazard, gaze_intent

    def scorer(task: str, pred: str, gt: str) -> dict[str, float]:
        if task == "gaze_intent":
            return gaze_intent.score_completion(pred, gt)
        if task == "causal_hazard":
            return causal_hazard.score_completion(pred, gt)
        return psr.score_completion(pred, gt)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rows = gaze_intent.generate_split(tmp, 3, 1, "val") + causal_hazard.generate_split(tmp, 4, 1, "val")
        for t in ("counterfactual_physics", "meaningful_absence", "sql_over_pixels"):
            p = tmp / f"{t}.png"
            Image.new("RGB", (512, 512), (200, 210, 220)).save(p)
            gt = json.dumps([{"label": "crate", "box_2d": [200, 200, 500, 500], "polygon": [[200, 200], [200, 500], [500, 500], [500, 200]], "reason": "supports the stack"}])
            rows.append({"id": f"{t}_0", "task": t, "split": "val", "images": [str(p)],
                         "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": gt}],
                         "ground_truth_json": gt, "meta_json": "{}"})
        jl = tmp / "val.jsonl"
        jl.write_text("\n".join(json.dumps(r) for r in rows))
        ex = load_examples(jl, max_per_task=8)
        assert len(ex) == len(rows)
        rng = random.Random(0)
        base_preds, tuned_preds = [], []
        for e in ex:
            gt = json.loads(e["ground_truth_json"])
            tuned_preds.append(e["ground_truth_json"])
            if e["task"] == "causal_hazard" and gt == []:
                base_preds.append('[{"hazard_type":"fire","reason":"imagined","box_2d":[0,0,500,500],"polygon":[[0,0],[0,500],[500,500],[500,0]]}]')
            elif rng.random() < 0.5:
                base_preds.append("The image shows a scene with several objects.")
            else:
                base_preds.append("```json\n[]\n```")
        base = aggregate(ex, base_preds, scorer)
        tuned = aggregate(ex, tuned_preds, scorer)
        assert tuned["summary"]["macro_reward"] > 0.99 and base["summary"]["macro_reward"] < 0.5, (base["summary"], tuned["summary"])
        assert tuned["per_task"]["causal_hazard"]["negative_accuracy"] == 1.0
        assert base["per_task"]["causal_hazard"]["false_positive_rate"] == 1.0
        print_table(base, tuned)
        report = {"baseline": base, "target": tuned}
        outs = render_all(report, [tmp / "renders"], [tmp])
        assert len(outs) == 5, outs
        for p in outs:
            im = Image.open(p)
            assert im.size[0] > 1800 and p.stat().st_size > 20_000, (p, im.size)
        # also render a safe-scene (GT []) example with a false-positive Base to exercise badges
        safe = next(e for e in tuned["per_example"] if e["task"] == "causal_hazard" and e["ground_truth_json"] == "[]")
        sb = next(e for e in base["per_example"] if e["id"] == safe["id"])
        render_comparison(Path(safe["images"][0]), safe["prompt"], "causal_hazard", "[]", sb["prediction"], "[]", sb["reward"], 1.0, tmp / "safe.png")
        assert (tmp / "safe.png").exists()
        assert parse_items("nope")[1] == "invalid" and parse_items("```json\n[]\n```")[1] == "fenced"
        print("[eval_and_render_reasoning] self-test PASSED (5 comparison PNGs rendered offline)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["eval", "render", "both"], default="both")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--eval-dataset", type=str, default="/mnt/halo/data/reasoning_vision/val.jsonl")
    ap.add_argument("--baseline-model", type=str, default="google/gemma-4-E4B-it")
    ap.add_argument("--model-name-or-path", type=str, default=None, help="Tuned base model path or HF id")
    ap.add_argument("--adapter-path", type=str, default=None)
    ap.add_argument("--images-root", type=Path, default=None)
    ap.add_argument("--max-per-task", type=int, default=8)
    ap.add_argument("--tasks", type=str, nargs="*", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-json", type=Path, default=Path("/mnt/halo/evals/eval_reasoning_base_vs_tuned.json"))
    ap.add_argument("--report-json", type=Path, default=None, help="For --mode render: existing eval JSON (defaults to --output-json)")
    ap.add_argument("--render-dir", type=Path, nargs="*", default=[Path("data/smoke_inspect/reasoning_comparisons")])
    ap.add_argument("--render-images-root", type=Path, nargs="*", default=[])
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    report = None
    if args.mode in ("eval", "both"):
        if not args.model_name_or_path:
            ap.error("--model-name-or-path is required for eval")
        report = run_inference_eval(args)
    if args.mode in ("render", "both"):
        if report is None:
            report = json.loads(Path(args.report_json or args.output_json).read_text())
        roots = list(args.render_images_root) + ([args.images_root] if args.images_root else [])
        outs = render_all(report, list(args.render_dir), roots)
        print("Rendered:\n" + "\n".join(f"  {p}" for p in outs))


if __name__ == "__main__":
    main()
