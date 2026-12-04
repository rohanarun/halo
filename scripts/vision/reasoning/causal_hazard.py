#!/usr/bin/env python3
"""
Causal Hazard & "About to Go Wrong" Localization for Gemma 4 token-native [0, 1000] JSON post-training.

Prompt: "Segment anything creating a spill, fall, electrical, fire, or cut hazard. If the scene is safe, return []."
Target: [{"hazard_type", "reason", "box_2d": [ymin, xmin, ymax, xmax], "polygon": [[y, x], ...]}]  or  []

Matched hazardous / SAFE counterexample scenes use the SAME object classes with only the physical relation changed:
  spill      mug overhanging the table edge          vs  mug centred on the table
  electrical power cord lying in a water puddle      vs  same cord, puddle clear of it
  cut        knife half over the table edge          vs  knife centred on the board
  fire       lit candle beside a curtain             vs  same candle, curtain far away
  fall       box teetering over a shelf edge         vs  box flush on the shelf
Examples come in matched pairs (2k hazardous, 2k+1 safe, same layout seed), so exactly 50% are `[]`.

Verifier reward in [0, 1]:
  safe scene  -> 1.0 iff the answer is exactly [] (any hallucinated hazard = 0.0, i.e. false positive)
  hazard      -> 0.10 format + 0.55 Hungarian mask IoU + 0.20 hazard_type + 0.15 count
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.segmentation import polygon_seg_reward as psr  # noqa: E402

TASK_NAME = "causal_hazard"
HAZARD_TYPES = ("spill", "fall", "electrical", "fire", "cut")
SCENARIOS = ("mug_edge", "cord_water", "knife_edge", "candle_curtain", "box_shelf")

SYSTEM_PROMPT = (
    "You are a precise physical-safety reasoning assistant. Look for anything that is about to go wrong: a "
    "spill, fall, electrical, fire, or cut hazard. Return ONLY a JSON list of hazards: "
    "[{\"hazard_type\": \"spill\"|\"fall\"|\"electrical\"|\"fire\"|\"cut\", \"reason\": str, \"box_2d\": "
    "[ymin, xmin, ymax, xmax], \"polygon\": [[y, x], ...]}] with integer coordinates normalized to [0, 1000]. "
    "The polygon must cover the object (or contact region) creating the hazard. If the scene is safe, return []."
)
USER_PROMPT = "Segment anything creating a spill, fall, electrical, fire, or cut hazard. If the scene is safe, return []."

IMG = 768
SS = 2
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class _Canvas:
    """Supersampled PIL canvas working in 768-px coordinates."""

    def __init__(self, bg: tuple[int, int, int]):
        self.img = Image.new("RGB", (IMG * SS, IMG * SS), bg)
        self.d = ImageDraw.Draw(self.img)

    @staticmethod
    def _s(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * SS, y * SS) for x, y in pts]

    def poly(self, pts, fill, outline=None):
        self.d.polygon(self._s(pts), fill=fill, outline=outline)

    def rect(self, x0, y0, x1, y1, fill, outline=None):
        self.d.rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], fill=fill, outline=outline)

    def ell(self, x0, y0, x1, y1, fill, outline=None):
        self.d.ellipse([x0 * SS, y0 * SS, x1 * SS, y1 * SS], fill=fill, outline=outline)

    def line(self, pts, fill, width):
        self.d.line(self._s(pts), fill=fill, width=int(width * SS), joint="curve")

    def done(self) -> Image.Image:
        return self.img.resize((IMG, IMG), Image.LANCZOS)


def _dark(c, f=0.65):
    return tuple(int(v * f) for v in c)


def _light(c, a=45):
    return tuple(min(255, v + a) for v in c)


def _ellipse_pts(cx, cy, rx, ry, n=24, rot=0.0):
    out = []
    for a in np.linspace(0, 2 * math.pi, n, endpoint=False):
        x, y = rx * math.cos(a), ry * math.sin(a)
        out.append((cx + x * math.cos(rot) - y * math.sin(rot), cy + x * math.sin(rot) + y * math.cos(rot)))
    return out


def _hull(pts):
    h = cv2.convexHull(np.array(pts, dtype=np.float32)).reshape(-1, 2)
    return [(float(x), float(y)) for x, y in h]


def _rot(pts, pivot, deg):
    a = math.radians(deg)
    px, py = pivot
    return [(px + (x - px) * math.cos(a) - (y - py) * math.sin(a), py + (x - px) * math.sin(a) + (y - py) * math.cos(a)) for x, y in pts]


def _draw_room(cv: _Canvas, rng: random.Random, ty: float):
    wall = rng.choice([(226, 218, 204), (204, 218, 226), (216, 226, 208), (230, 210, 208), (214, 210, 230)])
    cv.rect(0, 0, IMG, IMG, wall)
    floor = _dark(wall, 0.55)
    cv.rect(0, ty + 150, IMG, IMG, floor)
    cv.rect(0, ty + 140, IMG, ty + 150, _dark(wall, 0.8))
    # wall picture frame (clutter)
    fx, fy = rng.uniform(60, 250), rng.uniform(50, 120)
    cv.rect(fx, fy, fx + 110, fy + 80, (90, 70, 50))
    cv.rect(fx + 8, fy + 8, fx + 102, fy + 72, _light(wall, -30) if rng.random() < 0.5 else (150, 180, 200))
    return wall


def _draw_table(cv: _Canvas, x0: float, x1: float, ty: float, wood=(150, 100, 60)):
    cv.rect(x0, ty, x1, ty + 26, wood, _dark(wood))
    cv.rect(x0, ty, x1, ty + 7, _light(wood, 25))
    cv.rect(x0 + 18, ty + 26, x1 - 18, ty + 44, _dark(wood, 0.85))
    for lx in (x0 + 24, x1 - 24 - 20):
        cv.rect(lx, ty + 44, lx + 20, ty + 160, _dark(wood, 0.8), _dark(wood, 0.6))


def _plant(cv: _Canvas, x: float, ty: float, rng: random.Random):
    cv.poly([(x - 22, ty - 40), (x + 22, ty - 40), (x + 16, ty), (x - 16, ty)], (170, 90, 60), (110, 55, 35))
    for a in (-35, -12, 12, 35):
        cv.poly(_rot([(x, ty - 40), (x - 9, ty - 85), (x + 9, ty - 85)], (x, ty - 40), a), (50, 140, 70), (30, 90, 45))


def _book(cv: _Canvas, x: float, ty: float, rng: random.Random):
    col = rng.choice([(60, 90, 170), (170, 60, 60), (70, 140, 90)])
    cv.rect(x, ty - 18, x + 80, ty, col, _dark(col))
    cv.rect(x + 4, ty - 14, x + 76, ty - 10, (240, 240, 230))


# ---- scenarios: each returns (hazard_polygon_px, hazard_type, reason) ----------------------------------------------


def _scene_mug(cv, rng, hazard, ty, sx0, sx1):
    _draw_table(cv, sx0, sx1, ty)
    _book(cv, sx0 + 30, ty, rng)
    col = rng.choice([(200, 50, 50), (50, 110, 200), (240, 240, 235), (60, 160, 100)])
    w, h = 72, 84
    cx = (sx1 + rng.uniform(-8, 6)) if hazard else rng.uniform(sx0 + 190, sx1 - 130)
    cv.rect(cx - w / 2, ty - h, cx + w / 2, ty, col, _dark(col))
    cv.ell(cx - w / 2, ty - h - 8, cx + w / 2, ty - h + 8, (90, 55, 30), _dark(col))
    cv.d.arc([(cx + w / 2 - 12) * SS, (ty - h + 12) * SS, (cx + w / 2 + 36) * SS, (ty - 14) * SS], 270, 90, fill=_dark(col), width=9 * SS)
    # steam hint
    poly = _hull([(cx - w / 2, ty - h - 8), (cx + w / 2, ty - h - 8), (cx + w / 2, ty), (cx - w / 2, ty), (cx + w / 2 + 38, ty - h * 0.5)])
    return poly, "spill", "The mug of hot drink sits with its centre of mass past the table edge, so it will tip off and spill."


def _scene_cord(cv, rng, hazard, ty, sx0, sx1):
    sx0, sx1 = 40, IMG - 40
    _draw_table(cv, sx0, sx1, ty, wood=(120, 120, 128))  # kitchen counter
    sockx = rng.uniform(120, 190)
    soc_y = ty - 150
    cv.rect(sockx - 22, soc_y - 28, sockx + 22, soc_y + 28, (245, 245, 240), (140, 140, 140))
    for dy in (-9, 9):
        cv.rect(sockx - 6, soc_y + dy - 3, sockx + 6, soc_y + dy + 3, (60, 60, 60))
    tx0 = rng.uniform(430, 520)
    tcol = rng.choice([(190, 190, 195), (210, 80, 60), (60, 60, 70)])
    cv.rect(tx0, ty - 70, tx0 + 120, ty, tcol, _dark(tcol))
    cv.rect(tx0 + 14, ty - 76, tx0 + 106, ty - 70, _dark(tcol, 0.8))
    cv.rect(tx0 + 20, ty - 46, tx0 + 100, ty - 34, _dark(tcol, 0.5))
    # cord: toaster -> along counter surface -> up the wall to the socket
    surf_y = ty - 7
    cord = [(tx0, ty - 24), (tx0 - 20, surf_y), (sockx + 120, surf_y), (sockx + 40, surf_y - 20), (sockx, surf_y - 40), (sockx, soc_y + 28)]
    # puddle position: on top of the cord (hazard) or clear of it on the far side of the toaster (safe)
    if hazard:
        pcx = rng.uniform(sockx + 170, tx0 - 150)
    else:
        pcx = min(IMG - 150, tx0 + 120 + rng.uniform(80, 130))
    prx, pry = rng.uniform(80, 100), 17
    puddle = _ellipse_pts(pcx, ty - 5, prx, pry, n=28)
    cv.poly(puddle, (120, 175, 225), (80, 130, 190))
    cv.poly(_ellipse_pts(pcx - prx * 0.3, ty - 7, prx * 0.35, pry * 0.3), (205, 230, 250))
    cv.line(cord, (30, 30, 35), 7)
    _plant(cv, sx1 - 70, ty, rng) if pcx < sx1 - 160 and tx0 + 180 < sx1 - 100 else None
    poly = _ellipse_pts(pcx, ty - 5, prx * 1.12, pry * 1.6, n=28)
    return poly, "electrical", "The powered appliance cord lies in standing water, creating an electric shock hazard."


def _scene_knife(cv, rng, hazard, ty, sx0, sx1):
    _draw_table(cv, sx0, sx1, ty)
    cv.rect(sx0 + 40, ty - 8, sx0 + 230, ty, (190, 150, 95), (140, 105, 60))  # cutting board
    cv.ell(sx0 + 90, ty - 40, sx0 + 140, ty - 4, (210, 50, 40), (140, 30, 25))  # tomato
    _book(cv, sx0 + 250, ty, rng) if (sx1 - sx0) > 520 else None
    hl, bl = 105, 120  # handle / blade length
    cx = (sx1 - 30 + rng.uniform(-8, 8)) if hazard else rng.uniform(sx0 + 120, sx0 + 150)
    flip = 1
    x_h0, x_h1 = cx - (hl + bl) / 2, cx - (hl + bl) / 2 + hl
    x_b1 = x_h1 + bl
    ky = ty - 12
    cv.rect(x_h0, ky - 10, x_h1, ky + 8, (45, 35, 30), (20, 15, 12))
    blade = [(x_h1, ky - 10), (x_b1 - 14, ky - 10), (x_b1, ky + 8), (x_h1, ky + 8)]
    cv.poly(blade, (205, 210, 218), (110, 115, 125))
    cv.line([(x_h1 + 6, ky + 5), (x_b1 - 6, ky + 5)], (245, 248, 250), 2)
    poly = [(x_h0, ky - 10), (x_b1 - 14, ky - 10), (x_b1, ky + 8), (x_h0, ky + 8)]
    return poly, "cut", "The sharp knife is half off the table edge with its blade exposed; it can fall or be grabbed and cut someone."


def _scene_candle(cv, rng, hazard, ty, sx0, sx1):
    sx0, sx1 = 40, IMG - 40
    cx = rng.uniform(190, 330)
    cur_x = (cx + rng.uniform(34, 48)) if hazard else (cx + rng.uniform(250, 300))
    ccol = rng.choice([(190, 40, 60), (60, 90, 160), (210, 190, 120)])
    # curtain with folds, hanging down to the table
    cv.rect(cur_x, 30, IMG, ty + 4, ccol)
    for k in range(int(cur_x), IMG, 26):
        cv.line([(k, 30), (k + 6, ty + 4)], _dark(ccol, 0.82), 6)
        cv.line([(k + 13, 30), (k + 19, ty + 4)], _light(ccol, 22), 4)
    cv.rect(cur_x - 10, 22, IMG, 34, (80, 60, 40))
    _draw_table(cv, sx0, sx1, ty)
    # candle drawn in front
    wx0, wx1 = cx - 20, cx + 20
    cv.rect(wx0, ty - 118, wx1, ty, (245, 238, 215), (190, 180, 150))
    cv.line([(cx, ty - 118), (cx, ty - 130)], (40, 30, 25), 3)
    flame = [(cx, ty - 172), (cx + 15, ty - 146), (cx + 9, ty - 126), (cx - 9, ty - 126), (cx - 15, ty - 146)]
    cv.poly(flame, (255, 150, 30), (230, 100, 20))
    cv.poly([(cx, ty - 158), (cx + 7, ty - 142), (cx + 4, ty - 130), (cx - 4, ty - 130), (cx - 7, ty - 142)], (255, 235, 120))
    _plant(cv, sx0 + 40, ty, rng) if cx > 260 else None
    # hazard region: flame + the part of the curtain right next to it
    pts = list(flame) + [(cur_x, ty - 190), (cur_x + 46, ty - 190), (cur_x + 46, ty - 100), (cur_x, ty - 100)]
    return _hull(pts), "fire", "The lit candle flame is right next to the curtain fabric, which can catch fire."


def _scene_box(cv, rng, hazard, ty, sx0, sx1):
    sx0, sx1 = 60, rng.uniform(470, 580)
    # shelf board with brackets
    cv.rect(sx0, ty, sx1, ty + 18, (110, 80, 55), (70, 50, 35))
    for bx in (sx0 + 30, sx1 - 60):
        cv.poly([(bx, ty + 18), (bx + 24, ty + 18), (bx, ty + 80)], (80, 80, 88))
    col = (190, 145, 90)
    # small stable box + jar clutter on left
    cv.rect(sx0 + 25, ty - 52, sx0 + 95, ty, (175, 130, 80), _dark(col))
    cv.rect(sx0 + 115, ty - 60, sx0 + 155, ty, (120, 170, 200), (70, 110, 140))
    w, h = 130, 100
    if hazard:
        pivot = (sx1, ty)
        base = [(sx1 - 0.40 * w, ty), (sx1 + 0.60 * w, ty), (sx1 + 0.60 * w, ty - h), (sx1 - 0.40 * w, ty - h)]
        box = _rot(base, pivot, rng.uniform(11, 16))
    else:
        bx1 = sx1 - rng.uniform(25, 45)
        box = [(bx1 - w, ty - h), (bx1, ty - h), (bx1, ty), (bx1 - w, ty)]
    cv.poly(box, col, _dark(col))
    # packing tape + label
    c0, c1 = box[0], box[1]
    mid_a = ((c0[0] + c1[0]) / 2, (c0[1] + c1[1]) / 2)
    mid_b = ((box[3][0] + box[2][0]) / 2, (box[3][1] + box[2][1]) / 2)
    cv.line([mid_a, mid_b], (225, 200, 150), 14)
    return box, "fall", "The heavy box is tilted with most of its weight past the shelf edge, so it is about to fall off."


_SCENE_FUNCS = {
    "mug_edge": _scene_mug,
    "cord_water": _scene_cord,
    "knife_edge": _scene_knife,
    "candle_curtain": _scene_candle,
    "box_shelf": _scene_box,
}


def _to_json_pt(x: float, y: float) -> list[int]:
    return [int(max(0, min(1000, round(y * 1000.0 / IMG)))), int(max(0, min(1000, round(x * 1000.0 / IMG))))]


def render_scene(scenario: str, hazard: bool, layout_seed: int) -> dict[str, Any]:
    """Render a hazardous (hazard=True) or SAFE counterpart of one scenario with identical layout seed."""
    rng = random.Random(layout_seed)
    ty = rng.uniform(430, 500)
    sx0 = rng.uniform(40, 110)
    sx1 = rng.uniform(500, 600)
    flip = rng.random() < 0.5
    cv = _Canvas((255, 255, 255))
    _draw_room(cv, rng, ty)
    # layout randomness is drawn first, so pair members share the room; scene rng is re-seeded identically too
    srng = random.Random(layout_seed * 31 + 7)
    poly, htype, reason = _SCENE_FUNCS[scenario](cv, srng, hazard, ty, sx0, sx1)
    img = cv.done()
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        poly = [(IMG - x, y) for x, y in poly]
    if hazard:
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        gt = [
            {
                "hazard_type": htype,
                "reason": reason,
                "box_2d": [*_to_json_pt(min(xs), min(ys)), *_to_json_pt(max(xs), max(ys))],
                "polygon": [_to_json_pt(x, y) for x, y in poly],
            }
        ]
    else:
        gt = []
    meta = {"scenario": scenario, "hazard": hazard, "layout_seed": layout_seed, "flipped": flip, "width": IMG, "height": IMG}
    return {"image": img, "gt": gt, "meta": meta}


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------


def format_sft_example(image_path: str, gt: list[dict[str, Any]], example_id: str, split: str, meta: dict[str, Any]) -> dict[str, Any]:
    gt_json = json.dumps(gt, separators=(",", ":"))
    return {
        "id": example_id,
        "task": TASK_NAME,
        "split": split,
        "images": [str(image_path)],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT},
            {"role": "assistant", "content": gt_json},
        ],
        "ground_truth_json": gt_json,
        "meta_json": json.dumps(meta, separators=(",", ":"), sort_keys=True),
    }


def generate_split(
    output_images_dir: str | Path,
    num_examples: int,
    seed: int,
    split_name: str,
    sam3_jsonl: str | Path | None = None,  # unused: scenes are fully rendered
) -> list[dict[str, Any]]:
    """Matched pairs: example 2k is hazardous, 2k+1 its SAFE counterpart (same layout seed). Scenarios cycle."""
    out_dir = Path(output_images_dir) / TASK_NAME / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(num_examples):
        pair = i // 2
        hazard = i % 2 == 0
        scenario = SCENARIOS[pair % len(SCENARIOS)]
        sc = render_scene(scenario, hazard, seed * 100003 + pair)
        path = out_dir / f"{TASK_NAME}_{split_name}_{i:04d}.png"
        sc["image"].save(path)
        rows.append(format_sft_example(str(path), sc["gt"], f"{TASK_NAME}_{split_name}_{seed}_{i:04d}", split_name, sc["meta"]))
    return rows


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


def _parse_list(text: str) -> tuple[list[Any] | None, bool]:
    s = text.strip()
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return v, True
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
                return v, False
        except json.JSONDecodeError:
            pass
    return None, False


def _valid_polygon(poly: Any) -> list[list[float]] | None:
    if not isinstance(poly, list) or not (3 <= len(poly) <= 64):
        return None
    out = []
    for p in poly:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            return None
        try:
            y, x = float(p[0]), float(p[1])
        except (TypeError, ValueError):
            return None
        if isinstance(p[0], bool) or isinstance(p[1], bool) or not (0 <= y <= 1000 and 0 <= x <= 1000):
            return None
        out.append([y, x])
    return out


def _hungarian_pairs(pred_polys, gt_polys, grid=256):
    pm = [psr.rasterize_polygon_grid(p, grid) for p in pred_polys]
    gm = [psr.rasterize_polygon_grid(g, grid) for g in gt_polys]
    iou = np.zeros((len(pm), len(gm)))
    for i, a in enumerate(pm):
        for j, b in enumerate(gm):
            u = np.logical_or(a, b).sum()
            iou[i, j] = np.logical_and(a, b).sum() / u if u else 0.0
    ri, ci = linear_sum_assignment(-iou)
    return iou, list(zip(ri.tolist(), ci.tolist()))


def score_completion(prediction: Any, ground_truth: Any) -> dict[str, float]:
    """Hazard verifier. GT `[]` (safe scene) rewards ONLY the exact empty list -> 0% false-positive policy."""
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    items, strict = _parse_list(psr._extract_completion_text(prediction))
    fmt_base = {"reward": 0.0, "r_format": 0.0, "r_iou": 0.0, "r_type": 0.0, "r_count": 0.0, "neg_correct": 0.0, "false_positive": 0.0, "is_negative": float(len(gt) == 0)}
    if items is None:
        return fmt_base
    if len(gt) == 0:
        if len(items) == 0:
            f = 1.0 if strict else 0.5
            return {**fmt_base, "reward": f, "r_format": f, "r_iou": 1.0, "r_type": 1.0, "r_count": 1.0, "neg_correct": 1.0}
        return {**fmt_base, "r_format": 1.0, "false_positive": 1.0}
    # positive scene
    preds = []
    for it in items:
        if not isinstance(it, dict):
            continue
        poly = _valid_polygon(it.get("polygon"))
        if poly is None:
            continue
        preds.append((poly, str(it.get("hazard_type", "")).strip().lower(), isinstance(it.get("reason"), str) and bool(it["reason"].strip())))
    if not preds:
        return {**fmt_base, "r_format": 0.0}
    fmt = 1.0 if strict else 0.5
    if len(preds) != len(items):
        fmt *= 0.5
    if not all(p[2] for p in preds):
        fmt *= 0.8
    iou, pairs = _hungarian_pairs([p[0] for p in preds], [g["polygon"] for g in gt])
    n = max(len(preds), len(gt))
    r_iou = sum(iou[i, j] for i, j in pairs) / n
    r_type = sum(1.0 for i, j in pairs if preds[i][1] == str(gt[j]["hazard_type"]).lower()) / n
    r_count = psr.compute_count_reward(len(preds), len(gt))
    reward = 0.10 * fmt + 0.55 * r_iou + 0.20 * r_type + 0.15 * r_count
    return {**fmt_base, "reward": float(min(1.0, reward)), "r_format": float(fmt), "r_iou": float(r_iou), "r_type": float(r_type), "r_count": float(r_count)}


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        rows = generate_split(td, 10, seed=5, split_name="train")
        assert len(rows) == 10
        n_safe = sum(1 for r in rows if r["ground_truth_json"] == "[]")
        assert n_safe == 5, n_safe
        scen = {json.loads(r["meta_json"])["scenario"] for r in rows}
        assert scen == set(SCENARIOS), scen
        for r in rows:
            assert Path(r["images"][0]).exists()
            assert all(isinstance(m["content"], str) and "<image>" not in m["content"] for m in r["messages"])
            assert score_completion(r["ground_truth_json"], r["ground_truth_json"])["reward"] > 0.999
        # matched pair: same layout seed -> hazardous and safe images differ, both valid
        a = np.array(Image.open(rows[0]["images"][0]))
        b = np.array(Image.open(rows[1]["images"][0]))
        assert a.shape == b.shape and np.abs(a.astype(int) - b.astype(int)).sum() > 0
        pos = next(r for r in rows if r["ground_truth_json"] != "[]")["ground_truth_json"]
        # hallucination on a safe scene = 0
        fp = score_completion(pos, "[]")
        assert fp["reward"] == 0.0 and fp["false_positive"] == 1.0, fp
        # empty answer on a hazardous scene = 0
        miss = score_completion("[]", pos)
        assert miss["reward"] == 0.0, miss
        assert score_completion("[]", "[]")["reward"] == 1.0
        assert score_completion("no hazards here", "[]")["reward"] == 0.0
        # right region, wrong type
        g = json.loads(pos)
        g[0]["hazard_type"] = "fire" if g[0]["hazard_type"] != "fire" else "cut"
        wt = score_completion(json.dumps(g), pos)
        assert 0.75 < wt["reward"] < 0.85, wt
        # wrong region, right type
        g = json.loads(pos)
        g[0]["polygon"] = [[0, 0], [0, 30], [30, 30], [30, 0]]
        wr = score_completion(json.dumps(g), pos)
        assert wr["r_iou"] == 0.0 and wr["reward"] < 0.5, wr
        # fenced JSON gets partial format credit; extra hallucinated instance is penalised
        fe = score_completion("```json\n" + pos + "\n```", pos)
        assert 0.9 < fe["reward"] < 1.0, fe
        two = json.loads(pos) * 2
        tw = score_completion(json.dumps(two), pos)
        assert tw["reward"] < 0.9, tw
        print(f"[{TASK_NAME}] self-test PASSED (fp={fp['reward']:.1f}, miss={miss['reward']:.1f}, wrong_type={wt['reward']:.3f}, wrong_region={wr['reward']:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Causal Hazard localization module")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preview", type=Path, default=None, help="Save a 5x2 hazardous/safe contact sheet")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.self_test:
        _run_self_test()
    elif args.preview:
        W = 300
        sheet = Image.new("RGB", (W * 5, W * 2), (255, 255, 255))
        for k, sc_name in enumerate(SCENARIOS):
            for row, hz in enumerate((True, False)):
                im = render_scene(sc_name, hz, args.seed + k)["image"].resize((W, W))
                sheet.paste(im, (k * W, row * W))
        sheet.save(args.preview)
        print(args.preview)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
