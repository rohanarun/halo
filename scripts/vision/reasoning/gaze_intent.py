#!/usr/bin/env python3
"""
Gaze, Attention & Intent Grounding for Gemma 4 token-native [0, 1000] JSON post-training.

Prompt: "Trace the gaze ray from the person's eyes and segment the exact object they are looking at."
Target: [{"gaze_ray": [[y0, x0], [y1, x1]], "label", "box_2d": [ymin, xmin, ymax, xmax], "polygon": [[y, x], ...]}]

Scenes are rendered procedurally (person with head / eyes / nose / pupils shifted toward the gaze
direction, optional reaching arm + hand, 3-5 labeled household objects, thin occluders), so the gaze ray and
the attended object polygon are exact. Ray origin = midpoint between the eyes, ray end = centre of the target.

Verifier reward in [0, 1] = 0.10 format + 0.25 ray angle + 0.20 ray endpoint + 0.45 target polygon IoU.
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

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.segmentation import polygon_seg_reward as psr  # noqa: E402

TASK_NAME = "gaze_intent"

SYSTEM_PROMPT = (
    "You are a precise gaze and intent grounding assistant. Find the person, trace the gaze ray from the "
    "midpoint of their eyes toward the object they are looking at, and segment that exact object. Return ONLY "
    "a JSON list with one object: [{\"gaze_ray\": [[y0, x0], [y1, x1]], \"label\": str, \"box_2d\": "
    "[ymin, xmin, ymax, xmax], \"polygon\": [[y, x], ...]}] with integer coordinates normalized to [0, 1000]. "
    "The ray starts between the eyes and ends at the centre of the attended object."
)

USER_PROMPT = "Trace the gaze ray from the person's eyes and segment the exact object they are looking at."

IMG = 768
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

# (label, colour) -> shape kind
_OBJECT_BANK = [
    ("red apple", (205, 40, 40), "circle"),
    ("blue book", (45, 90, 190), "rect"),
    ("yellow banana", (240, 205, 50), "crescent"),
    ("green bottle", (40, 150, 80), "bottle"),
    ("orange cup", (235, 130, 40), "cup"),
    ("purple box", (130, 70, 160), "rect"),
    ("white plate", (240, 240, 235), "circle"),
    ("pink vase", (230, 120, 170), "bottle"),
    ("teal lamp", (30, 160, 160), "cone"),
    ("black laptop", (40, 40, 45), "rect"),
    ("brown basket", (140, 90, 50), "cup"),
    ("gray clock", (130, 130, 140), "circle"),
]
_SKIN = [(235, 190, 160), (205, 150, 115), (160, 105, 75), (110, 70, 50), (245, 205, 175)]
_HAIR = [(30, 25, 20), (90, 60, 35), (170, 120, 60), (60, 60, 65), (200, 170, 110)]
_SHIRT = [(70, 110, 170), (170, 70, 70), (80, 140, 90), (210, 170, 60), (110, 90, 150)]


# ---------------------------------------------------------------------------
# Geometry helpers (pixel space uses (x, y); JSON space is [y, x] in [0, 1000])
# ---------------------------------------------------------------------------


def _to_json_pt(x: float, y: float) -> list[int]:
    return [int(max(0, min(1000, round(y * 1000.0 / IMG)))), int(max(0, min(1000, round(x * 1000.0 / IMG))))]


def _shape_polygon(kind: str, cx: float, cy: float, size: float, rng: random.Random) -> list[tuple[float, float]]:
    s = size
    if kind == "circle":
        return [(cx + s * math.cos(a), cy + s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28, endpoint=False)]
    if kind == "rect":
        w, h = s * rng.uniform(0.9, 1.4), s * rng.uniform(0.7, 1.1)
        return [(cx - w, cy - h), (cx + w, cy - h), (cx + w, cy + h), (cx - w, cy + h)]
    if kind == "cup":
        return [(cx - s * 0.9, cy - s), (cx + s * 0.9, cy - s), (cx + s * 0.6, cy + s), (cx - s * 0.6, cy + s)]
    if kind == "bottle":
        return [
            (cx - s * 0.3, cy - s * 1.3), (cx + s * 0.3, cy - s * 1.3), (cx + s * 0.3, cy - s * 0.6),
            (cx + s * 0.75, cy - s * 0.2), (cx + s * 0.75, cy + s * 1.2), (cx - s * 0.75, cy + s * 1.2),
            (cx - s * 0.75, cy - s * 0.2), (cx - s * 0.3, cy - s * 0.6),
        ]
    if kind == "cone":
        return [(cx - s * 0.25, cy - s * 1.2), (cx + s * 0.25, cy - s * 1.2), (cx + s * 0.9, cy + s), (cx - s * 0.9, cy + s)]
    # crescent / banana
    pts = []
    for a in np.linspace(math.pi * 0.1, math.pi * 0.9, 12):
        pts.append((cx + s * 1.5 * math.cos(a), cy + s * 1.1 * math.sin(a) - s * 0.2))
    for a in np.linspace(math.pi * 0.9, math.pi * 0.1, 12):
        pts.append((cx + s * 1.5 * math.cos(a), cy + s * 0.55 * math.sin(a) - s * 0.2))
    return pts


def _mask(poly: list[tuple[float, float]]) -> np.ndarray:
    m = np.zeros((IMG, IMG), dtype=np.uint8)
    cv2.fillPoly(m, [np.array(poly, dtype=np.int32)], 1)
    return m.astype(bool)


def _bbox(poly: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _centroid(poly: list[tuple[float, float]]) -> tuple[float, float]:
    m = _mask(poly)
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())


def _seg_min_dist_to_mask(p0: tuple[float, float], p1: tuple[float, float], mask: np.ndarray) -> float:
    dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    best = 1e9
    for t in np.linspace(0, 1, 60):
        x = int(round(p0[0] + (p1[0] - p0[0]) * t))
        y = int(round(p0[1] + (p1[1] - p0[1]) * t))
        if 0 <= x < IMG and 0 <= y < IMG:
            best = min(best, float(dist[y, x]))
    return best


def _angle_deg(v0: tuple[float, float], v1: tuple[float, float]) -> float:
    n0, n1 = math.hypot(*v0), math.hypot(*v1)
    if n0 < 1e-6 or n1 < 1e-6:
        return 180.0
    c = max(-1.0, min(1.0, (v0[0] * v1[0] + v0[1] * v1[1]) / (n0 * n1)))
    return math.degrees(math.acos(c))


# ---------------------------------------------------------------------------
# Scene rendering
# ---------------------------------------------------------------------------


def _draw_person(
    draw: ImageDraw.ImageDraw,
    head: tuple[float, float],
    r: float,
    gaze_dir: tuple[float, float],
    rng: random.Random,
    reaching_to: tuple[float, float] | None,
) -> tuple[float, float]:
    """Draw torso, head, hair, eyes (pupils toward gaze), nose. Returns eye midpoint (x, y) in pixels."""
    hx, hy = head
    skin, hair, shirt = rng.choice(_SKIN), rng.choice(_HAIR), rng.choice(_SHIRT)
    gx, gy = gaze_dir
    # torso
    draw.polygon(
        [(hx - r * 1.9, IMG * 0.0 + hy + r * 2.9), (hx - r * 1.5, hy + r * 1.3), (hx + r * 1.5, hy + r * 1.3), (hx + r * 1.9, hy + r * 2.9)],
        fill=shirt,
    )
    draw.rectangle([hx - r * 0.35, hy + r * 0.8, hx + r * 0.35, hy + r * 1.4], fill=skin)
    if reaching_to is not None:
        sx = hx + (r * 1.45 if reaching_to[0] > hx else -r * 1.45)
        sy = hy + r * 1.9
        draw.line([(sx, sy), reaching_to], fill=skin, width=int(r * 0.42))
        draw.ellipse([reaching_to[0] - r * 0.33, reaching_to[1] - r * 0.33, reaching_to[0] + r * 0.33, reaching_to[1] + r * 0.33], fill=skin)
        draw.line([(sx, sy), (sx + (reaching_to[0] - sx) * 0.45, sy + (reaching_to[1] - sy) * 0.45)], fill=shirt, width=int(r * 0.5))
    # head
    draw.ellipse([hx - r, hy - r * 1.15, hx + r, hy + r * 1.15], fill=skin)
    draw.pieslice([hx - r * 1.05, hy - r * 1.25, hx + r * 1.05, hy + r * 0.7], 180, 360, fill=hair)
    # facial features shift with head yaw/pitch (the "head orientation" cue)
    yaw, pitch = gx * 0.38 * r, gy * 0.22 * r
    ex = r * 0.40
    eye_y = hy - r * 0.08 + pitch
    eyes = [(hx + yaw - ex, eye_y), (hx + yaw + ex, eye_y)]
    for (ex0, ey0) in eyes:
        draw.ellipse([ex0 - r * 0.20, ey0 - r * 0.13, ex0 + r * 0.20, ey0 + r * 0.13], fill=(250, 250, 250), outline=(60, 40, 30))
        px, py = ex0 + gx * r * 0.09, ey0 + gy * r * 0.06
        draw.ellipse([px - r * 0.085, py - r * 0.085, px + r * 0.085, py + r * 0.085], fill=(25, 20, 20))
    nx, ny = hx + yaw * 1.5, hy + r * 0.28 + pitch * 1.4
    draw.polygon([(nx, ny - r * 0.28), (nx - r * 0.11, ny + r * 0.1), (nx + r * 0.11, ny + r * 0.1)], fill=tuple(max(0, c - 28) for c in skin))
    draw.arc([hx + yaw - r * 0.3, hy + r * 0.45 + pitch, hx + yaw + r * 0.3, hy + r * 0.75 + pitch], 20, 160, fill=(120, 50, 50), width=3)
    return ((eyes[0][0] + eyes[1][0]) / 2.0, eye_y)


def _try_build_scene(rng: random.Random) -> dict[str, Any] | None:
    n_obj = rng.randint(3, 5)
    bank = rng.sample(_OBJECT_BANK, n_obj)
    r = rng.uniform(52, 66)
    hx = rng.uniform(r * 2.2, IMG - r * 2.2)
    hy = rng.uniform(r * 1.5, IMG * 0.30)
    # place objects in the lower 55% of the frame away from head
    polys, masks = [], []
    for (_, _, kind) in bank:
        for _ in range(40):
            size = rng.uniform(34, 56)
            cx = rng.uniform(size * 1.8, IMG - size * 1.8)
            cy = rng.uniform(IMG * 0.50, IMG - size * 1.5)
            poly = _shape_polygon(kind, cx, cy, size, rng)
            m = _mask(poly)
            dm = cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
            if any((dm & o).any() for o in masks):
                continue
            x0, y0, x1, y1 = _bbox(poly)
            if x0 < 8 or y0 < 8 or x1 > IMG - 8 or y1 > IMG - 8:
                continue
            polys.append(poly)
            masks.append(m)
            break
        else:
            return None
    t = rng.randrange(n_obj)
    tx, ty = _centroid(polys[t])
    # provisional eye origin ~ head centre slightly above; refined after drawing
    d = (tx - hx, ty - hy)
    norm = math.hypot(*d)
    if norm < 220:
        return None
    gdir = (d[0] / norm, d[1] / norm)
    # distractors must not lie near the ray or in the same direction
    ang_t = (math.atan2(d[1], d[0]))
    for i, poly in enumerate(polys):
        if i == t:
            continue
        cx, cy = _centroid(poly)
        a = _angle_deg((cx - hx, cy - hy), d)
        if a < 16:
            return None
        if _seg_min_dist_to_mask((hx, hy), (tx, ty), masks[i]) < 14:
            return None
    return {"bank": bank, "polys": polys, "masks": masks, "t": t, "head": (hx, hy), "r": r, "gdir": gdir, "ang": ang_t}


def render_scene(seed: int) -> dict[str, Any]:
    """Render one gaze scene; returns {'image': PIL.Image, 'gt': list[dict], 'meta': dict}."""
    rng = random.Random(seed)
    scene = None
    for _ in range(400):
        scene = _try_build_scene(rng)
        if scene is not None:
            break
    if scene is None:
        raise RuntimeError("Could not build a valid gaze scene")

    wall = tuple(int(c) for c in np.array(rng.choice([(222, 214, 200), (200, 214, 222), (214, 222, 205), (225, 205, 205), (205, 205, 225)])) + np.array([rng.randint(-8, 8)] * 3))
    floor = tuple(int(c * 0.62) for c in wall)
    ss = 2  # supersample
    big = Image.new("RGB", (IMG * ss, IMG * ss), wall)
    bd = ImageDraw.Draw(big)
    bd.rectangle([0, int(IMG * 0.44 * ss), IMG * ss, IMG * ss], fill=floor)
    bd.rectangle([0, int(IMG * 0.44 * ss) - 6 * ss, IMG * ss, int(IMG * 0.44 * ss)], fill=tuple(int(c * 0.8) for c in wall))
    # noise-free simple texture: subtle horizontal planks
    for yy in range(int(IMG * 0.44), IMG, 48):
        bd.line([(0, yy * ss), (IMG * ss, yy * ss)], fill=tuple(int(c * 0.9) for c in floor), width=ss)
    # scale scene to supersampled canvas
    def S(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] * ss, p[1] * ss)

    hx, hy = scene["head"]
    r = scene["r"]
    gx, gy = scene["gdir"]
    for poly, (_, col, kind) in zip(scene["polys"], [(b[0], b[1], b[2]) for b in scene["bank"]]):
        shadow = [(x + 6, y + 8) for x, y in poly]
        bd.polygon([S(p) for p in shadow], fill=tuple(int(c * 0.55) for c in floor))
        bd.polygon([S(p) for p in poly], fill=col, outline=tuple(int(c * 0.6) for c in col))
        x0, y0, x1, y1 = _bbox(poly)
        bd.line([S((x0 + (x1 - x0) * 0.25, y0 + (y1 - y0) * 0.3)), S((x0 + (x1 - x0) * 0.45, y0 + (y1 - y0) * 0.22))], fill=tuple(min(255, c + 60) for c in col), width=3 * ss)

    tx, ty = _centroid(scene["polys"][scene["t"]])
    reaching = None
    if rng.random() < 0.45:
        reaching = (hx + (tx - hx) * 0.52, hy + (ty - hy) * 0.52 + r * 0.8)
        reaching = (reaching[0], max(hy + r * 1.8, reaching[1]))
    # draw person at supersampled scale by scaling a temp drawing
    person = Image.new("RGBA", (IMG * ss, IMG * ss), (0, 0, 0, 0))
    pd = ImageDraw.Draw(person)

    # draw at ss scale by multiplying coordinates
    eye_mid = _draw_person(
        pd, (hx * ss, hy * ss), r * ss, (gx, gy), rng, None if reaching is None else (reaching[0] * ss, reaching[1] * ss)
    )
    big.paste(person, (0, 0), person)
    eye_mid = (eye_mid[0] / ss, eye_mid[1] / ss)

    # occluder: thin pole that does not hide the target (<=15% of its area), may cross the ray
    occ_mask = np.zeros((IMG, IMG), dtype=bool)
    if rng.random() < 0.7:
        t_mask = scene["masks"][scene["t"]]
        for _ in range(30):
            ox = rng.uniform(40, IMG - 40)
            w = rng.uniform(10, 18)
            m = np.zeros((IMG, IMG), dtype=bool)
            m[:, int(ox - w / 2): int(ox + w / 2)] = True
            if (m & t_mask).sum() <= 0.12 * t_mask.sum():
                occ_mask = m
                bd.rectangle([(ox - w / 2) * ss, int(IMG * 0.38) * ss, (ox + w / 2) * ss, IMG * ss], fill=(88, 62, 40), outline=(55, 38, 25))
                occ_mask[: int(IMG * 0.38), :] = False
                break
    img = big.resize((IMG, IMG), Image.LANCZOS)

    poly = scene["polys"][scene["t"]]
    label = scene["bank"][scene["t"]][0]
    x0, y0, x1, y1 = _bbox(poly)
    ray = [_to_json_pt(*eye_mid), _to_json_pt(tx, ty)]
    gt = [
        {
            "gaze_ray": ray,
            "label": label,
            "box_2d": [*_to_json_pt(x0, y0), *_to_json_pt(x1, y1)],
            "polygon": [_to_json_pt(x, y) for x, y in poly],
        }
    ]
    meta = {
        "seed": seed,
        "num_objects": len(scene["polys"]),
        "labels": [b[0] for b in scene["bank"]],
        "reaching_hand": reaching is not None,
        "has_occluder": bool(occ_mask.any()),
        "width": IMG,
        "height": IMG,
    }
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
    sam3_jsonl: str | Path | None = None,  # unused: gaze scenes are fully rendered
) -> list[dict[str, Any]]:
    out_dir = Path(output_images_dir) / TASK_NAME / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(num_examples):
        sc = render_scene(seed * 100003 + i)
        path = out_dir / f"{TASK_NAME}_{split_name}_{i:04d}.png"
        sc["image"].save(path)
        rows.append(format_sft_example(str(path), sc["gt"], f"{TASK_NAME}_{split_name}_{seed}_{i:04d}", split_name, sc["meta"]))
    return rows


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


def _extract_text(c: Any) -> str:
    return psr._extract_completion_text(c)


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


def _valid_pt(p: Any) -> list[float] | None:
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        return None
    try:
        a, b = float(p[0]), float(p[1])
    except (TypeError, ValueError):
        return None
    if isinstance(p[0], bool) or isinstance(p[1], bool) or not (math.isfinite(a) and math.isfinite(b)):
        return None
    if not (0 <= a <= 1000 and 0 <= b <= 1000):
        return None
    return [a, b]


def score_completion(prediction: Any, ground_truth: Any) -> dict[str, float]:
    """Score a gaze-intent completion. Returns reward in [0, 1] plus component metrics."""
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    gt0 = gt[0]
    zero = {"reward": 0.0, "r_format": 0.0, "r_angle": 0.0, "r_endpoint": 0.0, "r_iou": 0.0, "angle_err_deg": 180.0}
    items, strict = _parse_list(_extract_text(prediction))
    if not items or not isinstance(items[0], dict):
        return zero
    it = items[0]
    ray = it.get("gaze_ray")
    poly = it.get("polygon")
    if not (isinstance(ray, list) and len(ray) == 2):
        return zero
    p0, p1 = _valid_pt(ray[0]), _valid_pt(ray[1])
    if p0 is None or p1 is None:
        return zero
    valid_poly = None
    if isinstance(poly, list) and len(poly) >= 3:
        pts = [_valid_pt(p) for p in poly]
        if all(p is not None for p in pts):
            valid_poly = pts
    fmt = 1.0 if strict else 0.5
    if len(items) != 1:
        fmt *= 0.5
    if not isinstance(it.get("label"), str):
        fmt *= 0.8
    g0, g1 = gt0["gaze_ray"]
    ang = _angle_deg((p1[0] - p0[0], p1[1] - p0[1]), (g1[0] - g0[0], g1[1] - g0[1]))
    r_angle = max(0.0, 1.0 - ang / 30.0)
    # origin close to the eyes is part of the ray accuracy
    o_err = math.hypot(p0[0] - g0[0], p0[1] - g0[1])
    r_angle *= max(0.0, 1.0 - o_err / 300.0)
    # endpoint: distance from predicted endpoint to GT target centre
    e_err = math.hypot(p1[0] - g1[0], p1[1] - g1[1])
    r_end = max(0.0, 1.0 - e_err / 250.0)
    r_iou = psr.compute_hungarian_iou([valid_poly], [gt0["polygon"]], 256) if valid_poly else 0.0
    reward = 0.10 * fmt + 0.25 * r_angle + 0.20 * r_end + 0.45 * r_iou
    return {
        "reward": float(min(1.0, reward)),
        "r_format": float(fmt),
        "r_angle": float(r_angle),
        "r_endpoint": float(r_end),
        "r_iou": float(r_iou),
        "angle_err_deg": float(ang),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        rows = generate_split(td, 6, seed=7, split_name="train")
        rows_b = generate_split(td, 3, seed=8, split_name="val")
        assert len(rows) == 6 and len(rows_b) == 3
        for r in rows:
            assert Path(r["images"][0]).exists()
            assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
            assert all(isinstance(m["content"], str) and "<image>" not in m["content"] for m in r["messages"])
            res = score_completion(r["ground_truth_json"], r["ground_truth_json"])
            assert res["reward"] > 0.999, res
        # determinism
        a = render_scene(11)["gt"]
        b = render_scene(11)["gt"]
        assert a == b
        gt = rows[0]["ground_truth_json"]
        g = json.loads(gt)
        # wrong direction: ray flipped
        bad = json.loads(gt)
        bad[0]["gaze_ray"] = [bad[0]["gaze_ray"][0], [1000 - bad[0]["gaze_ray"][1][0], 1000 - bad[0]["gaze_ray"][1][1]]]
        bad_res = score_completion(json.dumps(bad), gt)
        assert bad_res["reward"] < 0.75, bad_res
        # right ray, wrong object polygon
        wrong = json.loads(gt)
        wrong[0]["polygon"] = [[0, 0], [0, 40], [40, 40], [40, 0]]
        wr = score_completion(json.dumps(wrong), gt)
        assert 0.3 < wr["reward"] < 0.6 and wr["r_iou"] == 0.0, wr
        # invalid / empty
        assert score_completion("The person looks at the apple.", gt)["reward"] == 0.0
        assert score_completion("[]", gt)["reward"] == 0.0
        fenced = score_completion("```json\n" + gt + "\n```", gt)
        assert 0.9 < fenced["reward"] < 1.0, fenced
        assert abs(g[0]["gaze_ray"][0][0] - g[0]["gaze_ray"][1][0]) + abs(g[0]["gaze_ray"][0][1] - g[0]["gaze_ray"][1][1]) > 100
        print(f"[{TASK_NAME}] self-test PASSED (flipped_ray={bad_res['reward']:.3f}, wrong_obj={wr['reward']:.3f}, fenced={fenced['reward']:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Gaze, Attention & Intent Grounding module")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preview", type=Path, default=None, help="Save a preview PNG with GT overlay")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.self_test:
        _run_self_test()
    elif args.preview:
        sc = render_scene(args.seed)
        im = sc["image"].copy()
        d = ImageDraw.Draw(im)
        g = sc["gt"][0]
        (y0, x0), (y1, x1) = g["gaze_ray"]
        d.line([(x0 * IMG / 1000, y0 * IMG / 1000), (x1 * IMG / 1000, y1 * IMG / 1000)], fill=(255, 0, 0), width=3)
        d.polygon([(x * IMG / 1000, y * IMG / 1000) for y, x in g["polygon"]], outline=(0, 255, 0))
        im.save(args.preview)
        print(args.preview, g["label"])
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
