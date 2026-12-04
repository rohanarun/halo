#!/usr/bin/env python3
"""Shared helpers for the reasoning-CV modules owned by r-tasks-a.

Provides: anti-aliased PIL canvas, [0, 1000] normalisation, Halo VLM SFT row builder
(Arrow-uniform keys, pure-string messages, no <image> tags), Hungarian mask IoU scoring
wrapper around ``scripts/segmentation/polygon_seg_reward.py`` and a generic self-test.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.segmentation.polygon_seg_reward import (  # noqa: E402
    RewardConfig,
    score_completion as _score_polygon_completion,
)

ROW_KEYS = ("id", "task", "split", "images", "messages", "ground_truth_json", "meta_json")

NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (200, 48, 48),
    "blue": (50, 100, 205),
    "green": (56, 160, 80),
    "yellow": (236, 200, 50),
    "orange": (235, 130, 40),
    "purple": (136, 76, 175),
    "pink": (236, 130, 175),
    "teal": (40, 160, 160),
    "brown": (126, 84, 52),
    "white": (238, 238, 232),
    "black": (40, 40, 46),
    "gray": (140, 142, 150),
}


def shade(c: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    """f<1 darkens, f>1 lightens toward white."""
    if f <= 1.0:
        return tuple(int(max(0, min(255, v * f))) for v in c)  # type: ignore[return-value]
    t = f - 1.0
    return tuple(int(max(0, min(255, v + (255 - v) * t))) for v in c)  # type: ignore[return-value]


class Canvas:
    """Supersampled drawing surface working in final-image pixel coordinates."""

    def __init__(self, w: int, h: int, bg=(235, 235, 235), ss: int = 2):
        self.w, self.h, self.ss = w, h, ss
        self.im = Image.new("RGB", (w * ss, h * ss), bg)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        return [(x * self.ss, y * self.ss) for x, y in pts]

    def rect(self, box, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = box
        s = self.ss
        self.d.rectangle([x0 * s, y0 * s, x1 * s - 1, y1 * s - 1], fill=fill, outline=outline, width=int(width * s))

    def rrect(self, box, r, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = box
        s = self.ss
        self.d.rounded_rectangle([x0 * s, y0 * s, x1 * s - 1, y1 * s - 1], radius=r * s, fill=fill, outline=outline, width=int(width * s))

    def ellipse(self, box, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = box
        s = self.ss
        self.d.ellipse([x0 * s, y0 * s, x1 * s - 1, y1 * s - 1], fill=fill, outline=outline, width=int(width * s))

    def poly(self, pts, fill=None, outline=None):
        self.d.polygon(self._p(pts), fill=fill, outline=outline)

    def line(self, pts, fill, width=1):
        self.d.line(self._p(pts), fill=fill, width=max(1, int(width * self.ss)))

    def vgradient(self, box, c0, c1):
        x0, y0, x1, y1 = [int(v) for v in box]
        n = max(1, y1 - y0)
        for i in range(n):
            t = i / n
            col = tuple(int(c0[k] + (c1[k] - c0[k]) * t) for k in range(3))
            self.rect((x0, y0 + i, x1, y0 + i + 1), fill=col)

    def image(self) -> Image.Image:
        return self.im.resize((self.w, self.h), Image.LANCZOS)


def add_noise(img: Image.Image, rng, sigma: float = 4.0) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    arr = arr + nrng.normal(0.0, sigma, arr.shape[:2])[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------- geometry


def _c1000(v: float) -> int:
    return int(max(0, min(1000, round(v))))


def norm_polygon(pts_px, w: int, h: int) -> list[list[int]]:
    """Pixel (x, y) points -> [[y, x], ...] in [0, 1000]."""
    return [[_c1000(y * 1000.0 / h), _c1000(x * 1000.0 / w)] for x, y in pts_px]


def box_of_norm_polygon(poly: list[list[int]]) -> list[int]:
    ys = [p[0] for p in poly]
    xs = [p[1] for p in poly]
    y0, x0, y1, x1 = min(ys), min(xs), max(ys), max(xs)
    if y1 <= y0:
        y1 = min(1000, y0 + 1)
    if x1 <= x0:
        x1 = min(1000, x0 + 1)
    return [y0, x0, y1, x1]


def rect_pts(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def circle_pts(cx, cy, r, n=28):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def polygon_area(poly: list[list[int]]) -> float:
    a = 0.0
    for i in range(len(poly)):
        y0, x0 = poly[i]
        y1, x1 = poly[(i + 1) % len(poly)]
        a += x0 * y1 - x1 * y0
    return abs(a) / 2.0


def make_instance(pts_px, w: int, h: int, label: str, **extra) -> dict[str, Any]:
    poly = norm_polygon(pts_px, w, h)
    d: dict[str, Any] = {"label": label, "box_2d": box_of_norm_polygon(poly), "polygon": poly}
    d.update(extra)
    return d


def sort_instances(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda d: (d["box_2d"][0], d["box_2d"][1], d["label"]))


# ----------------------------------------------------------------------------- rows + score


def build_row(
    *,
    task: str,
    split: str,
    idx: int,
    image_path: str,
    system_prompt: str,
    user_text: str,
    gt: list[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    gt_json = json.dumps(gt, separators=(",", ":"))
    return {
        "id": f"{task}_{split}_{idx:05d}",
        "task": task,
        "split": split,
        "images": [str(image_path)],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": gt_json},
        ],
        "ground_truth_json": gt_json,
        "meta_json": json.dumps(meta, separators=(",", ":"), default=str),
    }


def score_polygons(prediction: Any, ground_truth: Any, cfg: RewardConfig | None = None) -> dict[str, float]:
    """Hungarian mask IoU + count + format reward in [0, 1]. Never raises."""
    try:
        s = _score_polygon_completion(prediction, ground_truth, cfg=cfg or RewardConfig())
    except Exception:  # noqa: BLE001
        return {"reward": 0.0, "r_format": 0.0, "r_iou": 0.0, "r_count": 0.0}
    out = {k: float(max(0.0, min(1.0, s[k]))) for k in ("reward", "r_format", "r_iou", "r_count")}
    return out


def rasterize_mask(poly: list[list[int]], size: int = 256) -> np.ndarray:
    img = Image.new("L", (size, size), 0)
    ImageDraw.Draw(img).polygon([(x * size / 1000.0, y * size / 1000.0) for y, x in poly], fill=1)
    return np.asarray(img).astype(bool)


def generic_self_test(mod, *, min_neg_frac: float = 0.0, need_neg: bool = True) -> None:
    """Shared offline self-test: schema, determinism, perfect-GT scoring, degenerate scoring."""
    with tempfile.TemporaryDirectory() as td:
        rows = mod.generate_split(td + "/a", 24, 123, "train")
        rows2 = mod.generate_split(td + "/b", 24, 123, "train")
        val = mod.generate_split(td + "/v", 6, 123, "val")
        assert len(rows) == 24 and len(val) == 6
        assert [r["ground_truth_json"] for r in rows] == [r["ground_truth_json"] for r in rows2], "non-deterministic"
        assert {r["ground_truth_json"] for r in rows} != {r["ground_truth_json"] for r in val}
        n_neg = 0
        for r in rows + val:
            assert tuple(r.keys()) == ROW_KEYS, r.keys()
            assert r["task"] == mod.TASK_NAME and r["split"] in ("train", "val")
            assert isinstance(r["images"], list) and Path(r["images"][0]).exists()
            assert Image.open(r["images"][0]).size[0] > 0
            assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
            for m in r["messages"]:
                assert isinstance(m["role"], str) and isinstance(m["content"], str)
                assert "<image>" not in m["content"]
            assert r["messages"][2]["content"] == r["ground_truth_json"]
            assert isinstance(r["meta_json"], str) and isinstance(json.loads(r["meta_json"]), dict)
            gt = json.loads(r["ground_truth_json"])
            for it in gt:
                assert all(0 <= v <= 1000 for v in it["box_2d"])
                assert all(0 <= v <= 1000 for p in it["polygon"] for v in p)
            s = mod.score_completion(r["ground_truth_json"], r["ground_truth_json"])
            assert s["reward"] >= 0.999, (r["id"], s)
            assert 0.0 <= mod.score_completion("garbage", r["ground_truth_json"])["reward"] <= 0.0 + 1e-9
            if gt:
                assert mod.score_completion("[]", r["ground_truth_json"])["reward"] < 0.5
                shifted = [dict(it, polygon=[[min(1000, y + 400), x] for y, x in it["polygon"]],
                                box_2d=[min(999, it["box_2d"][0] + 400), it["box_2d"][1], 1000, it["box_2d"][3]]) for it in gt]
                assert mod.score_completion(json.dumps(shifted), r["ground_truth_json"])["reward"] < 0.9
            else:
                n_neg += 1
                assert mod.score_completion("[]", r["ground_truth_json"])["reward"] >= 0.999
                bogus = [{"label": "x", "box_2d": [10, 10, 200, 200], "polygon": [[10, 10], [10, 200], [200, 200], [200, 10]]}]
                assert mod.score_completion(json.dumps(bogus), r["ground_truth_json"])["reward"] < 0.5
        if need_neg:
            assert n_neg >= 1, "no negative ([]) examples generated in 30 rows"
        print(f"[{mod.TASK_NAME}] self-test OK ({len(rows) + len(val)} rows, {n_neg} negatives)")
