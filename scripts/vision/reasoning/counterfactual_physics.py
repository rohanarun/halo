#!/usr/bin/env python3
"""Counterfactual Physics & Support Reasoning ("what falls if X is removed?").

A deterministic 2D rigid-body support-graph + centre-of-mass stability simulator runs over
rendered stacks of crates/books/blocks/planks (columns, bridges, tiered racks, brick walls).
Ground truth is every object that would fall/shift once the target is removed ([] when the
structure stays stable). Output format: [0, 1000] JSON [{label, box_2d, polygon, reason}].
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rcommon as rc  # noqa: E402

TASK_NAME = "counterfactual_physics"

SYSTEM_PROMPT = (
    "You are a physical-reasoning image segmentation assistant. Given a scene of stacked or "
    "supported objects and a counterfactual question, mentally remove the named target and "
    "return a JSON list of every OTHER object that would fall or shift because its support or "
    "balance is lost. Each item must have keys 'label', 'box_2d' ([ymin, xmin, ymax, xmax]), "
    "'polygon' ([[y, x], ...]) with integer coordinates normalized to [0, 1000], and 'reason' "
    "(short explanation). If everything would remain stable, return []."
)

W = H = 640
FLOOR = 560
MARGIN_PX = 5.0  # reject scenes whose stability verdicts are within this many px of ambiguity

COLOR_NAMES = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "teal", "brown", "white", "gray", "black"]
DENSITY = {"crate": 0.8, "book": 1.0, "block": 1.0, "plank": 0.7, "pillar": 1.0, "brick": 1.2}


# ----------------------------------------------------------------------------- simulator


class Body:
    __slots__ = ("id", "kind", "color", "x0", "y0", "x1", "y1", "mass", "label")

    def __init__(self, id_, kind, x0, y0, x1, y1):
        self.id, self.kind = id_, kind
        self.x0, self.y0, self.x1, self.y1 = float(x0), float(y0), float(x1), float(y1)
        self.mass = (self.x1 - self.x0) * (self.y1 - self.y0) * DENSITY[kind] / 1000.0
        self.color = ""
        self.label = ""

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2.0


def simulate_removal(bodies: list[Body], removed: int | None, floor_y: float = FLOOR, tol: float = 1.5):
    """Return (fallen_ids -> reason, min_margin_px).

    Support graph: b rests on c if c.y0 ~ b.y1 and x-intervals overlap (ground supports b if b.y1 ~ floor).
    Each body carries its own mass plus the load of bodies resting on it (split equally among a
    load's supports). It stays up iff the combined centre of mass lies strictly inside the hull of
    its contact intervals. Falls cascade to a fixed point.
    """
    byid = {b.id: b for b in bodies}
    orig_supports: dict[int, list[int]] = {b.id: [] for b in bodies}
    for b in bodies:
        for c in bodies:
            if c.id != b.id and abs(c.y0 - b.y1) < tol and min(b.x1, c.x1) - max(b.x0, c.x0) > 0:
                orig_supports[b.id].append(c.id)
    alive = {b.id for b in bodies if b.id != removed}
    fallen: dict[int, str] = {}
    margin = math.inf
    while True:
        live = [i for i in alive if i not in fallen]
        sup: dict[int, list[tuple[float, float]]] = {}
        sup_ids: dict[int, list[int]] = {}
        for i in live:
            b = byid[i]
            iv: list[tuple[float, float]] = []
            ids: list[int] = []
            if abs(b.y1 - floor_y) < tol:
                iv.append((b.x0, b.x1))
            for j in live:
                c = byid[j]
                if j != i and abs(c.y0 - b.y1) < tol:
                    lo, hi = max(b.x0, c.x0), min(b.x1, c.x1)
                    if hi - lo > 0:
                        if hi - lo < 6.0:
                            margin = 0.0
                        iv.append((lo, hi))
                        ids.append(j)
            sup[i], sup_ids[i] = iv, ids
        resting_on: dict[int, list[int]] = {i: [] for i in live}
        for i in live:
            for j in sup_ids[i]:
                resting_on[j].append(i)
        memo: dict[int, tuple[float, float]] = {}

        def load(i: int) -> tuple[float, float]:
            if i in memo:
                return memo[i]
            b = byid[i]
            m, mom = b.mass, b.mass * b.cx
            for k in resting_on[i]:
                km, kmom = load(k)
                n = max(1, len(sup[k]))
                if n == 1:
                    m += km
                    mom += kmom
                else:  # shared load acts through this support's contact patch
                    kb = byid[k]
                    pc = (max(b.x0, kb.x0) + min(b.x1, kb.x1)) / 2.0
                    m += km / n
                    mom += km / n * pc
            memo[i] = (m, mom)
            return memo[i]

        newly: dict[int, str] = {}
        for i in sorted(live, key=lambda i: byid[i].y1, reverse=True):
            b = byid[i]
            if not sup[i]:
                gone = [byid[s].label for s in orig_supports[i] if s == removed or s in fallen]
                newly[i] = f"loses its support from the {gone[0]}" if gone else "has nothing holding it up"
                continue
            m, mom = load(i)
            com = mom / m
            lo = min(a for a, _ in sup[i])
            hi = max(c for _, c in sup[i])
            margin = min(margin, abs(com - lo), abs(hi - com))
            if not (lo < com < hi):
                gone = [byid[s].label for s in orig_supports[i] if s == removed or s in fallen]
                src = f" after losing the {gone[0]}" if gone else ""
                newly[i] = f"its center of mass overhangs the remaining support{src}"
        if not newly:
            break
        # topple top-down: lower bodies are only blamed once the load above them has settled
        unsupported = {i for i in newly if not sup[i]}
        topmost = min(byid[i].y1 for i in newly)
        newly = {i: r for i, r in newly.items() if i in unsupported or byid[i].y1 < topmost + tol}
        fallen.update(newly)
    return fallen, margin


# ----------------------------------------------------------------------------- scenes


def _gen_columns(rng: random.Random) -> list[Body]:
    ncol = rng.choice([1, 2, 2, 3])
    colw = W / ncol - 24
    bodies: list[Body] = []
    for k in range(ncol):
        center = W * (k + 0.5) / ncol
        n = rng.randint(2, 5) if ncol < 3 else rng.randint(2, 4)
        y = FLOOR
        prev_cx = center
        prev_w = None
        for lvl in range(n):
            kind = rng.choice(["crate", "crate", "block", "book", "book"]) if lvl else rng.choice(["crate", "block"])
            if kind == "book":
                w, h = rng.randint(90, int(min(200, colw))), rng.randint(24, 40)
            else:
                w, h = rng.randint(70, int(min(170, colw))), rng.randint(46, 86)
            w = min(w, int(colw))
            if prev_w is None:
                cx = center + rng.uniform(-0.1, 0.1) * max(0, colw - w)
            else:
                cx = prev_cx + rng.uniform(-0.38, 0.38) * prev_w
            cx = max(center - (colw - w) / 2, min(center + (colw - w) / 2, cx))
            bodies.append(Body(len(bodies), kind, cx - w / 2, y - h, cx + w / 2, y))
            y -= h
            prev_cx, prev_w = cx, w
    return bodies


def _gen_bridge(rng: random.Random) -> list[Body]:
    bodies: list[Body] = []
    pw = rng.randint(46, 70)
    ph = rng.randint(110, 220)
    gap = rng.randint(110, 260)
    left = rng.randint(70, 150)
    p1 = Body(0, "pillar", left, FLOOR - ph, left + pw, FLOOR)
    p2 = Body(1, "pillar", left + pw + gap, FLOOR - ph, left + 2 * pw + gap, FLOOR)
    bodies += [p1, p2]
    ov1, ov2 = rng.randint(-15, 60), rng.randint(-15, 60)
    ov1, ov2 = max(ov1, 8) if ov1 < 8 else ov1, max(ov2, 8) if ov2 < 8 else ov2
    px0 = p1.x0 - ov1 if rng.random() < 0.7 else p1.x0 + 10
    px1 = p2.x1 + ov2 if rng.random() < 0.7 else p2.x1 - 10
    th = rng.randint(20, 30)
    plank = Body(2, "plank", px0, FLOOR - ph - th, px1, FLOOR - ph)
    bodies.append(plank)
    y = plank.y0
    for _ in range(rng.randint(0, 2)):
        w, h = rng.randint(50, 100), rng.randint(40, 70)
        cx = rng.uniform(plank.x0 + w / 2, plank.x1 - w / 2)
        bodies.append(Body(len(bodies), rng.choice(["crate", "block", "book"]), cx - w / 2, y - h, cx + w / 2, y))
        if rng.random() < 0.4:
            top = bodies[-1]
            w2, h2 = rng.randint(40, 80), rng.randint(30, 50)
            cx2 = top.cx + rng.uniform(-0.3, 0.3) * top.x1 * 0 + rng.uniform(-0.3, 0.3) * (top.x1 - top.x0)
            bodies.append(Body(len(bodies), "block", cx2 - w2 / 2, top.y0 - h2, cx2 + w2 / 2, top.y0))
        break
    if plank.x1 < 480 and rng.random() < 0.6:  # free-standing distractor stack
        w, h = rng.randint(60, 100), rng.randint(46, 80)
        if int(plank.x1) + 40 > 600 - w:
            return bodies
        x0 = rng.randint(int(plank.x1) + 40, 600 - w)
        bodies.append(Body(len(bodies), "crate", x0, FLOOR - h, x0 + w, FLOOR))
    return bodies


def _gen_rack(rng: random.Random) -> list[Body]:
    bodies: list[Body] = []
    span_l = rng.randint(70, 180)
    span_r = span_l + rng.randint(260, 380)
    y = FLOOR
    tiers = rng.randint(1, 2)
    xl, xr = span_l, span_r
    for t in range(tiers):
        ph = rng.randint(90, 130)
        pw = rng.randint(34, 50)
        a = Body(len(bodies), "pillar", xl, y - ph, xl + pw, y)
        b = Body(len(bodies) + 1, "pillar", xr - pw, y - ph, xr, y)
        bodies += [a, b]
        th = rng.randint(18, 26)
        o1, o2 = rng.randint(6, 40), rng.randint(6, 40)
        plank = Body(len(bodies), "plank", a.x0 - o1, y - ph - th, b.x1 + o2, y - ph)
        bodies.append(plank)
        y = plank.y0
        items = rng.randint(1, 3)
        xs = plank.x0 + 6
        for _ in range(items):
            w, h = rng.randint(46, 90), rng.randint(36, 62)
            if xs + w > plank.x1 - 4:
                break
            x0 = xs + rng.randint(0, 60)
            if x0 + w > plank.x1 - 4:
                break
            bodies.append(Body(len(bodies), rng.choice(["crate", "book", "block"]), x0, y - h, x0 + w, y))
            xs = x0 + w + rng.randint(4, 30)
        if t + 1 < tiers:
            xl = plank.x0 + rng.randint(10, 90)
            xr = plank.x1 - rng.randint(10, 90)
            if xr - xl < 160:
                break
    return bodies


def _gen_wall(rng: random.Random) -> list[Body]:
    bodies: list[Body] = []
    bw, bh = rng.randint(78, 104), rng.randint(42, 56)
    rows = rng.randint(2, 4)
    k0 = rows + rng.randint(0, 1)
    k0 = min(k0, int((W - 80) // (bw + 3)))
    x_start = rng.randint(40, int(W - 40 - k0 * (bw + 3)))
    for r in range(rows):
        k = max(1, k0 - r)
        shift = r * rng.uniform(0.18, 0.46) * bw
        y1 = FLOOR - r * bh
        for i in range(k):
            x0 = x_start + shift + i * (bw + 3)
            if x0 + bw > W - 10:
                continue
            bodies.append(Body(len(bodies), "brick", x0, y1 - bh, x0 + bw, y1))
    return bodies


_SCENARIOS = {"columns": _gen_columns, "bridge": _gen_bridge, "rack": _gen_rack, "wall": _gen_wall}


# ----------------------------------------------------------------------------- rendering


def _draw_body(cv: rc.Canvas, b: Body, rng: random.Random):
    col = rc.NAMED_COLORS[b.color]
    box = (b.x0, b.y0, b.x1, b.y1)
    w, h = b.x1 - b.x0, b.y1 - b.y0
    dark = rc.shade(col, 0.62)
    if b.kind == "crate":
        wood = rc.shade(col, 0.95)
        cv.rect(box, fill=wood, outline=dark, width=3)
        cv.rect((b.x0 + 7, b.y0 + 7, b.x1 - 7, b.y1 - 7), outline=rc.shade(col, 0.75), width=2)
        cv.line([(b.x0 + 7, b.y0 + 7), (b.x1 - 7, b.y1 - 7)], rc.shade(col, 0.75), 2)
        cv.line([(b.x1 - 7, b.y0 + 7), (b.x0 + 7, b.y1 - 7)], rc.shade(col, 0.75), 2)
        for fx in (0.0, 1.0):
            cv.ellipse((b.x0 + 3 + fx * (w - 10), b.y0 + 3, b.x0 + 7 + fx * (w - 10), b.y0 + 7), fill=dark)
    elif b.kind == "book":
        cv.rect(box, fill=col, outline=dark, width=2)
        cv.rect((b.x1 - w * 0.12, b.y0 + 3, b.x1 - 3, b.y1 - 3), fill=(240, 236, 220))
        cv.rect((b.x0, b.y0, b.x0 + 9, b.y1), fill=dark)
        cv.line([(b.x0 + 18, b.y0 + h * 0.35), (b.x1 - w * 0.2, b.y0 + h * 0.35)], rc.shade(col, 1.5), 2)
    elif b.kind == "plank":
        cv.rect(box, fill=col, outline=dark, width=2)
        for i in range(1, 4):
            yy = b.y0 + h * i / 4
            cv.line([(b.x0 + 4, yy), (b.x1 - 4, yy)], rc.shade(col, 0.82), 1)
    elif b.kind == "pillar":
        for i in range(int(w)):
            t = abs((i / max(1.0, w)) - 0.35)
            cv.rect((b.x0 + i, b.y0, b.x0 + i + 1, b.y1), fill=rc.shade(col, 1.25 - 1.0 * t))
        cv.rect(box, outline=dark, width=2)
    elif b.kind == "brick":
        cv.rect(box, fill=col, outline=dark, width=2)
        for _ in range(5):
            x = rng.uniform(b.x0 + 4, b.x1 - 8)
            y = rng.uniform(b.y0 + 4, b.y1 - 6)
            cv.rect((x, y, x + 5, y + 2), fill=rc.shade(col, 0.8))
    else:  # block
        cv.rect(box, fill=col, outline=dark, width=2)
        cv.rect((b.x0 + 3, b.y0 + 3, b.x1 - 3, b.y0 + 9), fill=rc.shade(col, 1.35))


def _render(bodies: list[Body], rng: random.Random):
    wall = tuple(rng.randint(205, 240) for _ in range(3))
    cv = rc.Canvas(W, H, bg=wall)
    cv.vgradient((0, 0, W, FLOOR), rc.shade(wall, 1.15), rc.shade(wall, 0.92))
    floor_col = rng.choice([(150, 120, 90), (110, 112, 118), (170, 150, 120), (96, 120, 100)])
    cv.rect((0, FLOOR, W, H), fill=floor_col)
    cv.rect((0, FLOOR, W, FLOOR + 5), fill=rc.shade(floor_col, 0.7))
    for b in bodies:
        if abs(b.y1 - FLOOR) < 1.5:
            cv.rect((b.x0 + 6, FLOOR, b.x1 + 14, FLOOR + 9), fill=rc.shade(floor_col, 0.78))
    for b in sorted(bodies, key=lambda q: q.y1):
        _draw_body(cv, b, rng)
    return rc.add_noise(cv.image(), rng, 3.0)


# ----------------------------------------------------------------------------- example generation


def _make_scene(rng: random.Random):
    for _ in range(400):
        name = rng.choice(list(_SCENARIOS))
        try:
            bodies = _SCENARIOS[name](rng)
        except ValueError:  # empty randint range for an unlucky layout: resample
            continue
        if not 3 <= len(bodies) <= 11:
            continue
        if any(b.x0 < 8 or b.x1 > W - 8 or b.y0 < 8 for b in bodies):
            continue
        # unique colours
        names = rng.sample(COLOR_NAMES, min(len(bodies), len(COLOR_NAMES)))
        if len(bodies) > len(names):
            continue
        for b, c in zip(bodies, names):
            b.color = c
            b.label = f"{c} {b.kind}"
        fallen0, m0 = simulate_removal(bodies, None)
        if fallen0 or m0 < MARGIN_PX:
            continue
        # no overlapping bodies
        bad = False
        for i, a in enumerate(bodies):
            for c in bodies[i + 1:]:
                if min(a.x1, c.x1) - max(a.x0, c.x0) > 0.5 and min(a.y1, c.y1) - max(a.y0, c.y0) > 0.5:
                    bad = True
        if bad:
            continue
        options = []
        for b in bodies:
            fallen, m = simulate_removal(bodies, b.id)
            if m >= MARGIN_PX:
                options.append((b, fallen))
        pos = [o for o in options if o[1]]
        neg = [o for o in options if not o[1]]
        want_neg = rng.random() < 0.27
        pool = (neg if want_neg else pos) or (pos if want_neg else neg)
        if not pool:
            continue
        b, fallen = rng.choice(pool)
        return name, bodies, b, fallen
    raise RuntimeError("could not generate physics scene")


def generate_example(rng: random.Random, image_path: Path, idx: int, split: str) -> dict[str, Any]:
    name, bodies, target, fallen = _make_scene(rng)
    img = _render(bodies, rng)
    img.save(image_path)
    byid = {b.id: b for b in bodies}
    gt = []
    for i, reason in fallen.items():
        b = byid[i]
        gt.append(rc.make_instance(rc.rect_pts(b.x0, b.y0, b.x1, b.y1), W, H, b.label, reason=reason))
    gt = rc.sort_instances(gt)
    templates = [
        "Segment every object that would fall or shift if the {t} is removed.",
        "If the {t} were taken out, which objects would lose support and fall or shift? Segment all of them.",
        "Remove the {t} from the scene: segment every object that would no longer stay in place.",
    ]
    user = rng.choice(templates).format(t=target.label)
    meta = {"scenario": name, "target": target.label, "n_objects": len(bodies), "n_falling": len(gt), "negative": not gt}
    return rc.build_row(task=TASK_NAME, split=split, idx=idx, image_path=str(image_path), system_prompt=SYSTEM_PROMPT,
                        user_text=user, gt=gt, meta=meta)


def generate_split(output_images_dir, num_examples: int, seed: int, split_name: str, sam3_jsonl=None) -> list[dict[str, Any]]:
    out = Path(output_images_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{TASK_NAME}-{split_name}-{seed}")
    rows = []
    for i in range(num_examples):
        p = out / f"{TASK_NAME}_{split_name}_{seed}_{i:05d}.png"
        rows.append(generate_example(rng, p.resolve(), i, split_name))
    return rows


def score_completion(prediction: Any, ground_truth: Any) -> dict[str, float]:
    """Hungarian mask IoU + count + format reward in [0, 1] ('reason'/'label' are not scored)."""
    return rc.score_polygons(prediction, ground_truth)


def _self_test():
    # simulator unit checks: bridge with one pillar removed, and stable tower top
    p1, p2 = Body(0, "pillar", 100, 400, 150, FLOOR), Body(1, "pillar", 300, 400, 350, FLOOR)
    pl = Body(2, "plank", 90, 375, 360, 400)
    cr = Body(3, "crate", 200, 330, 260, 375)
    bs = [p1, p2, pl, cr]
    for b in bs:
        b.label = b.kind
    assert simulate_removal(bs, None)[0] == {}
    assert set(simulate_removal(bs, 0)[0]) == {2, 3}
    assert simulate_removal(bs, 3)[0] == {}
    rc.generic_self_test(sys.modules[__name__])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.self_test:
        _self_test()
    elif a.out:
        for r in generate_split(a.out, a.n, a.seed, "train"):
            print(r["id"], r["meta_json"])
    else:
        ap.print_help()
