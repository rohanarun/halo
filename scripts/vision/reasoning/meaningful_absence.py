#!/usr/bin/env python3
"""Meaningful Absence / "Missing Piece" Localization.

Renders structured grids/rows/assemblies (bolted plates, parking lots, chessboards, egg cartons,
tool shadow-boards, pill blister packs) with exactly one item cleanly missing (exact empty-slot
polygon is the ground truth) plus complete assemblies whose answer is []. Output format:
[0, 1000] JSON [{label, box_2d, polygon}].
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rcommon as rc  # noqa: E402

TASK_NAME = "meaningful_absence"

SYSTEM_PROMPT = (
    "You are a precise visual inspection assistant that finds what is missing from structured "
    "arrangements. Given an image of a regular grid, row or assembly and the name of an item, "
    "locate the single empty slot where that item should be. Return a JSON list with one object "
    "with keys 'label', 'box_2d' ([ymin, xmin, ymax, xmax]) and 'polygon' ([[y, x], ...]) with "
    "integer coordinates normalized to [0, 1000], covering the empty slot. If the arrangement is "
    "complete and nothing is missing, return []."
)

W = H = 640
Slot = tuple  # (pts_px, item_label)


def _jit(rng, v, a):
    return v + rng.uniform(-a, a)


# ----------------------------------------------------------------------------- generators


def _bolted_plate(rng, missing):
    rows, cols = rng.choice([(2, 3), (2, 4), (3, 3), (3, 4), (2, 5), (3, 5)])
    bg = rng.choice([(70, 74, 82), (200, 200, 196), (50, 60, 70)])
    cv = rc.Canvas(W, H, bg=bg)
    pad = 70
    px0, py0, px1, py1 = pad, 120, W - pad, H - 120
    if rows == 3:
        py0, py1 = 90, H - 90
    metal = rng.choice([(160, 165, 172), (120, 140, 160), (176, 150, 110), (150, 160, 150)])
    cv.rrect((px0 + 8, py0 + 10, px1 + 8, py1 + 10), 14, fill=rc.shade(bg, 0.6))
    cv.rrect((px0, py0, px1, py1), 14, fill=metal, outline=rc.shade(metal, 0.6), width=3)
    for i in range(0, int(py1 - py0), 6):
        cv.line([(px0 + 6, py0 + i), (px1 - 6, py0 + i)], rc.shade(metal, 1.06 if i % 12 else 0.96), 1)
    gx = (px1 - px0 - 80) / max(1, cols - 1)
    gy = (py1 - py0 - 80) / max(1, rows - 1)
    r = min(24, gx * 0.32, gy * 0.32)
    bolt_col = rng.choice([(70, 70, 76), (205, 190, 120), (130, 134, 140)])
    slots: list[Slot] = []
    idx = 0
    for ri in range(rows):
        for ci in range(cols):
            cx, cy = px0 + 40 + ci * gx, py0 + 40 + ri * gy
            slots.append((rc.circle_pts(cx, cy, r + 3), "bolt"))
            if idx != missing:
                cv.ellipse((cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2), fill=rc.shade(bolt_col, 0.8), outline=rc.shade(bolt_col, 0.5), width=2)
                hexp = [(cx + r * 0.85 * math.cos(math.pi / 3 * k + 0.3), cy + r * 0.85 * math.sin(math.pi / 3 * k + 0.3)) for k in range(6)]
                cv.poly(hexp, fill=bolt_col, outline=rc.shade(bolt_col, 0.5))
                cv.ellipse((cx - r * 0.35, cy - r * 0.35, cx + r * 0.35, cy + r * 0.35), fill=rc.shade(bolt_col, 1.25))
            else:
                cv.ellipse((cx - r * 0.8, cy - r * 0.8, cx + r * 0.8, cy + r * 0.8), fill=(25, 25, 28), outline=rc.shade(metal, 0.55), width=3)
                cv.ellipse((cx - r * 0.5, cy - r * 0.5, cx + r * 0.5, cy + r * 0.5), fill=(8, 8, 10))
            idx += 1
    return cv, slots


def _parking_lot(rng, missing):
    per_row = rng.randint(5, 7)
    cv = rc.Canvas(W, H, bg=rng.choice([(78, 80, 84), (96, 98, 100), (64, 66, 72)]))
    asphalt = cv.im.getpixel((5, 5))
    sw = (W - 60) / per_row
    sh = 190
    rows_y = [60, H - 60 - sh]
    slots: list[Slot] = []
    palette = [rc.NAMED_COLORS[k] for k in ("red", "blue", "white", "black", "gray", "yellow", "green", "orange", "teal")]
    idx = 0
    for ry, y0 in enumerate(rows_y):
        for i in range(per_row):
            x0 = 30 + i * sw
            x1, y1 = x0 + sw, y0 + sh
            cv.line([(x0, y0), (x0, y1)], (235, 235, 235), 3)
            if i == per_row - 1:
                cv.line([(x1, y0), (x1, y1)], (235, 235, 235), 3)
            cv.line([(x0, y0 if ry == 0 else y1), (x1, y0 if ry == 0 else y1)], (235, 235, 235), 3)
            ins = (x0 + 5, y0 + 5, x1 - 5, y1 - 5) if ry == 0 else (x0 + 5, y0 + 5, x1 - 5, y1 - 5)
            slots.append((rc.rect_pts(*ins), "car"))
            if idx != missing:
                col = rng.choice(palette)
                cw, ch = sw * 0.66, sh * rng.uniform(0.74, 0.84)
                cx = (x0 + x1) / 2 + rng.uniform(-3, 3)
                cy = (y0 + y1) / 2 + rng.uniform(-4, 4)
                cv.rrect((cx - cw / 2 + 4, cy - ch / 2 + 5, cx + cw / 2 + 4, cy + ch / 2 + 5), 16, fill=rc.shade(asphalt, 0.6))
                cv.rrect((cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2), 16, fill=col, outline=rc.shade(col, 0.6), width=2)
                cv.rrect((cx - cw * 0.38, cy - ch * 0.22, cx + cw * 0.38, cy + ch * 0.05), 7, fill=(40, 52, 66))
                cv.rrect((cx - cw * 0.34, cy + ch * 0.18, cx + cw * 0.34, cy + ch * 0.32), 5, fill=(40, 52, 66))
            else:
                if rng.random() < 0.5:
                    sx, sy = (x0 + x1) / 2 + rng.uniform(-15, 15), (y0 + y1) / 2 + rng.uniform(-30, 30)
                    cv.ellipse((sx - 12, sy - 8, sx + 12, sy + 8), fill=rc.shade(asphalt, 0.7))
            idx += 1
    return cv, slots


_PIECES = ["rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook"]


def _draw_piece(cv, kind, cx, cy, s, white):
    fill = (240, 234, 220) if white else (36, 34, 38)
    edge = (60, 56, 50) if white else (190, 186, 180)
    cv.ellipse((cx - s * 0.36, cy + s * 0.28, cx + s * 0.36, cy + s * 0.42), fill=fill, outline=edge, width=2)
    if kind == "pawn":
        cv.poly([(cx - s * 0.2, cy + s * 0.32), (cx - s * 0.08, cy - s * 0.05), (cx + s * 0.08, cy - s * 0.05), (cx + s * 0.2, cy + s * 0.32)], fill=fill, outline=edge)
        cv.ellipse((cx - s * 0.15, cy - s * 0.3, cx + s * 0.15, cy), fill=fill, outline=edge, width=2)
    elif kind == "rook":
        cv.rect((cx - s * 0.22, cy - s * 0.08, cx + s * 0.22, cy + s * 0.32), fill=fill, outline=edge, width=2)
        cv.rect((cx - s * 0.28, cy - s * 0.32, cx + s * 0.28, cy - s * 0.08), fill=fill, outline=edge, width=2)
    elif kind == "knight":
        cv.poly([(cx - s * 0.22, cy + s * 0.32), (cx - s * 0.05, cy - s * 0.05), (cx - s * 0.2, cy - s * 0.08), (cx - s * 0.05, cy - s * 0.34),
                 (cx + s * 0.2, cy - s * 0.2), (cx + s * 0.1, cy + s * 0.05), (cx + s * 0.22, cy + s * 0.32)], fill=fill, outline=edge)
    elif kind == "bishop":
        cv.poly([(cx - s * 0.2, cy + s * 0.32), (cx, cy - s * 0.3), (cx + s * 0.2, cy + s * 0.32)], fill=fill, outline=edge)
        cv.ellipse((cx - s * 0.05, cy - s * 0.38, cx + s * 0.05, cy - s * 0.28), fill=edge)
    elif kind == "queen":
        cv.poly([(cx - s * 0.22, cy + s * 0.32), (cx - s * 0.3, cy - s * 0.25), (cx - s * 0.12, cy - s * 0.05), (cx, cy - s * 0.32),
                 (cx + s * 0.12, cy - s * 0.05), (cx + s * 0.3, cy - s * 0.25), (cx + s * 0.22, cy + s * 0.32)], fill=fill, outline=edge)
    else:  # king
        cv.poly([(cx - s * 0.22, cy + s * 0.32), (cx - s * 0.16, cy - s * 0.1), (cx + s * 0.16, cy - s * 0.1), (cx + s * 0.22, cy + s * 0.32)], fill=fill, outline=edge)
        cv.rect((cx - s * 0.04, cy - s * 0.4, cx + s * 0.04, cy - s * 0.1), fill=edge)
        cv.rect((cx - s * 0.12, cy - s * 0.32, cx + s * 0.12, cy - s * 0.25), fill=edge)


def _chessboard(rng, missing):
    cv = rc.Canvas(W, H, bg=rng.choice([(110, 80, 56), (70, 70, 74), (150, 130, 100)]))
    light, dark = rng.choice([((236, 216, 178), (170, 120, 80)), ((226, 232, 236), (96, 130, 150)), ((238, 238, 210), (110, 150, 90))])
    n, sq, x0, y0 = 8, 70, 40, 40
    for r in range(n):
        for c in range(n):
            cv.rect((x0 + c * sq, y0 + r * sq, x0 + (c + 1) * sq, y0 + (r + 1) * sq), fill=light if (r + c) % 2 == 0 else dark)
    cv.rect((x0, y0, x0 + n * sq, y0 + n * sq), outline=(30, 24, 20), width=3)
    layout = []  # (row, col, kind, white)
    for c in range(8):
        layout += [(0, c, _PIECES[c], False), (1, c, "pawn", False), (6, c, "pawn", True), (7, c, _PIECES[c], True)]
    # sometimes the board is partway into a game: drop a few other pieces far from the missing square
    slots: list[Slot] = []
    for i, (r, c, kind, white) in enumerate(layout):
        sx0, sy0 = x0 + c * sq, y0 + r * sq
        slots.append((rc.rect_pts(sx0 + 1, sy0 + 1, sx0 + sq - 1, sy0 + sq - 1), f"{'white' if white else 'black'} {kind}"))
        if i != missing:
            _draw_piece(cv, kind, sx0 + sq / 2, sy0 + sq / 2, sq * 1.0, white)
    return cv, slots


def _egg_carton(rng, missing):
    rows, cols = rng.choice([(2, 6), (2, 5), (3, 4), (2, 4), (3, 5)])
    bg = rng.choice([(190, 180, 160), (90, 70, 56), (220, 224, 226)])
    cv = rc.Canvas(W, H, bg=bg)
    pulp = rng.choice([(176, 160, 130), (150, 150, 146), (190, 176, 150)])
    pad = 50
    bw, bh = W - 2 * pad, int((H - 2 * pad) * (0.62 if rows == 2 else 0.9))
    y0 = (H - bh) // 2
    cv.rrect((pad + 7, y0 + 9, pad + bw + 7, y0 + bh + 9), 20, fill=rc.shade(bg, 0.6))
    cv.rrect((pad, y0, pad + bw, y0 + bh), 20, fill=pulp, outline=rc.shade(pulp, 0.65), width=3)
    cw, ch = bw / cols, bh / rows
    r = min(cw, ch) * 0.37
    egg_cols = [(244, 238, 224), (214, 170, 120), (232, 212, 180)]
    slots: list[Slot] = []
    idx = 0
    for ri in range(rows):
        for ci in range(cols):
            cx, cy = pad + (ci + 0.5) * cw, y0 + (ri + 0.5) * ch
            slots.append((rc.circle_pts(cx, cy, r * 1.12), "egg"))
            cv.ellipse((cx - r * 1.12, cy - r * 1.12, cx + r * 1.12, cy + r * 1.12), fill=rc.shade(pulp, 0.74), outline=rc.shade(pulp, 0.55), width=2)
            cv.ellipse((cx - r * 0.85, cy - r * 0.85, cx + r * 0.85, cy + r * 0.85), fill=rc.shade(pulp, 0.62))
            if idx != missing:
                ec = rng.choice(egg_cols)
                cv.ellipse((cx - r * 0.82, cy - r * 1.02, cx + r * 0.82, cy + r * 0.98), fill=ec, outline=rc.shade(ec, 0.7), width=2)
                cv.ellipse((cx - r * 0.4, cy - r * 0.75, cx - r * 0.1, cy - r * 0.45), fill=rc.shade(ec, 1.3))
            idx += 1
    return cv, slots


def _tool_shape(cv, kind, x0, y0, x1, y1, col, handle, detail=True):
    cx = (x0 + x1) / 2
    w = x1 - x0
    if kind == "wrench":
        cv.rrect((cx - w * 0.14, y0 + 40, cx + w * 0.14, y1 - 40), 6, fill=col)
        cv.ellipse((cx - w * 0.4, y0 + 4, cx + w * 0.4, y0 + 74), fill=col)
        cv.rect((cx - w * 0.14, y0 + 4, cx + w * 0.14, y0 + 38), fill=(0, 0, 0) if not detail else (96, 78, 56))
        cv.ellipse((cx - w * 0.3, y1 - 60, cx + w * 0.3, y1 - 4), fill=col)
    elif kind == "screwdriver":
        cv.rect((cx - w * 0.04, y0 + 6, cx + w * 0.04, y0 + (y1 - y0) * 0.55), fill=col)
        cv.rrect((cx - w * 0.2, y0 + (y1 - y0) * 0.5, cx + w * 0.2, y1 - 6), 12, fill=handle)
    elif kind == "hammer":
        cv.rect((cx - w * 0.07, y0 + 40, cx + w * 0.07, y1 - 6), fill=handle)
        cv.rrect((cx - w * 0.4, y0 + 8, cx + w * 0.4, y0 + 50), 5, fill=col)
    elif kind == "pliers":
        cv.poly([(cx - w * 0.05, y0 + 8), (cx - w * 0.18, y0 + (y1 - y0) * 0.4), (cx - w * 0.06, y0 + (y1 - y0) * 0.42), (cx, y0 + 40)], fill=col)
        cv.poly([(cx + w * 0.05, y0 + 8), (cx + w * 0.18, y0 + (y1 - y0) * 0.4), (cx + w * 0.06, y0 + (y1 - y0) * 0.42), (cx, y0 + 40)], fill=col)
        cv.poly([(cx - w * 0.16, y0 + (y1 - y0) * 0.38), (cx - w * 0.32, y1 - 6), (cx - w * 0.12, y1 - 6), (cx, y0 + (y1 - y0) * 0.5)], fill=handle)
        cv.poly([(cx + w * 0.16, y0 + (y1 - y0) * 0.38), (cx + w * 0.32, y1 - 6), (cx + w * 0.12, y1 - 6), (cx, y0 + (y1 - y0) * 0.5)], fill=handle)
    else:  # tape measure / clamp as a rounded block
        cv.rrect((x0 + 8, y0 + (y1 - y0) * 0.25, x1 - 8, y1 - (y1 - y0) * 0.25), 18, fill=handle)
        cv.rrect((x0 + 18, y0 + (y1 - y0) * 0.35, x1 - 18, y1 - (y1 - y0) * 0.35), 10, fill=col)


def _tool_rack(rng, missing):
    n = rng.randint(4, 6)
    board = rng.choice([(176, 138, 96), (92, 100, 112), (150, 150, 140)])
    cv = rc.Canvas(W, H, bg=board)
    for gy in range(14, H, 28):
        for gx in range(14, W, 28):
            cv.ellipse((gx - 2, gy - 2, gx + 2, gy + 2), fill=rc.shade(board, 0.6))
    sw = (W - 60) / n
    y0, y1 = 110, H - 110
    kinds = rng.sample(["wrench", "screwdriver", "hammer", "pliers", "clamp"], 5)
    ks = [kinds[i % 5] for i in range(n)]
    metal = (170, 174, 182)
    handles = [rc.NAMED_COLORS[c] for c in rng.sample(["red", "blue", "orange", "yellow", "green", "black"], 6)]
    slots: list[Slot] = []
    shadow = rc.shade(board, 0.4)
    for i in range(n):
        x0 = 30 + i * sw + 8
        x1 = 30 + (i + 1) * sw - 8
        slots.append((rc.rect_pts(x0, y0, x1, y1), ks[i]))
        _tool_shape(cv, ks[i], x0 + 5, y0 + 5, x1 + 5, y1 + 5, shadow, shadow, detail=False)  # painted outline
        if i != missing:
            _tool_shape(cv, ks[i], x0, y0, x1, y1, metal, handles[i])
            cv.line([(x0 + (x1 - x0) / 2, y0 - 10), (x0 + (x1 - x0) / 2, y0 + 4)], (60, 60, 60), 3)
    return cv, slots


def _blister_pack(rng, missing):
    rows, cols = rng.choice([(2, 5), (2, 4), (3, 4), (2, 6), (3, 5)])
    bg = rng.choice([(230, 232, 236), (60, 70, 90), (200, 190, 180)])
    cv = rc.Canvas(W, H, bg=bg)
    pad = 40
    bw = W - 2 * pad
    bh = int(bw * rows / cols * 0.62) + 40
    y0 = (H - bh) // 2
    foil = rng.choice([(196, 200, 206), (210, 206, 190), (186, 196, 210)])
    cv.rrect((pad + 6, y0 + 8, pad + bw + 6, y0 + bh + 8), 22, fill=rc.shade(bg, 0.7))
    cv.rrect((pad, y0, pad + bw, y0 + bh), 22, fill=foil, outline=rc.shade(foil, 0.7), width=3)
    cw, ch = bw / cols, (bh - 20) / rows
    capsule = rng.random() < 0.5
    pill_cols = [rc.NAMED_COLORS[c] for c in ("white", "yellow", "red", "orange", "pink", "teal")]
    pc = rng.choice(pill_cols)
    slots: list[Slot] = []
    idx = 0
    for ri in range(rows):
        for ci in range(cols):
            cx, cy = pad + (ci + 0.5) * cw, y0 + 10 + (ri + 0.5) * ch
            rx, ry = (cw * 0.38, ch * 0.3) if capsule else (min(cw, ch) * 0.34,) * 2
            slots.append((rc.circle_pts(cx, cy, 1.0, 4) and [(cx + (rx + 7) * math.cos(2 * math.pi * k / 28), cy + (ry + 7) * math.sin(2 * math.pi * k / 28)) for k in range(28)], "pill"))
            cv.ellipse((cx - rx - 7, cy - ry - 7, cx + rx + 7, cy + ry + 7), fill=rc.shade(foil, 1.12), outline=rc.shade(foil, 0.6), width=2)
            if idx != missing:
                if capsule:
                    cv.rrect((cx - rx, cy - ry * 0.7, cx, cy + ry * 0.7), 14, fill=pc)
                    cv.rrect((cx, cy - ry * 0.7, cx + rx, cy + ry * 0.7), 14, fill=rc.shade(pc, 0.6) if pc != rc.NAMED_COLORS["white"] else (200, 80, 80))
                else:
                    cv.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=pc, outline=rc.shade(pc, 0.7), width=2)
                    cv.line([(cx - rx * 0.6, cy), (cx + rx * 0.6, cy)], rc.shade(pc, 0.75), 2)
            else:
                cv.ellipse((cx - rx * 0.9, cy - ry * 0.9, cx + rx * 0.9, cy + ry * 0.9), fill=rc.shade(foil, 0.88))
            idx += 1
    return cv, slots


_GENERATORS = {
    "bolted_plate": _bolted_plate,
    "parking_lot": _parking_lot,
    "chessboard": _chessboard,
    "egg_carton": _egg_carton,
    "tool_rack": _tool_rack,
    "blister_pack": _blister_pack,
}


# ----------------------------------------------------------------------------- examples


def generate_example(rng: random.Random, image_path: Path, idx: int, split: str, kind: str | None = None, complete: bool | None = None) -> dict[str, Any]:
    kind = kind or rng.choice(list(_GENERATORS))
    complete = (rng.random() < 0.25) if complete is None else complete
    gen = _GENERATORS[kind]
    n_slots = len(gen(random.Random(0), None)[1])  # slot count is layout-dependent; draw once to size
    # re-seed layout deterministically so slot count matches the actual draw
    lay_seed = rng.randrange(1 << 30)
    probe = gen(random.Random(lay_seed), None)[1]
    miss = None if complete else rng.randrange(len(probe))
    cv, slots = gen(random.Random(lay_seed), miss)
    assert len(slots) == len(probe)
    img = rc.add_noise(cv.image(), rng, 2.5)
    img.save(image_path)
    gt: list[dict[str, Any]] = []
    item = "item"
    if miss is not None:
        pts, item = slots[miss]
        gt = [rc.make_instance(pts, W, H, f"missing {item}")]
    else:
        item = slots[rng.randrange(len(slots))][1]
        if kind == "chessboard":
            item = rng.choice(["pawn", "rook", "knight", "bishop", "queen", "king"])
    user_item = item.split()[-1] if kind == "chessboard" and miss is not None and rng.random() < 0.5 else item
    templates = [
        "Highlight the empty spot where the missing {i} should go.",
        "One {i} appears to be absent. Segment the empty slot where it belongs, or return [] if nothing is missing.",
        "Is any {i} missing from this arrangement? Segment the vacant position it should occupy; if the set is complete, return [].",
    ]
    user = rng.choice(templates).format(i=user_item)
    if "[]" not in user:
        user += " If nothing is missing, return []."
    meta = {"scenario": kind, "item": item, "n_slots": len(slots), "missing_index": miss, "negative": miss is None}
    return rc.build_row(task=TASK_NAME, split=split, idx=idx, image_path=str(image_path), system_prompt=SYSTEM_PROMPT,
                        user_text=user, gt=gt, meta=meta)


def generate_split(output_images_dir, num_examples: int, seed: int, split_name: str, sam3_jsonl=None) -> list[dict[str, Any]]:
    out = Path(output_images_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{TASK_NAME}-{split_name}-{seed}")
    kinds = list(_GENERATORS)
    rows = []
    for i in range(num_examples):
        p = out / f"{TASK_NAME}_{split_name}_{seed}_{i:05d}.png"
        rows.append(generate_example(rng, p.resolve(), i, split_name, kind=kinds[i % len(kinds)]))
    return rows


def score_completion(prediction: Any, ground_truth: Any) -> dict[str, float]:
    """Hungarian mask IoU + count + format reward in [0, 1]; correct [] on complete sets = 1.0."""
    return rc.score_polygons(prediction, ground_truth)


def _self_test():
    mod = sys.modules[__name__]
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for k in _GENERATORS:  # every layout renders, both missing and complete
            for comp in (False, True):
                r = generate_example(random.Random(5), Path(td) / f"{k}{comp}.png", 0, "train", kind=k, complete=comp)
                assert (r["ground_truth_json"] == "[]") == comp, k
    rc.generic_self_test(mod)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.self_test:
        _self_test()
    elif a.out:
        for r in generate_split(a.out, a.n, a.seed, "train"):
            print(r["id"], r["meta_json"])
    else:
        ap.print_help()
