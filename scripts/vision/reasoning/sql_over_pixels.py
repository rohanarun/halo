#!/usr/bin/env python3
"""Compositional "SQL-Over-Pixels" segmentation.

Queries compose NOT-negation, ordinals (second-largest / third-leftmost ...), multi-hop spatial
joins ("the largest object left of the second-rightmost circle") and unsatisfiable filters (-> []).
A small deterministic relational query engine evaluates every query over object metadata, so the
ground-truth polygons are exact. Works on BOTH real SAM 3 JSONL rows (class-label objects with
polygons) and richly rendered multi-object scenes (colour x shape x size x position).
Output format: [0, 1000] JSON [{label, box_2d, polygon}].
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

TASK_NAME = "sql_over_pixels"

SYSTEM_PROMPT = (
    "You are a compositional image segmentation assistant that answers SQL-like visual queries "
    "involving negation (not), ordinals (second-largest, third-leftmost) and multi-hop spatial "
    "relations (left of, right of, above, below). Return a JSON list with one object per object "
    "that satisfies the whole query. Each item must have keys 'label', 'box_2d' ([ymin, xmin, "
    "ymax, xmax]) and 'polygon' ([[y, x], ...]) with integer coordinates normalized to [0, 1000]. "
    "If no object satisfies the query, return []."
)

W = H = 640
REL_MARGIN = 30.0  # [0,1000] units; relations/ordinals closer than this are treated as ambiguous
ORD_MARGIN = 20.0
AREA_RATIO = 1.15

SHAPES = ["circle", "square", "triangle", "diamond", "hexagon", "star"]
COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "teal"]

KEYS = ["largest", "smallest", "leftmost", "rightmost", "topmost", "bottommost"]
ORD_WORDS = {1: "", 2: "second-", 3: "third-"}
DIRS = {"left": "to the left of", "right": "to the right of", "above": "above", "below": "below"}
_VOCAB_FALLBACK = {"giraffe", "submarine", "piano", "elephant", "telescope", "zebra", "accordion", "helicopter", "rhinoceros", "microscope", "kayak"}


# ----------------------------------------------------------------------------- query engine


class Obj:
    __slots__ = ("noun", "color", "cx", "cy", "area", "inst")

    def __init__(self, noun, color, inst):
        self.noun, self.color, self.inst = noun, color, inst
        b = inst["box_2d"]
        self.cy, self.cx = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        self.area = max(1.0, rc.polygon_area(inst["polygon"]))


def _filter(objs: list[Obj], spec: dict[str, Any]) -> list[int]:
    out = []
    for i, o in enumerate(objs):
        if spec.get("noun") and o.noun != spec["noun"]:
            continue
        if spec.get("color") and o.color != spec["color"]:
            continue
        if spec.get("not_color") and o.color == spec["not_color"]:
            continue
        if spec.get("not_noun") and o.noun == spec["not_noun"]:
            continue
        out.append(i)
    return out


def _key_value(o: Obj, key: str) -> float:
    return {"largest": -o.area, "smallest": o.area, "leftmost": o.cx, "rightmost": -o.cx, "topmost": o.cy, "bottommost": -o.cy}[key]


def ordinal(objs: list[Obj], idxs: list[int], key: str, k: int):
    """Return (idx|None, valid). valid=False when ties/near-ties make the k-th ambiguous."""
    if not idxs:
        return None, True
    ranked = sorted(idxs, key=lambda i: _key_value(objs[i], key))
    vals = [_key_value(objs[i], key) for i in ranked]
    for a, b in zip(vals[:k], vals[1 : k + 1]):
        if key in ("largest", "smallest"):
            if max(abs(a), abs(b)) / max(1e-6, min(abs(a), abs(b))) < AREA_RATIO:
                return None, False
        elif abs(a - b) < ORD_MARGIN:
            return None, False
    if len(ranked) < k:
        return None, True
    return ranked[k - 1], True


def relation(objs: list[Obj], anchor: int, d: str, cand: list[int]):
    """Objects in `cand` strictly in direction d of anchor. Returns (idxs, valid)."""
    a = objs[anchor]
    out = []
    for i in cand:
        if i == anchor:
            continue
        o = objs[i]
        delta = {"left": a.cx - o.cx, "right": o.cx - a.cx, "above": a.cy - o.cy, "below": o.cy - a.cy}[d]
        if abs(delta) < REL_MARGIN:
            return [], False
        if delta > 0:
            out.append(i)
    return out, True


def _ord_text(key: str, k: int) -> str:
    return f"{ORD_WORDS[k]}{key}"


def _desc(spec: dict[str, Any]) -> str:
    base = f"{spec['color'] + ' ' if spec.get('color') else ''}{spec.get('noun') or 'object'}"
    tail = []
    if spec.get("not_color"):
        tail.append(f"is not {spec['not_color']}")
    if spec.get("not_noun"):
        tail.append(f"is not a {spec['not_noun']}")
    return base + (" that " + " and ".join(tail) if tail else "")


def _rand_spec(rng: random.Random, objs: list[Obj], has_color: bool, allow_neg: bool = True) -> dict[str, Any]:
    o = rng.choice(objs)
    spec: dict[str, Any] = {}
    r = rng.random()
    if has_color:
        if r < 0.35:
            spec["noun"] = o.noun
        elif r < 0.65:
            spec["color"] = o.color
        elif r < 0.85:
            spec["noun"], spec["color"] = o.noun, o.color
    elif r < 0.7:
        spec["noun"] = o.noun
    if allow_neg and has_color and rng.random() < 0.18:
        others = sorted({x.color for x in objs if x.color} - {spec.get("color")})
        if others:
            spec["not_color"] = rng.choice(others)
    return spec


def _anchor(rng: random.Random, objs: list[Obj], has_color: bool):
    """Returns (anchor_idx, text) or None. Either a unique descriptor or an ordinal expression."""
    if rng.random() < 0.5:
        o_idx = rng.randrange(len(objs))
        o = objs[o_idx]
        spec = {"noun": o.noun, "color": o.color} if has_color else {"noun": o.noun}
        if _filter(objs, spec) == [o_idx]:
            return o_idx, f"the {_desc(spec)}"
        if has_color and _filter(objs, {"color": o.color}) == [o_idx]:
            return o_idx, f"the {o.color} object"
        return None
    spec = _rand_spec(rng, objs, has_color, allow_neg=False)
    key, k = rng.choice(KEYS), rng.choice([1, 1, 2, 3])
    idx, valid = ordinal(objs, _filter(objs, spec), key, k)
    if idx is None or not valid:
        return None
    return idx, f"the {_ord_text(key, k)} {_desc(spec)}"


def compose_query(rng: random.Random, objs: list[Obj], has_color: bool):
    """Return (text, selected_idxs, query_type) or None if no valid query found."""
    for _ in range(60):
        r = rng.random()
        if r < 0.22:  # ---- negation
            if has_color and rng.random() < 0.6:
                spec: dict[str, Any] = {"not_color": rng.choice(objs).color}
                if rng.random() < 0.5:
                    spec["noun"] = rng.choice(objs).noun
            else:
                spec = {"not_noun": rng.choice(objs).noun}
                if has_color and rng.random() < 0.4:
                    spec["color"] = rng.choice(objs).color
            sel = _filter(objs, spec)
            if not sel:
                continue
            return f"every {_desc(spec)}", sel, "negation"
        elif r < 0.50:  # ---- ordinal
            spec = _rand_spec(rng, objs, has_color)
            key, k = rng.choice(KEYS), rng.choice([1, 2, 2, 3, 3])
            idxs = _filter(objs, spec)
            if len(idxs) < k:
                continue
            idx, valid = ordinal(objs, idxs, key, k)
            if idx is None or not valid:
                continue
            return f"the {_ord_text(key, k)} {_desc(spec)}", [idx], "ordinal"
        elif r < 0.85:  # ---- multi-hop spatial join
            anc = _anchor(rng, objs, has_color)
            if anc is None:
                continue
            a_idx, a_text = anc
            d = rng.choice(list(DIRS))
            spec = _rand_spec(rng, objs, has_color) if rng.random() < 0.6 else {}
            sel, valid = relation(objs, a_idx, d, _filter(objs, spec))
            if not valid or not sel:
                continue
            if rng.random() < 0.45 and len(sel) >= 2:  # extra hop: ordinal over the join result
                key, k = rng.choice(KEYS), rng.choice([1, 2])
                idx, v2 = ordinal(objs, sel, key, k)
                if idx is None or not v2:
                    continue
                return f"the {_ord_text(key, k)} {_desc(spec)} {DIRS[d]} {a_text}", [idx], "join_ordinal"
            return f"every {_desc(spec)} {DIRS[d]} {a_text}", sel, "join"
        else:  # ---- unsatisfiable
            mode = rng.choice(["missing_combo", "ord_overflow", "self_extreme", "contradiction"])
            if mode == "missing_combo":
                if has_color:
                    present = {(o.noun, o.color) for o in objs}
                    combos = [(n, c) for n in SHAPES for c in COLORS if (n, c) not in present]
                    if not combos:
                        continue
                    n, c = rng.choice(combos)
                    return f"every {c} {n}", [], "unsat"
                pool = sorted(_VOCAB_FALLBACK - {o.noun for o in objs})
                return f"every {rng.choice(pool)}", [], "unsat"
            if mode == "ord_overflow":
                spec = _rand_spec(rng, objs, has_color, allow_neg=False)
                if len(_filter(objs, spec)) >= 3:
                    continue
                return f"the {_ord_text(rng.choice(KEYS), 3)} {_desc(spec)}", [], "unsat"
            if mode == "self_extreme":
                key = rng.choice(["leftmost", "rightmost", "topmost", "bottommost"])
                idx, valid = ordinal(objs, list(range(len(objs))), key, 1)
                if idx is None or not valid:
                    continue
                d = {"leftmost": "left", "rightmost": "right", "topmost": "above", "bottommost": "below"}[key]
                sel, v = relation(objs, idx, d, list(range(len(objs))))
                if not v or sel:
                    continue
                return f"every object {DIRS[d]} the {key} object", [], "unsat"
            o = rng.choice(objs)
            if has_color:
                return f"every {o.color} object that is not {o.color}", [], "unsat"
            return f"every {o.noun} that is not a {o.noun}", [], "unsat"
    return None


def _gt_from(objs: list[Obj], sel: list[int]) -> list[dict[str, Any]]:
    out = [{"label": objs[i].inst["label"], "box_2d": objs[i].inst["box_2d"], "polygon": objs[i].inst["polygon"]} for i in sel]
    return rc.sort_instances(out)


# ----------------------------------------------------------------------------- rendered scenes


def _shape_pts(shape: str, cx: float, cy: float, r: float, rot: float):
    if shape == "circle":
        return rc.circle_pts(cx, cy, r, 40)
    if shape == "diamond":
        return [(cx, cy - r * 1.3), (cx + r * 0.85, cy), (cx, cy + r * 1.3), (cx - r * 0.85, cy)]
    if shape == "star":
        pts = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5 + rot
            rad = r * 1.3 if k % 2 == 0 else r * 0.55
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
        return pts
    n, rr, off = {"square": (4, r * 1.2, math.pi / 4), "triangle": (3, r * 1.25, -math.pi / 2), "hexagon": (6, r * 1.08, 0.0)}[shape]
    return [(cx + rr * math.cos(off + rot + 2 * math.pi * k / n), cy + rr * math.sin(off + rot + 2 * math.pi * k / n)) for k in range(n)]


def render_scene(rng: random.Random, image_path: Path) -> list[Obj]:
    n = rng.randint(5, 9)
    placed: list[tuple[float, float, float]] = []
    for _ in range(300):
        radii = [22 * (1.13 ** k) * rng.uniform(0.97, 1.03) for k in range(n)]
        rng.shuffle(radii)
        placed = []
        ok = True
        for r in radii:
            for _t in range(200):
                cx, cy = rng.uniform(r * 1.3 + 18, W - r * 1.3 - 18), rng.uniform(r * 1.3 + 18, H - r * 1.3 - 18)
                if all(math.hypot(cx - px, cy - py) >= (r + pr) * 1.3 + 12 and abs(cx - px) >= 28 and abs(cy - py) >= 28 for px, py, pr in placed):
                    placed.append((cx, cy, r))
                    break
            else:
                ok = False
                break
        if ok:
            break
    else:
        raise RuntimeError("scene placement failed")
    bg = tuple(rng.randint(214, 244) for _ in range(3))
    cv = rc.Canvas(W, H, bg=bg)
    cv.vgradient((0, 0, W, H), rc.shade(bg, 1.1), rc.shade(bg, 0.88))
    for _ in range(rng.randint(0, 25)):  # faint texture
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        cv.ellipse((x, y, x + 3, y + 3), fill=rc.shade(bg, 0.85))
    palette = rng.sample(COLORS, rng.randint(3, 6))
    objs: list[Obj] = []
    taken: set[tuple[str, str]] = set()
    for cx, cy, r in placed:
        shape, color = rng.choice(SHAPES), rng.choice(palette)
        for _t in range(20):  # keep (shape, colour) combos mostly unique so "the red circle" anchors exist
            shape, color = rng.choice(SHAPES), rng.choice(palette)
            if (shape, color) not in taken or rng.random() < 0.2:
                break
        taken.add((shape, color))
        pts = _shape_pts(shape, cx, cy, r, rng.uniform(0, math.pi / 3))
        pts = [(max(1.0, min(W - 1.0, x)), max(1.0, min(H - 1.0, y))) for x, y in pts]
        col = rc.NAMED_COLORS[color]
        cv.poly([(x + 4, y + 5) for x, y in pts], fill=rc.shade(bg, 0.7))
        cv.poly(pts, fill=col, outline=rc.shade(col, 0.55))
        if shape != "star":
            cv.poly(_shape_pts(shape, cx - r * 0.12, cy - r * 0.12, r * 0.5, 0.0), fill=rc.shade(col, 1.18))
        objs.append(Obj(shape, color, rc.make_instance(pts, W, H, f"{color} {shape}")))
    rc.add_noise(cv.image(), rng, 2.5).save(image_path)
    return objs


# ----------------------------------------------------------------------------- SAM 3 rows


def load_sam3_objects(paths) -> list[tuple[str, list[Obj]]]:
    if paths is None:
        return []
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: list[tuple[str, list[Obj]]] = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            print(f"[{TASK_NAME}] WARNING: sam3 jsonl not found: {p}", file=sys.stderr)
            continue
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    gt = row.get("ground_truth")
                    if gt is None:
                        gt = json.loads(row["ground_truth_json"])
                    imgs = row.get("images") or [row["image_path"]]
                    insts = [
                        {"label": str(g["label"]), "box_2d": [int(v) for v in g["box_2d"]], "polygon": [[int(a), int(b)] for a, b in g["polygon"]]}
                        for g in gt
                        if len(g.get("polygon", [])) >= 3
                    ]
                except Exception:  # noqa: BLE001
                    continue
                if 3 <= len(insts) <= 14:
                    out.append((str(imgs[0]), [Obj(i["label"].lower(), None, i) for i in insts]))
    return out


# ----------------------------------------------------------------------------- split generation

_TEMPLATES = [
    "Segment {q}.",
    "Find {q} and segment it. If nothing matches, return [].",
    "Query: select {q}. Return the masks, or [] if the query is unsatisfiable.",
]


def _row(rng, split, idx, image_path, objs, has_color, source):
    q = compose_query(rng, objs, has_color)
    if q is None:
        return None
    text, sel, qtype = q
    gt = _gt_from(objs, sel)
    user = rng.choice(_TEMPLATES).format(q=text)
    meta = {"source": source, "query_type": qtype, "query": text, "n_objects": len(objs), "n_selected": len(gt), "negative": not gt}
    return rc.build_row(task=TASK_NAME, split=split, idx=idx, image_path=image_path, system_prompt=SYSTEM_PROMPT,
                        user_text=user, gt=gt, meta=meta)


def generate_split(output_images_dir, num_examples: int, seed: int, split_name: str, sam3_jsonl=None) -> list[dict[str, Any]]:
    out = Path(output_images_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{TASK_NAME}-{split_name}-{seed}")
    rows: list[dict[str, Any]] = []
    sam = load_sam3_objects(sam3_jsonl)
    if sam:
        rng.shuffle(sam)
        target = num_examples // 2
        attempts, j = 0, 0
        while len(rows) < target and attempts < target * 8 + 20:
            path, objs = sam[j % len(sam)]
            j += 1
            attempts += 1
            r = _row(rng, split_name, len(rows), path, objs, False, "sam3")
            if r is not None:
                rows.append(r)
    k = 0
    while len(rows) < num_examples:
        p = (out / f"{TASK_NAME}_{split_name}_{seed}_{k:05d}.png").resolve()
        k += 1
        objs = render_scene(rng, p)
        r = _row(rng, split_name, len(rows), str(p), objs, True, "rendered")
        if r is not None:
            rows.append(r)
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"{TASK_NAME}_{split_name}_{i:05d}"
    return rows


def score_completion(prediction: Any, ground_truth: Any) -> dict[str, float]:
    """Hungarian mask IoU + count + format reward in [0, 1]; correct [] on unsatisfiable queries = 1.0."""
    return rc.score_polygons(prediction, ground_truth)


def _mk(noun, color, cx, cy, half):
    pts = rc.rect_pts(cx - half, cy - half, cx + half, cy + half)
    inst = {"label": f"{color} {noun}", "box_2d": [cy - half, cx - half, cy + half, cx + half], "polygon": [[y, x] for x, y in pts]}
    return Obj(noun, color, inst)


def _self_test():
    import tempfile
    objs = [_mk("circle", "red", 100, 500, 40), _mk("square", "blue", 300, 300, 60), _mk("circle", "green", 500, 700, 90),
            _mk("circle", "red", 800, 200, 120)]
    assert ordinal(objs, [0, 2, 3], "largest", 2) == (2, True)
    assert ordinal(objs, [0, 1, 2, 3], "leftmost", 3) == (2, True)
    assert _filter(objs, {"noun": "circle", "not_color": "red"}) == [2]
    assert relation(objs, 1, "right", list(range(4)))[0] == [2, 3]
    assert relation(objs, 1, "left", list(range(4)))[0] == [0]
    assert ordinal(objs, [0, 1, 2, 3], "leftmost", 5) == (None, True)
    rng = random.Random(1)
    kinds = set()
    for _ in range(400):
        q = compose_query(rng, objs, True)
        if q:
            kinds.add(q[2])
    assert {"negation", "ordinal", "join", "unsat"} <= kinds, kinds
    with tempfile.TemporaryDirectory() as td:  # SAM3-style rows: fake jsonl whose images are rendered scenes
        rrng = random.Random(9)
        lines = []
        for i in range(8):
            ip = Path(td) / f"s{i}.png"
            os_ = render_scene(rrng, ip)
            gt = [{"label": o.noun, "box_2d": o.inst["box_2d"], "polygon": o.inst["polygon"]} for o in os_]
            lines.append(json.dumps({"images": [str(ip)], "ground_truth_json": json.dumps(gt)}))
        (Path(td) / "sam.jsonl").write_text("\n".join(lines))
        rows = generate_split(Path(td) / "o", 20, 3, "val", sam3_jsonl=str(Path(td) / "sam.jsonl"))
        srcs = [json.loads(r["meta_json"])["source"] for r in rows]
        assert srcs.count("sam3") >= 8 and srcs.count("rendered") >= 8, srcs
        assert len(generate_split(Path(td) / "o2", 5, 3, "val", sam3_jsonl="/nonexistent.jsonl")) == 5
    rc.generic_self_test(sys.modules[__name__])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sam3-jsonl", default=None)
    a = ap.parse_args()
    if a.self_test:
        _self_test()
    elif a.out:
        for r in generate_split(a.out, a.n, a.seed, "train", a.sam3_jsonl):
            print(r["messages"][1]["content"], "->", len(json.loads(r["ground_truth_json"])))
    else:
        ap.print_help()
