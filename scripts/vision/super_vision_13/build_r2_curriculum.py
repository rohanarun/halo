#!/usr/bin/env python3
"""Build the targeted hard-task upsampled Round-2 Super-Vision 13-task training curriculum.

Reads `/mnt/halo/data/super_vision_13/train.jsonl` (and `val.jsonl` for 0-overlap verification)
and writes `/mnt/halo/data/super_vision_13_r2/train.jsonl` (+ `summary.json`) with the exact
Round-2 sampling recipe:
  - `referring_seg`:          3.0x positive rows; negatives (`[]`) capped to <= 15% of task rows
  - `open_vocab_seg`:         3.0x positive rows; negatives (`[]`) capped to <= 15% of task rows
  - `video_tracking`:         3.0x all rows
  - `gaze_intent`:            2.5x all rows
  - `causal_hazard`:          2.5x all rows (balanced positive hazards + safe `[]` negatives)
  - `pose_keypoints`:         2.0x all rows
  - `depth_3d`:               2.0x all rows
  - `sql_over_pixels`:        2.0x all rows
  - `gui_grounding`:          1.0x replay
  - `doc_ocr_diagram`:        1.0x replay
  - `counterfactual_physics`: 1.0x replay
  - `meaningful_absence`:     1.0x replay
  - `pointing_count`:         1.0x replay

Usage:
  Local self-test:
    python3 scripts/vision/super_vision_13/build_r2_curriculum.py --self-test

  Modal (builds directly on volume `halo-gemma4-seg` at `/mnt/halo` and commits):
    MODAL_PROFILE=rohan-95788 /Users/rohanarun/Library/Python/3.9/bin/uv run --no-project --with modal \
      modal run scripts/vision/super_vision_13/build_r2_curriculum.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

ROW_KEYS: tuple[str, ...] = ("id", "task", "split", "images", "messages", "ground_truth_json", "meta_json")

ALL_TASKS: tuple[str, ...] = (
    "open_vocab_seg",
    "referring_seg",
    "pointing_count",
    "pose_keypoints",
    "gui_grounding",
    "depth_3d",
    "doc_ocr_diagram",
    "video_tracking",
    "counterfactual_physics",
    "meaningful_absence",
    "sql_over_pixels",
    "gaze_intent",
    "causal_hazard",
)

# Exact Round-2 sampling recipe
TASK_MULTIPLIERS: dict[str, float] = {
    "referring_seg": 3.0,
    "open_vocab_seg": 3.0,
    "video_tracking": 3.0,
    "gaze_intent": 2.5,
    "causal_hazard": 2.5,
    "pose_keypoints": 2.0,
    "depth_3d": 2.0,
    "sql_over_pixels": 2.0,
    "gui_grounding": 1.0,
    "doc_ocr_diagram": 1.0,
    "counterfactual_physics": 1.0,
    "meaningful_absence": 1.0,
    "pointing_count": 1.0,
}

# Tasks where positive rows are upsampled and empty `[]` negatives are capped to <= 15% of task total
NEG_CAP_TASKS: dict[str, float] = {
    "referring_seg": 0.15,
    "open_vocab_seg": 0.15,
}

# Tasks where positive and empty `[]` negative buckets are upsampled separately to preserve balance
BALANCED_UPSAMPLE_TASKS: frozenset[str] = frozenset({"causal_hazard"})

DEFAULT_TRAIN_IN = Path("/mnt/halo/data/super_vision_13/train.jsonl")
DEFAULT_VAL_IN = Path("/mnt/halo/data/super_vision_13/val.jsonl")
DEFAULT_TRAIN_OUT = Path("/mnt/halo/data/super_vision_13_r2/train.jsonl")
DEFAULT_SEED = 2026

VOLUME_NAME = "halo-gemma4-seg"
MOUNT_ROOT = "/mnt/halo"


# ---------------------------------------------------------------------------
# Core curriculum construction
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(obj)
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_empty_gt(row: dict[str, Any]) -> bool:
    """Return True iff the row's ground truth is an empty JSON list `[]`."""
    raw = row.get("ground_truth_json")
    if raw is None:
        msgs = row.get("messages") or []
        if msgs and msgs[-1].get("role") == "assistant":
            raw = msgs[-1].get("content")
    if isinstance(raw, str):
        s = raw.strip()
        if s == "[]":
            return True
        try:
            obj = json.loads(s)
        except (TypeError, json.JSONDecodeError):
            return False
    else:
        obj = raw
    return isinstance(obj, list) and len(obj) == 0


def _clone_row(row: dict[str, Any], copy_idx: int) -> dict[str, Any]:
    """Return an Arrow-uniform copy of `row`, disambiguating `id` for repeated copies."""
    orig_id = str(row["id"])
    new_id = orig_id if copy_idx == 0 else f"{orig_id}__r2c{copy_idx}"
    out = OrderedDict()
    for k in ROW_KEYS:
        if k == "id":
            out[k] = new_id
        elif k in row:
            out[k] = row[k]
    for k, v in row.items():
        if k not in out:
            out[k] = v
    return out


def _upsample_bucket(rows: list[dict[str, Any]], factor: float, rng: random.Random) -> list[dict[str, Any]]:
    """Deterministically upsample `rows` by `factor` (>= 0), preserving unique IDs across copies."""
    if not rows or factor <= 0:
        return []
    # Sort by id first so sampling is invariant to input ordering
    ordered = sorted(rows, key=lambda r: str(r["id"]))
    whole = int(math.floor(factor))
    rem = factor - whole
    extra_count = int(round(rem * len(ordered)))

    out: list[dict[str, Any]] = []
    for copy_idx in range(whole):
        for r in ordered:
            out.append(_clone_row(r, copy_idx))
    if extra_count > 0:
        picked = rng.sample(ordered, min(extra_count, len(ordered)))
        for r in picked:
            out.append(_clone_row(r, whole))
    return out


def build_curriculum(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply the Round-2 hard-task upsampling recipe and verify 0 ID overlap with `val_rows`."""
    val_ids: set[str] = {str(r["id"]) for r in val_rows}
    train_base_ids: set[str] = {str(r["id"]) for r in train_rows}

    base_overlap = train_base_ids & val_ids
    if base_overlap:
        raise ValueError(f"Input train/val ID overlap detected ({len(base_overlap)}): {sorted(base_overlap)[:5]}")

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        task = str(r["task"])
        if task not in TASK_MULTIPLIERS:
            raise ValueError(f"Unknown task in train set: {task!r}")
        by_task[task].append(r)

    rng = random.Random(seed)
    out_rows: list[dict[str, Any]] = []
    per_task_stats: dict[str, dict[str, Any]] = {}

    for task in ALL_TASKS:
        rows = by_task.get(task, [])
        mult = TASK_MULTIPLIERS[task]
        pos_rows = [r for r in rows if not is_empty_gt(r)]
        neg_rows = [r for r in rows if is_empty_gt(r)]

        if task in NEG_CAP_TASKS:
            max_neg_frac = NEG_CAP_TASKS[task]
            sampled_pos = _upsample_bucket(pos_rows, mult, rng)
            if sampled_pos:
                max_neg = int(math.floor(len(sampled_pos) * max_neg_frac / (1.0 - max_neg_frac)))
            else:
                max_neg = 0
            if max_neg > 0 and neg_rows:
                ordered_neg = sorted(neg_rows, key=lambda r: str(r["id"]))
                if len(ordered_neg) <= max_neg:
                    sampled_neg = [_clone_row(r, 0) for r in ordered_neg]
                else:
                    sampled_neg = [_clone_row(r, 0) for r in rng.sample(ordered_neg, max_neg)]
            else:
                sampled_neg = []
            task_out = sampled_pos + sampled_neg
        elif task in BALANCED_UPSAMPLE_TASKS:
            sampled_pos = _upsample_bucket(pos_rows, mult, rng)
            sampled_neg = _upsample_bucket(neg_rows, mult, rng)
            task_out = sampled_pos + sampled_neg
        else:
            task_out = _upsample_bucket(rows, mult, rng)
            sampled_pos = [r for r in task_out if not is_empty_gt(r)]
            sampled_neg = [r for r in task_out if is_empty_gt(r)]

        out_rows.extend(task_out)
        n_out = len(task_out)
        n_pos_out = len(sampled_pos)
        n_neg_out = len(sampled_neg)
        neg_ratio = (n_neg_out / n_out) if n_out else 0.0
        if task in NEG_CAP_TASKS and n_out > 0:
            assert neg_ratio <= NEG_CAP_TASKS[task] + 1e-9, (
                f"{task}: negative ratio {neg_ratio:.4f} exceeds cap {NEG_CAP_TASKS[task]}"
            )
        per_task_stats[task] = {
            "multiplier": mult,
            "in_total": len(rows),
            "in_pos": len(pos_rows),
            "in_neg": len(neg_rows),
            "out_total": n_out,
            "out_pos": n_pos_out,
            "out_neg": n_neg_out,
            "out_neg_ratio": round(neg_ratio, 4),
        }

    # Deterministic global shuffle
    rng.shuffle(out_rows)

    # Strict verification: unique output IDs, uniform schema, 0 overlap with val IDs
    out_ids: set[str] = set()
    out_base_ids: set[str] = set()
    for r in out_rows:
        rid = str(r["id"])
        assert rid not in out_ids, f"duplicate output id {rid}"
        out_ids.add(rid)
        base_id = rid.split("__r2c", 1)[0]
        out_base_ids.add(base_id)
        assert tuple(r.keys())[: len(ROW_KEYS)] == ROW_KEYS, f"unexpected keys in {rid}: {tuple(r.keys())}"

    overlap_exact = out_ids & val_ids
    overlap_base = out_base_ids & val_ids
    assert not overlap_exact and not overlap_base, (
        f"val ID overlap detected: exact={len(overlap_exact)}, base={len(overlap_base)}"
    )

    summary = {
        "seed": seed,
        "in_train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "out_train_rows": len(out_rows),
        "val_id_overlap_exact": len(overlap_exact),
        "val_id_overlap_base": len(overlap_base),
        "per_task_counts": {t: per_task_stats[t]["out_total"] for t in ALL_TASKS},
        "per_task_detail": per_task_stats,
    }
    return out_rows, summary


def build_r2_files(
    train_in: Path = DEFAULT_TRAIN_IN,
    val_in: Path = DEFAULT_VAL_IN,
    train_out: Path = DEFAULT_TRAIN_OUT,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    train_rows = read_jsonl(train_in)
    val_rows = read_jsonl(val_in)
    out_rows, summary = build_curriculum(train_rows, val_rows, seed=seed)
    write_jsonl(out_rows, train_out)
    summary_path = train_out.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[r2-curriculum] {summary['in_train_rows']} -> {summary['out_train_rows']} rows "
        f"(seed={seed}, val_overlap={summary['val_id_overlap_exact']}/{summary['val_id_overlap_base']}) "
        f"-> {train_out}"
    )
    print(f"{'Task':26s} {'Mult':>5s} {'In(P/N)':>13s} {'Out(P/N)':>15s} {'Neg%':>7s}")
    for task in ALL_TASKS:
        d = summary["per_task_detail"][task]
        in_str = f"{d['in_total']}({d['in_pos']}/{d['in_neg']})"
        out_str = f"{d['out_total']}({d['out_pos']}/{d['out_neg']})"
        print(f"{task:26s} {d['multiplier']:5.1f} {in_str:>13s} {out_str:>15s} {d['out_neg_ratio']*100:6.1f}%")
    return summary


# ---------------------------------------------------------------------------
# Offline self-test
# ---------------------------------------------------------------------------


def _make_row(row_id: str, task: str, split: str, empty: bool) -> dict[str, Any]:
    gt = "[]" if empty else json.dumps([{"label": "obj", "box_2d": [10, 10, 50, 50]}], separators=(",", ":"))
    return OrderedDict(
        [
            ("id", row_id),
            ("task", task),
            ("split", split),
            ("images", ["/tmp/a.png", "/tmp/b.png"] if task == "video_tracking" else ["/tmp/a.png"]),
            (
                "messages",
                [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"prompt {row_id}"},
                    {"role": "assistant", "content": gt},
                ],
            ),
            ("ground_truth_json", gt),
            ("meta_json", "{}"),
        ]
    )


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        train_rows: list[dict[str, Any]] = []
        val_rows: list[dict[str, Any]] = []

        for task in ALL_TASKS:
            # 20 train rows per task; for seg & causal_hazard make 10 pos + 10 neg (50% empty)
            for i in range(20):
                empty = (task in ("referring_seg", "open_vocab_seg", "causal_hazard")) and (i >= 10)
                train_rows.append(_make_row(f"{task}_tr_{i:02d}", task, "train", empty=empty))
            for i in range(4):
                val_rows.append(_make_row(f"{task}_va_{i:02d}", task, "val", empty=(i % 2 == 1)))

        tr_in = td_p / "train.jsonl"
        va_in = td_p / "val.jsonl"
        tr_out = td_p / "r2" / "train.jsonl"
        write_jsonl(train_rows, tr_in)
        write_jsonl(val_rows, va_in)

        s1 = build_r2_files(tr_in, va_in, tr_out, seed=DEFAULT_SEED)
        raw1 = tr_out.read_text(encoding="utf-8")
        s2 = build_r2_files(tr_in, va_in, tr_out, seed=DEFAULT_SEED)
        raw2 = tr_out.read_text(encoding="utf-8")
        assert raw1 == raw2, "build_r2_files is not deterministic"
        assert s1 == s2

        # Check negative cap <= 15% and 3x positives for referring_seg & open_vocab_seg
        for seg_task in ("referring_seg", "open_vocab_seg"):
            d = s1["per_task_detail"][seg_task]
            assert d["out_pos"] == 30, d
            assert d["out_neg"] == 5, d  # floor(30 * 0.15 / 0.85) = 5 -> 5/35 = 14.29% <= 15%
            assert d["out_neg_ratio"] <= 0.15

        # Check 3x video_tracking, 2.5x gaze_intent & balanced causal_hazard, 2x pose/depth/sql, 1x replay
        assert s1["per_task_counts"]["video_tracking"] == 60
        assert s1["per_task_counts"]["gaze_intent"] == 50
        ch = s1["per_task_detail"]["causal_hazard"]
        assert ch["out_pos"] == 25 and ch["out_neg"] == 25 and ch["out_total"] == 50, ch
        for t in ("pose_keypoints", "depth_3d", "sql_over_pixels"):
            assert s1["per_task_counts"][t] == 40, (t, s1["per_task_counts"][t])
        for t in ("gui_grounding", "doc_ocr_diagram", "counterfactual_physics", "meaningful_absence", "pointing_count"):
            assert s1["per_task_counts"][t] == 20, (t, s1["per_task_counts"][t])

        # Check 0 overlap enforcement catches leaked ID
        leaked_val = val_rows + [_make_row("referring_seg_tr_00", "referring_seg", "val", empty=False)]
        try:
            build_curriculum(train_rows, leaked_val, seed=DEFAULT_SEED)
            raise AssertionError("Expected overlap ValueError")
        except ValueError:
            pass

    print("[build_r2_curriculum] self-test OK (all 13 tasks, <=15% neg cap, balanced causal_hazard, determinism, 0-overlap)")


# ---------------------------------------------------------------------------
# Modal entrypoint (optional import so local --self-test needs no modal pkg)
# ---------------------------------------------------------------------------

try:
    import modal

    os.environ.setdefault("MODAL_PROFILE", "rohan-95788")
    app = modal.App("halo-sv13-r2-curriculum")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    cpu_image = modal.Image.debian_slim(python_version="3.11")

    @app.function(
        image=cpu_image,
        volumes={MOUNT_ROOT: volume},
        timeout=600,
    )
    def build_r2_remote(
        train_in: str = str(DEFAULT_TRAIN_IN),
        val_in: str = str(DEFAULT_VAL_IN),
        train_out: str = str(DEFAULT_TRAIN_OUT),
        seed: int = DEFAULT_SEED,
    ) -> dict[str, Any]:
        volume.reload()
        summary = build_r2_files(Path(train_in), Path(val_in), Path(train_out), seed=seed)
        volume.commit()
        print("[r2-curriculum] Modal volume committed.", flush=True)
        return summary

    @app.local_entrypoint()
    def modal_main(
        train_in: str = str(DEFAULT_TRAIN_IN),
        val_in: str = str(DEFAULT_VAL_IN),
        train_out: str = str(DEFAULT_TRAIN_OUT),
        seed: int = DEFAULT_SEED,
    ) -> None:
        summary = build_r2_remote.remote(train_in=train_in, val_in=val_in, train_out=train_out, seed=seed)
        print("\n=== R2 CURRICULUM SUMMARY JSON ===")
        print(json.dumps(summary, indent=2))

except ImportError:
    modal = None  # type: ignore[assignment]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-in", type=Path, default=DEFAULT_TRAIN_IN)
    ap.add_argument("--val-in", type=Path, default=DEFAULT_VAL_IN)
    ap.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--self-test", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    build_r2_files(args.train_in, args.val_in, args.train_out, seed=args.seed)


if __name__ == "__main__":
    main()
