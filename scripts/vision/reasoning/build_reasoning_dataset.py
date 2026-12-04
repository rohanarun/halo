#!/usr/bin/env python3
"""
Build the Super-Vision v2 reasoning dataset in exact Halo VLM SFT format.

Per task: 350 train + 10 held-out val (disjoint seeds) for the 5 reasoning tasks
(counterfactual_physics, meaningful_absence, sql_over_pixels, gaze_intent, causal_hazard), plus 250
`open_vocab_seg` replay rows (SAM 3 JSONL, anti-forgetting) -> ~2,000 train / 50 val.

Rows: {id, task, split, images: [path], messages: [system, user, assistant] (pure strings, no <image> tags),
       ground_truth_json, meta_json}. Written to <output-dir>/train.jsonl and val.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vision import reasoning  # noqa: E402

REASONING_TASKS = reasoning.REASONING_TASKS
OPEN_VOCAB = "open_vocab_seg"
ALL_TASKS = (*REASONING_TASKS, OPEN_VOCAB)
ROW_KEYS = {"id", "task", "split", "images", "messages", "ground_truth_json", "meta_json"}

TRAIN_SEED_BASE = 1_000
VAL_SEED_BASE = 7_000_003  # disjoint from every train seed (train seeds < 1_000 + 1_000 * 16)


def task_seed(base_seed: int, task_index: int, split: str) -> int:
    off = TRAIN_SEED_BASE if split == "train" else VAL_SEED_BASE
    return base_seed + off + 1000 * task_index


def normalize_row(row: dict[str, Any], task: str, split: str) -> dict[str, Any]:
    """Coerce a module row to the strict Arrow-uniform Halo VLM SFT schema."""
    msgs = []
    for m in row["messages"]:
        c = m["content"]
        if not isinstance(c, str):
            raise ValueError(f"non-string message content in {row.get('id')}")
        msgs.append({"role": str(m["role"]), "content": c.replace("<image>", "").strip()})
    gt = row.get("ground_truth_json")
    if not isinstance(gt, str):
        gt = json.dumps(row.get("ground_truth", []), separators=(",", ":"))
    msgs[-1]["content"] = gt
    meta = row.get("meta_json")
    if not isinstance(meta, str):
        meta = json.dumps(row.get("meta", {}), separators=(",", ":"), sort_keys=True)
    return {
        "id": str(row["id"]),
        "task": task,
        "split": split,
        "images": [str(p) for p in row["images"]],
        "messages": msgs,
        "ground_truth_json": gt,
        "meta_json": meta,
    }


def validate_rows(rows: list[dict[str, Any]], *, check_gt_score: bool = True) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    seen: set[str] = set()
    for r in rows:
        assert set(r.keys()) == ROW_KEYS, f"bad keys {sorted(r.keys())} in {r.get('id')}"
        assert r["id"] not in seen, f"duplicate id {r['id']}"
        seen.add(r["id"])
        assert r["task"] in ALL_TASKS, r["task"]
        counts[r["task"]] += 1
        assert isinstance(r["images"], list) and len(r["images"]) >= 1
        for p in r["images"]:
            assert Path(p).exists(), f"missing image {p}"
        assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
        for m in r["messages"]:
            assert isinstance(m["content"], str) and m["content"], f"empty content {r['id']}"
            assert "<image>" not in m["content"], f"<image> tag in {r['id']}"
        assert r["messages"][2]["content"] == r["ground_truth_json"]
        if check_gt_score:
            res = reasoning.score_reasoning_completion(r["task"], r["ground_truth_json"], r["ground_truth_json"])
            assert res["reward"] > 0.99, f"GT self-score {res} for {r['id']}"
    return dict(counts)


def build_open_vocab_replay(sam3_jsonl: Path | None, openimages_dir: Path | None, split: str, n: int, seed: int) -> list[dict[str, Any]]:
    if n <= 0 or sam3_jsonl is None or not Path(sam3_jsonl).exists():
        if n > 0:
            print(f"[warn] no SAM3 JSONL for {split}; skipping {n} open_vocab_seg replay rows")
        return []
    from scripts.vision import build_multitask_dataset as bmd

    sam3_rows = bmd._load_sam3_rows(Path(sam3_jsonl), openimages_dir=openimages_dir, split=split)
    rows = bmd.build_open_vocab_seg_split(sam3_rows, split=split, target_count=n, seed=seed)
    return [normalize_row(r, OPEN_VOCAB, split) for r in rows]


def build_all(
    output_dir: Path,
    *,
    train_per_task: int,
    val_per_task: int,
    train_open_vocab: int,
    val_open_vocab: int,
    sam3_train: Path | None,
    sam3_val: Path | None,
    openimages_dir: Path | None,
    seed: int = 42,
    strict: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    modules = reasoning.load_task_modules(strict=strict)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    used_seeds: dict[str, set[int]] = {"train": set(), "val": set()}
    for ti, task in enumerate(REASONING_TASKS):
        if task not in modules:
            print(f"[warn] module {task} missing; skipped")
            continue
        mod = modules[task]
        for split, n, sam in (("train", train_per_task, sam3_train), ("val", val_per_task, sam3_val)):
            s = task_seed(seed, ti, split)
            used_seeds[split].add(s)
            raw = mod.generate_split(images_dir, n, s, split, sam3_jsonl=str(sam) if sam else None)
            rows = [normalize_row(r, task, split) for r in raw]
            (train_rows if split == "train" else val_rows).extend(rows)
            print(f"[{task}/{split}] {len(rows)} rows (seed={s})")
    assert not (used_seeds["train"] & used_seeds["val"]), "train/val seeds overlap"

    train_rows += build_open_vocab_replay(sam3_train, openimages_dir, "train", train_open_vocab, seed + 11)
    val_rows += build_open_vocab_replay(sam3_val, openimages_dir, "val", val_open_vocab, seed + 12)

    rng = random.Random(seed)
    rng.shuffle(train_rows)
    # val stays grouped by task so --max-per-task takes a stable prefix
    val_rows.sort(key=lambda r: (ALL_TASKS.index(r["task"]), r["id"]))

    train_imgs = {p for r in train_rows for p in r["images"]}
    val_imgs = {p for r in val_rows for p in r["images"]}
    assert not (train_imgs & val_imgs), "train/val image overlap"
    tr_counts = validate_rows(train_rows)
    va_counts = validate_rows(val_rows)

    for name, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with (output_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_per_task": tr_counts,
        "val_per_task": va_counts,
        "seed": seed,
        "images_dir": str(images_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return train_rows, val_rows


def run_self_test() -> None:
    from scripts.vision import build_multitask_dataset as bmd

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sam_tr = bmd._make_offline_sam3_fixture(tmp, "train", n_images=6, seed=101)
        sam_va = bmd._make_offline_sam3_fixture(tmp, "val", n_images=4, seed=202)
        tr, va = build_all(
            tmp / "out",
            train_per_task=4,
            val_per_task=2,
            train_open_vocab=4,
            val_open_vocab=2,
            sam3_train=sam_tr,
            sam3_val=sam_va,
            openimages_dir=None,
            seed=3,
            strict=False,
        )
        present = {r["task"] for r in tr}
        assert {"gaze_intent", "causal_hazard"} <= present, present
        assert OPEN_VOCAB in present, present
        assert {r["task"] for r in va} == present
        for name in ("train.jsonl", "val.jsonl"):
            lines = (tmp / "out" / name).read_text().splitlines()
            rec = json.loads(lines[0])
            assert set(rec) == ROW_KEYS and isinstance(rec["messages"][0]["content"], str)
        missing = set(REASONING_TASKS) - present
        print(f"[build_reasoning_dataset] self-test PASSED train={len(tr)} val={len(va)} tasks={sorted(present)}"
              + (f" (skipped missing: {sorted(missing)})" if missing else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Super-Vision v2 reasoning dataset")
    ap.add_argument("--output-dir", type=Path, default=Path("/mnt/halo/data/reasoning_vision"))
    ap.add_argument("--sam3-train", type=Path, default=Path("/mnt/halo/data/generated/sam3_seg_train.jsonl"))
    ap.add_argument("--sam3-val", type=Path, default=Path("/mnt/halo/data/generated/sam3_seg_val.jsonl"))
    ap.add_argument("--openimages-dir", type=Path, default=Path("/mnt/halo/data/openimages/images"))
    ap.add_argument("--train-per-task", type=int, default=350)
    ap.add_argument("--val-per-task", type=int, default=10)
    ap.add_argument("--train-open-vocab", type=int, default=250)
    ap.add_argument("--val-open-vocab", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    tr, va = build_all(
        args.output_dir,
        train_per_task=args.train_per_task,
        val_per_task=args.val_per_task,
        train_open_vocab=args.train_open_vocab,
        val_open_vocab=args.val_open_vocab,
        sam3_train=args.sam3_train,
        sam3_val=args.sam3_val,
        openimages_dir=args.openimages_dir,
        seed=args.seed,
        strict=True,
    )
    print((args.output_dir / "summary.json").read_text())


if __name__ == "__main__":
    main()
