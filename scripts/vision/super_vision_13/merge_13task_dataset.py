#!/usr/bin/env python3
"""Merge the 8 multitask-vision tasks + 5 reasoning-CV tasks into one 13-task Super-Vision dataset.

Inputs  (Halo VLM SFT JSONL, Arrow-uniform schema):
    /mnt/halo/data/multitask_vision/{train,val}.jsonl   (8 tasks: open_vocab_seg, referring_seg, pointing_count,
                                                         pose_keypoints, gui_grounding, depth_3d, doc_ocr_diagram,
                                                         video_tracking)
    /mnt/halo/data/reasoning_vision/{train,val}.jsonl   (5 reasoning tasks + `open_vocab_seg` replay rows)
Output:
    /mnt/halo/data/super_vision_13/{train,val}.jsonl    (+ summary.json)

Every output row has EXACTLY the keys ``id, task, split, images, messages, ground_truth_json, meta_json`` with
``messages`` = [{role: str, content: str}, ...] (string contents only), so ``datasets`` infers one uniform Arrow
schema. ``open_vocab_seg`` replay rows in the reasoning set are dropped when the multitask set already carries
``open_vocab_seg`` (use ``--keep-replay`` to retain them). Duplicate ids / duplicate (task, images, user prompt) rows
are dropped too.

Optional: ``--hf-repo-id rohanarun/Super-Vision-13-dataset --hf-private`` pushes train/validation splits with images
embedded (``Sequence(Image())``) to the Hugging Face Hub.

Usage:
    python scripts/vision/super_vision_13/merge_13task_dataset.py
    python scripts/vision/super_vision_13/merge_13task_dataset.py --hf-repo-id rohanarun/Super-Vision-13-dataset --hf-private
    python scripts/vision/super_vision_13/merge_13task_dataset.py --self-test
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

ROW_KEYS = ("id", "task", "split", "images", "messages", "ground_truth_json", "meta_json")

MULTITASK_TASKS: tuple[str, ...] = (
    "open_vocab_seg",
    "referring_seg",
    "pointing_count",
    "pose_keypoints",
    "gui_grounding",
    "depth_3d",
    "doc_ocr_diagram",
    "video_tracking",
)
REASONING_TASKS: tuple[str, ...] = (
    "counterfactual_physics",
    "meaningful_absence",
    "sql_over_pixels",
    "gaze_intent",
    "causal_hazard",
)
ALL_TASKS: tuple[str, ...] = (*MULTITASK_TASKS, *REASONING_TASKS)
OPEN_VOCAB = "open_vocab_seg"

DEFAULT_MULTITASK_DIR = Path("/mnt/halo/data/multitask_vision")
DEFAULT_REASONING_DIR = Path("/mnt/halo/data/reasoning_vision")
DEFAULT_OUT_DIR = Path("/mnt/halo/data/super_vision_13")


# ---------------------------------------------------------------------------
# Row handling
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{n}: expected JSON object")
            rows.append(obj)
    return rows


def _content_to_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("text"))
    return str(content)


def normalize_row(row: dict[str, Any], split: str) -> dict[str, Any]:
    """Coerce to the strict Arrow-uniform Halo VLM schema (string-only message contents, no `<image>` tags)."""
    task = str(row["task"])
    msgs = [
        {"role": str(m["role"]), "content": _content_to_str(m["content"]).replace("<image>", "").strip()}
        for m in row["messages"]
    ]
    images = row.get("images")
    if isinstance(images, str):
        images = [images]
    if images is None:
        images = row.get("frame_paths") or ([row["image_path"]] if row.get("image_path") else [])
    gt = row.get("ground_truth_json")
    if not isinstance(gt, str):
        gt = json.dumps(row.get("ground_truth", []), separators=(",", ":"))
    if msgs and msgs[-1]["role"] == "assistant":
        msgs[-1]["content"] = gt
    meta = row.get("meta_json")
    if not isinstance(meta, str):
        meta = json.dumps(row.get("meta", {}), separators=(",", ":"), sort_keys=True, default=str)
    return OrderedDict(
        [
            ("id", str(row["id"])),
            ("task", task),
            ("split", split),
            ("images", [str(p) for p in images]),
            ("messages", msgs),
            ("ground_truth_json", gt),
            ("meta_json", meta),
        ]
    )


def _user_text(row: dict[str, Any]) -> str:
    return "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")


def _dedupe_key(row: dict[str, Any]) -> tuple:
    return (row["task"], tuple(row["images"]), _user_text(row))


def merge_split(
    multitask_rows: list[dict[str, Any]],
    reasoning_rows: list[dict[str, Any]],
    split: str,
    *,
    keep_replay: bool = False,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merge one split; returns (rows, stats)."""
    mt = [normalize_row(r, split) for r in multitask_rows]
    rs = [normalize_row(r, split) for r in reasoning_rows]
    mt_has_open_vocab = any(r["task"] == OPEN_VOCAB for r in mt)

    stats = Counter()
    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple] = set()
    for source, rows in (("multitask", mt), ("reasoning", rs)):
        for r in rows:
            if source == "reasoning" and r["task"] == OPEN_VOCAB and mt_has_open_vocab and not keep_replay:
                stats["dropped_open_vocab_replay"] += 1
                continue
            key = _dedupe_key(r)
            if key in seen_keys:
                stats["dropped_duplicate_content"] += 1
                continue
            if r["id"] in seen_ids:  # same id, different content -> disambiguate instead of dropping
                r["id"] = f"{source}__{r['id']}"
                stats["renamed_id_collision"] += 1
                if r["id"] in seen_ids:
                    stats["dropped_duplicate_id"] += 1
                    continue
            seen_ids.add(r["id"])
            seen_keys.add(key)
            merged.append(r)
            stats[f"kept_{source}"] += 1

    if split == "train":
        random.Random(seed).shuffle(merged)
    else:  # val grouped by task so --max-per-task takes a stable prefix
        order = {t: i for i, t in enumerate(ALL_TASKS)}
        merged.sort(key=lambda r: (order.get(r["task"], len(order)), r["id"]))
    return merged, dict(stats)


def validate_rows(rows: list[dict[str, Any]], *, check_images: bool, check_gt_score: bool) -> dict[str, int]:
    counts: Counter = Counter()
    ids: set[str] = set()
    scorer = None
    if check_gt_score:
        from scripts.vision.super_vision_13.eval_super_vision_13 import score_one

        scorer = score_one
    for r in rows:
        assert tuple(r.keys()) == ROW_KEYS, f"bad keys {tuple(r.keys())} in {r.get('id')}"
        assert r["id"] not in ids, f"duplicate id {r['id']}"
        ids.add(r["id"])
        assert r["task"] in ALL_TASKS, f"unknown task {r['task']}"
        assert isinstance(r["images"], list) and len(r["images"]) >= 1, f"no images in {r['id']}"
        assert all(isinstance(m["role"], str) and isinstance(m["content"], str) for m in r["messages"])
        assert [m["role"] for m in r["messages"]][-1] == "assistant"
        assert isinstance(r["ground_truth_json"], str) and isinstance(r["meta_json"], str)
        json.loads(r["meta_json"])
        if r["task"] == "video_tracking":
            assert len(r["images"]) > 1, f"video_tracking needs multi-frame: {r['id']}"
        if check_images:
            for p in r["images"]:
                assert Path(p).exists(), f"missing image {p} ({r['id']})"
        if scorer is not None:
            s = scorer(r["task"], r["ground_truth_json"], r["ground_truth_json"])
            assert s["reward"] > 0.5, f"GT self-score too low for {r['id']}: {s}"
        counts[r["task"]] += 1
    return dict(counts)


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def push_to_hub(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], repo_id: str, private: bool) -> None:
    from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value

    features = Features(
        {
            "id": Value("string"),
            "task": Value("string"),
            "split": Value("string"),
            "images": Sequence(HFImage()),
            "messages": [{"role": Value("string"), "content": Value("string")}],
            "ground_truth_json": Value("string"),
            "meta_json": Value("string"),
        }
    )
    dd = DatasetDict(
        {
            "train": Dataset.from_list(train_rows, features=features),
            "validation": Dataset.from_list(val_rows, features=features),
        }
    )
    print(f"Pushing {len(train_rows)} train / {len(val_rows)} val rows to {repo_id} (private={private}) ...")
    dd.push_to_hub(repo_id, private=private)
    print("Hugging Face upload complete.")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {"seed": args.seed}
    for split in ("train", "val"):
        mt_path = args.multitask_dir / f"{split}.jsonl"
        rs_path = args.reasoning_dir / f"{split}.jsonl"
        for p in (mt_path, rs_path):
            if not p.exists():
                raise FileNotFoundError(f"missing input {p}")
        rows, stats = merge_split(
            read_jsonl(mt_path), read_jsonl(rs_path), split, keep_replay=args.keep_replay, seed=args.seed
        )
        counts = validate_rows(rows, check_images=not args.no_check_images, check_gt_score=not args.no_check_gt_score)
        missing = [t for t in ALL_TASKS if counts.get(t, 0) == 0]
        if missing:
            msg = f"[{split}] missing tasks: {missing}"
            if args.strict:
                raise RuntimeError(msg)
            print("[warn] " + msg)
        write_jsonl(rows, args.out_dir / f"{split}.jsonl")
        out[split] = rows
        summary[f"{split}_rows"] = len(rows)
        summary[f"{split}_per_task"] = {t: counts.get(t, 0) for t in ALL_TASKS}
        summary[f"{split}_stats"] = stats
        print(f"[{split}] {len(rows)} rows -> {args.out_dir / (split + '.jsonl')}  stats={stats}")
        for t in ALL_TASKS:
            print(f"    {t:24s} {counts.get(t, 0)}")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.hf_repo_id:
        push_to_hub(out["train"], out["val"], args.hf_repo_id, args.hf_private)
    return summary


# ---------------------------------------------------------------------------
# Offline self-test
# ---------------------------------------------------------------------------


def make_synthetic_sources(td_p: Path) -> tuple[list, list, list, list]:
    """Build tiny (mt_train, mt_val, rs_train, rs_val) row lists covering all 13 tasks, with real image files.

    The reasoning sets each also carry one `open_vocab_seg` replay row and one exact duplicate row.
    """
    from PIL import Image

    from scripts.vision import reasoning, unified_multitask

    img_dir = td_p / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)

    def _png(name: str) -> str:
        p = img_dir / name
        Image.new("RGB", (32, 32), (10, 20, 30)).save(p)
        return str(p)

    synth = unified_multitask._build_all_8_synthetic_examples()
    mt_train: list = []
    mt_val: list = []
    for split, sink, n in (("train", mt_train, 2), ("val", mt_val, 1)):
        for task, (ex, _deg, _oor) in synth.items():
            for k in range(n):
                r = json.loads(json.dumps(ex))
                r["id"] = f"{task}_{split}_{k}"
                r["split"] = split
                nimg = max(1, len(r["images"]))
                if task == "video_tracking":
                    nimg = max(nimg, 3)
                r["images"] = [_png(f"{task}_{split}_{k}_{i}.png") for i in range(nimg)]
                r.setdefault("meta_json", "{}")
                sink.append(r)
    rs_train: list = []
    rs_val: list = []
    for ti, task in enumerate(REASONING_TASKS):
        mod = reasoning.load_task_module(task)
        for split, sink, n in (("train", rs_train, 3), ("val", rs_val, 2)):
            raw = mod.generate_split(td_p / "reasoning_imgs", n, 100 + ti, split)
            sink.extend(normalize_row(r, split) for r in raw)
    for split, sink in (("train", rs_train), ("val", rs_val)):
        rep = dict(normalize_row(mt_train[0] if split == "train" else mt_val[0], split))
        rep["id"] = f"replay_{split}"
        rep["messages"] = [dict(m) for m in rep["messages"]]
        next(m for m in rep["messages"] if m["role"] == "user")["content"] += " (replay)"  # distinct content
        sink.append(rep)  # open_vocab_seg replay: must be dropped
        sink.append(dict(sink[0]))  # exact duplicate row: must be dropped
    return mt_train, mt_val, rs_train, rs_val


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mt_train, mt_val, rs_train, rs_val = make_synthetic_sources(td_p)

        for name, rows in (("mt_train", mt_train), ("mt_val", mt_val), ("rs_train", rs_train), ("rs_val", rs_val)):
            write_jsonl(rows, td_p / f"{name}.jsonl")
        (td_p / "mt").mkdir()
        (td_p / "rs").mkdir()
        for split in ("train", "val"):
            (td_p / f"mt_{split}.jsonl").rename(td_p / "mt" / f"{split}.jsonl")
            (td_p / f"rs_{split}.jsonl").rename(td_p / "rs" / f"{split}.jsonl")

        ns = argparse.Namespace(
            multitask_dir=td_p / "mt",
            reasoning_dir=td_p / "rs",
            out_dir=td_p / "out",
            keep_replay=False,
            seed=7,
            strict=True,
            no_check_images=False,
            no_check_gt_score=False,
            hf_repo_id=None,
            hf_private=False,
        )
        summary = run(ns)
        assert set(summary["train_per_task"]) == set(ALL_TASKS) and len(ALL_TASKS) == 13
        assert all(v > 0 for v in summary["train_per_task"].values()), summary
        assert all(v > 0 for v in summary["val_per_task"].values()), summary
        assert summary["train_per_task"][OPEN_VOCAB] == 2, "replay not dropped"
        assert summary["train_stats"]["dropped_open_vocab_replay"] == 1
        assert summary["train_stats"]["dropped_duplicate_content"] >= 1
        # re-read output: keys uniform, deterministic across reruns
        first = (td_p / "out" / "train.jsonl").read_text()
        run(ns)
        assert first == (td_p / "out" / "train.jsonl").read_text(), "non-deterministic merge"
        for line in first.splitlines():
            assert tuple(json.loads(line).keys()) == ROW_KEYS
        # keep-replay path keeps it
        ns.keep_replay = True
        s2 = run(ns)
        assert s2["train_per_task"][OPEN_VOCAB] == 3
    print("[merge_13task_dataset] self-test OK (13 tasks, replay dedupe, schema, determinism)")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--multitask-dir", type=Path, default=DEFAULT_MULTITASK_DIR)
    ap.add_argument("--reasoning-dir", type=Path, default=DEFAULT_REASONING_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--keep-replay", action="store_true", help="keep reasoning-set open_vocab_seg replay rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strict", action="store_true", help="fail if any of the 13 tasks is absent in a split")
    ap.add_argument("--no-check-images", action="store_true", help="skip image existence checks")
    ap.add_argument("--no-check-gt-score", action="store_true", help="skip GT-vs-GT verifier sanity check")
    ap.add_argument("--hf-repo-id", default=None, help="e.g. rohanarun/Super-Vision-13-dataset")
    ap.add_argument("--hf-private", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    run(args)


if __name__ == "__main__":
    main()
