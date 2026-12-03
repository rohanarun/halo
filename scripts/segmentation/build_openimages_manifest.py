#!/usr/bin/env python3
"""
Download an OpenImages V7 subset and emit `prompts.jsonl` for `generate_sam3_seg_data.py`.

Uses OpenImages V7's official human-verified image-level labels filtered to the 600 boxable
object classes:
  - Confidence == 1.0 -> `positive_prompts` (verified present objects)
  - Confidence == 0.0 -> `negative_prompts` (classifier-proposed, human-rejected hard negatives)

OpenImages V7 is completely disjoint from COCO / RefCOCO / RefCOCO+ / RefCOCOg, keeping
evaluation contamination-free.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

CLASS_DESCRIPTIONS_URL = (
    "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
)

LABEL_URLS = {
    "val": "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv",
    "test": "https://storage.googleapis.com/openimages/v7/oidv7-test-annotations-human-imagelabels.csv",
    "train": "https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv",
}

S3_SPLIT_NAME = {
    "val": "validation",
    "test": "test",
    "train": "train",
}

# Overly broad parent categories that segment poorly or ambiguously compared to concrete nouns.
DEFAULT_HYPERNYM_EXCLUSIONS = frozenset(
    {
        "animal",
        "building",
        "carnivore",
        "clothing",
        "fashion accessory",
        "food",
        "footwear",
        "furniture",
        "home appliance",
        "human body",
        "human face",
        "invertebrate",
        "kitchen appliance",
        "land vehicle",
        "mammal",
        "marine mammal",
        "musical instrument",
        "office supplies",
        "plant",
        "reptile",
        "seafood",
        "sports equipment",
        "tableware",
        "tool",
        "toy",
        "vehicle",
        "watercraft",
        "weapon",
    }
)


def download_file(url: str, dest: Path, timeout: float = 30.0) -> Path:
    """Download a URL to `dest` atomically if not already cached."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "halo-openimages-manifest/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out_f:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out_f.write(chunk)
    tmp.replace(dest)
    return dest


def load_boxable_classes(
    csv_path: Path,
    exclude_hypernyms: bool = True,
) -> dict[str, str]:
    """Return {mid: normalized_display_name} for OpenImages V7 boxable classes."""
    classes: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid = row["LabelName"].strip()
            name = row["DisplayName"].strip().lower()
            if not mid or not name:
                continue
            if exclude_hypernyms and name in DEFAULT_HYPERNYM_EXCLUSIONS:
                continue
            classes[mid] = name
    return classes


def parse_human_image_labels(
    labels_csv: Path,
    allowed_classes: dict[str, str],
) -> dict[str, dict[str, set[str]]]:
    """
    Parse human-verified image-level labels into:
        {image_id: {"pos": {display_name, ...}, "neg": {display_name, ...}}}
    """
    per_image: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"pos": set(), "neg": set()})
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid = row["LabelName"].strip()
            display_name = allowed_classes.get(mid)
            if display_name is None:
                continue
            image_id = row["ImageID"].strip()
            if not image_id:
                continue
            conf = float(row["Confidence"])
            if conf >= 0.5:
                per_image[image_id]["pos"].add(display_name)
            else:
                per_image[image_id]["neg"].add(display_name)

    # Guard against contradictory annotations on the same image.
    for buckets in per_image.values():
        buckets["neg"] -= buckets["pos"]

    return per_image


def select_balanced_subset(
    per_image: dict[str, dict[str, set[str]]],
    num_images: int,
    max_pos_per_image: int,
    max_neg_per_image: int,
    min_positives: int,
    min_negatives: int,
    max_images_per_class: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample a class-balanced subset of image tasks."""
    rng = random.Random(seed)
    eligible_ids = [
        img_id
        for img_id, buckets in per_image.items()
        if len(buckets["pos"]) >= min_positives and len(buckets["neg"]) >= min_negatives
    ]
    eligible_ids.sort()
    rng.shuffle(eligible_ids)

    pos_class_counts: Counter[str] = Counter()
    selected: list[dict[str, Any]] = []

    for img_id in eligible_ids:
        if len(selected) >= num_images:
            break

        pos_candidates = sorted(per_image[img_id]["pos"])
        neg_candidates = sorted(per_image[img_id]["neg"])

        if max_images_per_class is not None:
            pos_candidates = [
                c for c in pos_candidates if pos_class_counts[c] < max_images_per_class
            ]
            if len(pos_candidates) < min_positives:
                continue

        # Prefer rarer positive classes first, with deterministic tie-breaking.
        rng.shuffle(pos_candidates)
        pos_candidates.sort(key=lambda c: pos_class_counts[c])
        chosen_pos = pos_candidates[:max_pos_per_image]

        rng.shuffle(neg_candidates)
        chosen_neg = neg_candidates[:max_neg_per_image]

        for c in chosen_pos:
            pos_class_counts[c] += 1

        selected.append(
            {
                "image_id": img_id,
                "positive_prompts": chosen_pos,
                "negative_prompts": chosen_neg,
            }
        )

    return selected


def verify_jpeg(path: Path, min_side: int) -> bool:
    """Confirm the image decodes cleanly and meets minimum spatial dimensions."""
    try:
        with Image.open(path) as img:
            w, h = img.size
            if min(w, h) < min_side:
                return False
            img.verify()
        return True
    except Exception:
        return False


def fetch_openimages_jpeg(
    image_id: str,
    s3_split: str,
    images_dir: Path,
    min_side: int,
    timeout: float = 20.0,
) -> Path | None:
    """Download one OpenImages JPEG from public S3 HTTPS and validate it."""
    dest = images_dir / f"{image_id}.jpg"
    if dest.exists() and verify_jpeg(dest, min_side):
        return dest

    url = f"https://s3.amazonaws.com/open-images-dataset/{s3_split}/{image_id}.jpg"
    try:
        download_file(url, dest, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError):
        dest.unlink(missing_ok=True)
        return None

    if not verify_jpeg(dest, min_side):
        dest.unlink(missing_ok=True)
        return None
    return dest


def run_self_test() -> None:
    """Offline unit test using synthetic OpenImages V7 CSVs and local JPEGs."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        classes_csv = tmp / "classes.csv"
        labels_csv = tmp / "labels.csv"
        images_dir = tmp / "images"
        images_dir.mkdir()

        classes_csv.write_text(
            "LabelName,DisplayName\r\n"
            "/m/01,Coffee cup\r\n"
            "/m/02,Bicycle\r\n"
            "/m/03,Food\r\n"
            "/m/04,Laptop\r\n",
            encoding="utf-8",
        )
        labels_csv.write_text(
            "ImageID,Source,LabelName,Confidence\n"
            "img_a,verification,/m/01,1.0\r\n"
            "img_a,verification,/m/03,1.0\r\n"
            "img_a,verification,/m/02,0.0\r\n"
            "img_b,verification,/m/04,1.0\r\n"
            "img_b,verification,/m/01,0.0\r\n",
            encoding="utf-8",
        )

        for img_id in ("img_a", "img_b"):
            Image.new("RGB", (320, 240), color=(128, 128, 128)).save(images_dir / f"{img_id}.jpg")

        allowed = load_boxable_classes(classes_csv, exclude_hypernyms=True)
        if "/m/03" in allowed:
            raise RuntimeError("Hypernym 'food' should have been excluded.")

        per_image = parse_human_image_labels(labels_csv, allowed)
        selected = select_balanced_subset(
            per_image=per_image,
            num_images=10,
            max_pos_per_image=3,
            max_neg_per_image=2,
            min_positives=1,
            min_negatives=1,
            max_images_per_class=5,
            seed=42,
        )
        if len(selected) != 2:
            raise RuntimeError(f"Expected 2 selected images, got {len(selected)}")

        by_id = {row["image_id"]: row for row in selected}
        if by_id["img_a"]["positive_prompts"] != ["coffee cup"]:
            raise RuntimeError(f"Unexpected img_a positives: {by_id['img_a']}")
        if by_id["img_a"]["negative_prompts"] != ["bicycle"]:
            raise RuntimeError(f"Unexpected img_a negatives: {by_id['img_a']}")

        for row in selected:
            img_path = images_dir / f"{row['image_id']}.jpg"
            if not verify_jpeg(img_path, min_side=200):
                raise RuntimeError(f"JPEG verification failed for {img_path}")

        print("Self-test passed:", json.dumps(selected, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download an OpenImages V7 subset and build prompts.jsonl for SAM 3."
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline unit test and exit")
    parser.add_argument("--split", choices=["val", "test", "train"], default="val")
    parser.add_argument("--num-images", type=int, default=2000, help="Target number of images")
    parser.add_argument("--output-manifest", type=Path, default=Path("data/prompts.jsonl"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/openimages/images"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("data/openimages/metadata"))
    parser.add_argument("--max-pos-per-image", type=int, default=4)
    parser.add_argument("--max-neg-per-image", type=int, default=2)
    parser.add_argument("--min-positives", type=int, default=1)
    parser.add_argument("--min-negatives", type=int, default=1)
    parser.add_argument("--max-images-per-class", type=int, default=200)
    parser.add_argument("--min-image-side", type=int, default=256)
    parser.add_argument("--keep-hypernyms", action="store_true", help="Keep broad parent classes")
    parser.add_argument("--num-workers", type=int, default=16, help="Parallel JPEG download threads")
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Skip S3 downloads and emit paths under --images-dir as-is",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    args.images_dir.mkdir(parents=True, exist_ok=True)
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)

    classes_csv = args.metadata_dir / "oidv7-class-descriptions-boxable.csv"
    labels_csv = args.metadata_dir / f"oidv7-{args.split}-annotations-human-imagelabels.csv"

    print(f"Downloading OpenImages V7 metadata ({args.split})...")
    download_file(CLASS_DESCRIPTIONS_URL, classes_csv)
    download_file(LABEL_URLS[args.split], labels_csv)

    allowed_classes = load_boxable_classes(
        classes_csv, exclude_hypernyms=not args.keep_hypernyms
    )
    print(f"Loaded {len(allowed_classes)} concrete boxable classes.")

    print(f"Parsing human-verified labels from {labels_csv.name}...")
    per_image = parse_human_image_labels(labels_csv, allowed_classes)
    print(f"Found {len(per_image)} images with boxable human-verified labels.")

    # Oversample slightly when downloading in case some S3 images are missing or too small.
    target_pool = args.num_images if args.metadata_only else int(args.num_images * 1.15) + 32
    candidates = select_balanced_subset(
        per_image=per_image,
        num_images=target_pool,
        max_pos_per_image=args.max_pos_per_image,
        max_neg_per_image=args.max_neg_per_image,
        min_positives=args.min_positives,
        min_negatives=args.min_negatives,
        max_images_per_class=args.max_images_per_class,
        seed=args.seed,
    )
    print(f"Selected {len(candidates)} candidate images.")

    s3_split = S3_SPLIT_NAME[args.split]
    final_rows: list[dict[str, Any]] = []
    failed_downloads = 0

    if args.metadata_only:
        for item in candidates[: args.num_images]:
            img_path = (args.images_dir / f"{item['image_id']}.jpg").resolve()
            final_rows.append(
                {
                    "image_id": item["image_id"],
                    "image_path": str(img_path),
                    "positive_prompts": item["positive_prompts"],
                    "negative_prompts": item["negative_prompts"],
                }
            )
    else:
        with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
            futures = {
                pool.submit(
                    fetch_openimages_jpeg,
                    item["image_id"],
                    s3_split,
                    args.images_dir,
                    args.min_image_side,
                ): item
                for item in candidates
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading JPEGs"):
                item = futures[fut]
                img_path = fut.result()
                if img_path is None:
                    failed_downloads += 1
                    continue
                if len(final_rows) < args.num_images:
                    final_rows.append(
                        {
                            "image_id": item["image_id"],
                            "image_path": str(img_path.resolve()),
                            "positive_prompts": item["positive_prompts"],
                            "negative_prompts": item["negative_prompts"],
                        }
                    )

    final_rows.sort(key=lambda r: r["image_id"])
    with args.output_manifest.open("w", encoding="utf-8") as out_f:
        for row in final_rows:
            out_f.write(json.dumps(row) + "\n")

    total_pos = sum(len(r["positive_prompts"]) for r in final_rows)
    total_neg = sum(len(r["negative_prompts"]) for r in final_rows)
    summary = {
        "split": args.split,
        "images_written": len(final_rows),
        "failed_or_small_downloads": failed_downloads,
        "total_positive_prompts": total_pos,
        "total_negative_prompts": total_neg,
        "output_manifest": str(args.output_manifest),
    }
    print("\nManifest summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
