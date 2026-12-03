#!/usr/bin/env python3
"""
Build a Halo VLM SMPO preference dataset from a Stage-1 Gemma 4 segmentation SFT checkpoint.

For each input (image, concept, ground_truth) example:
  1. Samples K completions (default K=8) from the SFT checkpoint.
  2. Scores every completion with `polygon_seg_reward.score_completion`.
  3. Selects a (chosen, rejected) pair meeting `--min-margin` and non-empty reply checks
     required by Halo's `DataCollatorForVLMSMPO`.
  4. Writes a local JSONL manifest and optionally pushes a Halo VLM SMPO dataset
     (`images`, `prompt`, `chosen`, `rejected`) to Hugging Face.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from tqdm import tqdm

# Allow running directly as `python scripts/segmentation/build_smpo_pairs.py`.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from polygon_seg_reward import RewardConfig, score_completion  # noqa: E402

SYSTEM_PROMPT = (
    "You are a precise image segmentation assistant. "
    "Return a JSON list of all instances matching the requested concept. "
    "Each item must have keys 'label', 'box_2d' ([ymin, xmin, ymax, xmax]), "
    "and 'polygon' ([[y, x], ...]) with integer coordinates normalized to [0, 1000]. "
    "If the concept is not present, return []."
)


@dataclass(frozen=True)
class PairSelectionConfig:
    min_margin: float = 0.15
    min_chosen_reward: float = 0.75
    fallback_gt_chosen: bool = True
    always_gt_chosen: bool = False


def select_preference_pair(
    candidates: list[str],
    ground_truth: list[dict[str, Any]] | str,
    reward_cfg: RewardConfig = RewardConfig(),
    pair_cfg: PairSelectionConfig = PairSelectionConfig(),
) -> dict[str, Any] | None:
    """
    Score candidate completions and select a (chosen, rejected) pair for Halo VLM SMPO.

    Guarantees both chosen and rejected are non-blank strings (Halo drops blank replies)
    and that `chosen_reward - rejected_reward >= pair_cfg.min_margin`.
    """
    gt_items = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    gt_json = json.dumps(gt_items, separators=(",", ":"))

    scored: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for raw in candidates:
        text = raw.strip()
        if not text or text in seen_texts:
            continue
        seen_texts.add(text)
        res = score_completion(text, gt_items, cfg=reward_cfg)
        scored.append({"text": text, **res})

    if not scored:
        return None

    # Sort descending by total reward, breaking ties by r_iou then r_format.
    scored.sort(key=lambda d: (d["reward"], d["r_iou"], d["r_format"]), reverse=True)
    best = scored[0]
    worst = scored[-1]

    use_gt = pair_cfg.always_gt_chosen or (
        pair_cfg.fallback_gt_chosen and best["reward"] < pair_cfg.min_chosen_reward
    )

    if use_gt:
        gt_score = score_completion(gt_json, gt_items, cfg=reward_cfg)
        chosen = {"text": gt_json, **gt_score}
        chosen_source = "ground_truth"
        # Pick the worst sampled candidate that differs from ground truth.
        rejected_candidates = [c for c in reversed(scored) if c["text"] != gt_json]
        if not rejected_candidates:
            return None
        rejected = rejected_candidates[0]
    else:
        if len(scored) < 2 or best["reward"] < pair_cfg.min_chosen_reward:
            return None
        chosen = best
        rejected = worst
        chosen_source = "sampled"

    margin = chosen["reward"] - rejected["reward"]
    if margin < pair_cfg.min_margin:
        return None

    return {
        "chosen_text": chosen["text"],
        "rejected_text": rejected["text"],
        "chosen_source": chosen_source,
        "chosen_reward": round(float(chosen["reward"]), 6),
        "rejected_reward": round(float(rejected["reward"]), 6),
        "reward_margin": round(float(margin), 6),
        "chosen_iou": round(float(chosen["r_iou"]), 6),
        "rejected_iou": round(float(rejected["r_iou"]), 6),
        "chosen_format": round(float(chosen["r_format"]), 6),
        "rejected_format": round(float(rejected["r_format"]), 6),
        "num_unique_candidates": len(scored),
    }


def format_smpo_record(
    example_id: str,
    image_ref: str | Image.Image,
    concept: str,
    is_negative: bool,
    pair: dict[str, Any],
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Build a Halo VLM SMPO contract-shaped record (`images`, `prompt`, `chosen`, `rejected`)."""
    user_text = f"Segment all instances of: {concept}"
    record: dict[str, Any] = {
        "id": example_id,
        "concept": concept,
        "is_negative": is_negative,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "chosen": [{"role": "assistant", "content": pair["chosen_text"]}],
        "rejected": [{"role": "assistant", "content": pair["rejected_text"]}],
        "chosen_source": pair["chosen_source"],
        "chosen_reward": pair["chosen_reward"],
        "rejected_reward": pair["rejected_reward"],
        "reward_margin": pair["reward_margin"],
        "chosen_iou": pair["chosen_iou"],
        "rejected_iou": pair["rejected_iou"],
    }
    if isinstance(image_ref, str):
        record["image_path"] = image_ref
        record["images"] = [image_ref]
    return record


def load_input_examples(
    input_path_or_repo: str,
    split: str,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Load examples from either a local JSONL file or a Hugging Face dataset repo."""
    p = Path(input_path_or_repo)
    examples: list[dict[str, Any]] = []

    if p.exists() and p.is_file():
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                gt = row.get("ground_truth")
                if gt is None and "ground_truth_json" in row:
                    gt = json.loads(row["ground_truth_json"])
                examples.append(
                    {
                        "id": row["id"],
                        "image": row["image_path"],
                        "image_path": row["image_path"],
                        "concept": row["concept"],
                        "is_negative": bool(row.get("is_negative", False)),
                        "ground_truth": gt if gt is not None else [],
                    }
                )
                if max_samples is not None and len(examples) >= max_samples:
                    break
        return examples

    from datasets import load_dataset

    ds = load_dataset(input_path_or_repo, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    for row in ds:
        img_col = row.get("images")
        img = img_col[0] if isinstance(img_col, list) and img_col else row.get("image")
        gt_raw = row.get("ground_truth_json", row.get("ground_truth", "[]"))
        gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
        examples.append(
            {
                "id": str(row["id"]),
                "image": img,
                "image_path": row.get("image_path"),
                "concept": str(row["concept"]),
                "is_negative": bool(row.get("is_negative", False)),
                "ground_truth": gt,
            }
        )
    return examples


def load_vlm_model_and_processor(
    model_name_or_path: str,
    adapter_path: str | None,
    device: torch.device,
    dtype: torch.dtype,
):
    """Load Gemma 4 VLM checkpoint (and optional PEFT LoRA adapter) with SDPA attention."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(model_name_or_path)
    except Exception:
        if not adapter_path:
            raise
        from peft import PeftConfig

        peft_cfg = PeftConfig.from_pretrained(adapter_path)
        processor = AutoProcessor.from_pretrained(peft_cfg.base_model_name_or_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        attn_implementation="eager" if ("E2B" in model_name_or_path or "E4B" in model_name_or_path) else "sdpa",
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    return model, processor


def sample_k_completions(
    model: Any,
    processor: Any,
    pil_image: Image.Image,
    concept: str,
    num_generations: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
) -> list[str]:
    """Sample K completions for a single (image, concept) prompt using Gemma 4's chat template."""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"Segment all instances of: {concept}"},
            ],
        },
    ]
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[prompt_text],
        images=[pil_image],
        return_tensors="pt",
    )
    target_device = next(model.parameters()).device
    inputs = {
        k: v.to(target_device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=num_generations,
            max_new_tokens=max_new_tokens,
            pad_token_id=processor.tokenizer.pad_token_id,
        )

    completions: list[str] = []
    for seq in output_ids:
        gen_tokens = seq[prompt_len:]
        text = processor.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        completions.append(text)
    return completions


def run_self_test() -> None:
    """Verify pair selection, margin filtering, GT fallback, and SMPO schema without a GPU."""
    gt_square = [
        {
            "label": "red mug",
            "box_2d": [200, 200, 600, 600],
            "polygon": [[200, 200], [200, 600], [600, 600], [600, 200]],
        }
    ]
    shifted = [
        {
            "label": "red mug",
            "box_2d": [260, 260, 660, 660],
            "polygon": [[260, 260], [260, 660], [660, 660], [660, 260]],
        }
    ]
    bad = [
        {
            "label": "red mug",
            "box_2d": [700, 700, 900, 900],
            "polygon": [[700, 700], [700, 900], [900, 900], [900, 700]],
        }
    ]

    # Case 1: Strong sampled completion beats poor rollout cleanly.
    pair_sampled = select_preference_pair(
        candidates=[json.dumps(gt_square), json.dumps(shifted), json.dumps(bad), "   "],
        ground_truth=gt_square,
    )
    if pair_sampled is None or pair_sampled["chosen_source"] != "sampled":
        raise RuntimeError(f"Expected sampled pair, got: {pair_sampled}")

    # Case 2: All sampled completions are poor -> GT fallback triggers.
    pair_gt = select_preference_pair(
        candidates=[json.dumps(bad), "No valid JSON here"],
        ground_truth=gt_square,
    )
    if pair_gt is None or pair_gt["chosen_source"] != "ground_truth":
        raise RuntimeError(f"Expected ground_truth fallback pair, got: {pair_gt}")

    # Case 3: Margin too small -> dropped.
    pair_drop = select_preference_pair(
        candidates=[json.dumps(gt_square), json.dumps(gt_square)],
        ground_truth=gt_square,
    )
    if pair_drop is not None:
        raise RuntimeError(f"Expected None on identical candidates, got: {pair_drop}")

    rec = format_smpo_record(
        example_id="test_001",
        image_ref="/tmp/mug.jpg",
        concept="red mug",
        is_negative=False,
        pair=pair_sampled,
    )
    if set(("prompt", "chosen", "rejected")).issubset(rec.keys()) is False:
        raise RuntimeError(f"Missing SMPO keys in record: {rec.keys()}")

    print("Self-test passed:")
    print("  sampled pair :", pair_sampled)
    print("  gt fallback  :", pair_gt)
    print("  smpo record  :", json.dumps(rec))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Halo VLM SMPO pairs from SFT rollouts")
    parser.add_argument("--self-test", action="store_true", help="Run offline unit self-test and exit")
    parser.add_argument("--model-name-or-path", type=str, default=None, help="SFT checkpoint path/Hub ID")
    parser.add_argument("--adapter-path", type=str, default=None, help="Optional LoRA adapter path")
    parser.add_argument("--input-dataset", type=str, default=None, help="Input JSONL or HF dataset ID")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output-jsonl", type=Path, default=None, help="Output SMPO pairs JSONL")
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Optional HF dataset repo push")
    parser.add_argument("--hf-private", action="store_true", default=True)
    parser.add_argument("--num-generations", type=int, default=8, help="K rollouts per prompt")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--min-chosen-reward", type=float, default=0.75)
    parser.add_argument("--no-fallback-gt-chosen", action="store_true")
    parser.add_argument("--always-gt-chosen", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.model_name_or_path or not args.input_dataset or not args.output_jsonl:
        parser.error("--model-name-or-path, --input-dataset, and --output-jsonl are required.")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    pair_cfg = PairSelectionConfig(
        min_margin=args.min_margin,
        min_chosen_reward=args.min_chosen_reward,
        fallback_gt_chosen=not args.no_fallback_gt_chosen,
        always_gt_chosen=args.always_gt_chosen,
    )
    reward_cfg = RewardConfig()

    print(f"Loading examples from {args.input_dataset} (split={args.split})...")
    examples = load_input_examples(args.input_dataset, args.split, args.max_samples)
    print(f"Loaded {len(examples)} examples. Loading model {args.model_name_or_path} on {device}...")
    model, processor = load_vlm_model_and_processor(
        args.model_name_or_path, args.adapter_path, device, dtype
    )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    hf_rows: list[dict[str, Any]] = []
    stats = {
        "total": len(examples),
        "pairs_kept": 0,
        "pairs_sampled_chosen": 0,
        "pairs_gt_fallback": 0,
        "dropped_low_margin_or_empty": 0,
    }

    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for ex in tqdm(examples, desc=f"Sampling K={args.num_generations} & scoring"):
            img_obj = ex["image"]
            pil_img = (
                Image.open(img_obj).convert("RGB")
                if isinstance(img_obj, (str, Path))
                else img_obj.convert("RGB")
            )

            completions = sample_k_completions(
                model=model,
                processor=processor,
                pil_image=pil_img,
                concept=ex["concept"],
                num_generations=args.num_generations,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                device=device,
            )

            pair = select_preference_pair(
                candidates=completions,
                ground_truth=ex["ground_truth"],
                reward_cfg=reward_cfg,
                pair_cfg=pair_cfg,
            )
            if pair is None:
                stats["dropped_low_margin_or_empty"] += 1
                continue

            stats["pairs_kept"] += 1
            if pair["chosen_source"] == "sampled":
                stats["pairs_sampled_chosen"] += 1
            else:
                stats["pairs_gt_fallback"] += 1

            rec = format_smpo_record(
                example_id=ex["id"],
                image_ref=ex["image_path"] or pil_img,
                concept=ex["concept"],
                is_negative=ex["is_negative"],
                pair=pair,
            )
            out_f.write(json.dumps(rec) + "\n")

            if args.hf_repo_id:
                hf_rows.append(
                    {
                        "id": rec["id"],
                        "images": [pil_img],
                        "prompt": rec["prompt"],
                        "chosen": rec["chosen"],
                        "rejected": rec["rejected"],
                        "concept": rec["concept"],
                        "is_negative": rec["is_negative"],
                        "chosen_source": rec["chosen_source"],
                        "chosen_reward": rec["chosen_reward"],
                        "rejected_reward": rec["rejected_reward"],
                        "reward_margin": rec["reward_margin"],
                    }
                )

    print("\nSMPO pair generation summary:", json.dumps(stats, indent=2))

    if args.hf_repo_id and hf_rows:
        from datasets import Dataset, Features, Image as HFImage, Sequence, Value

        print(f"Uploading Halo VLM SMPO dataset to {args.hf_repo_id} (private={args.hf_private})...")
        msg_feature = [{"role": Value("string"), "content": Value("string")}]
        ds = Dataset.from_list(
            hf_rows,
            features=Features(
                {
                    "id": Value("string"),
                    "images": Sequence(HFImage()),
                    "prompt": msg_feature,
                    "chosen": msg_feature,
                    "rejected": msg_feature,
                    "concept": Value("string"),
                    "is_negative": Value("bool"),
                    "chosen_source": Value("string"),
                    "chosen_reward": Value("float32"),
                    "rejected_reward": Value("float32"),
                    "reward_margin": Value("float32"),
                }
            ),
        )
        ds.push_to_hub(args.hf_repo_id, private=args.hf_private)
        print("Upload complete.")


if __name__ == "__main__":
    main()
