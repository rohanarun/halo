#!/usr/bin/env python3
"""
Parallel sharded FULL-146 held-out 13-task benchmark runner on Modal H200.

Evaluates ALL 146 examples of `/mnt/halo/data/super_vision_13/val.jsonl`
(both Base and Tuned) for:
  - gemma4:     google/gemma-4-E4B-it vs /mnt/halo/merged/sv13-gemma4-e4b-r2-75aff1db
  - qwen35:     Qwen/Qwen3.5-9B vs /mnt/halo/merged/sv13-qwen35-9b-r2-sft-e7e808c8 (enable_thinking=False)
  - ministral3: mistralai/Ministral-3-8B-Instruct-2512-BF16 vs /mnt/halo/merged/sv13-ministral3-8b-r3-27eacab7
  - inkling2:   thinkingmachines/Inkling-2-Mini vs /mnt/halo/merged/sv13-inkling2-mini-r3-9c9dc607 (max_new_tokens=512)

Saves to `/mnt/halo/evals/bench146_<model>.json` AND downloads to
`data/benchmarks/full_146/bench146_<model>.json`.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

os.environ.setdefault("MODAL_PROFILE", "rohan-95788")

_SCRIPT_PATH = Path(__file__).resolve()
if len(_SCRIPT_PATH.parents) >= 4 and (_SCRIPT_PATH.parents[3] / "scripts" / "vision").exists():
    REPO_ROOT = _SCRIPT_PATH.parents[3]
else:
    REPO_ROOT = Path("/workspace")

VISION_DIR = REPO_ROOT / "scripts" / "vision"
SEG_DIR = REPO_ROOT / "scripts" / "segmentation"
EXAMPLES_DIR = REPO_ROOT / "examples" / "sft"

APP_NAME = "halo-sv13-bench146"
VOLUME_NAME = "halo-gemma4-seg"
MOUNT_ROOT = "/mnt/halo"
VAL_JSONL = f"{MOUNT_ROOT}/data/super_vision_13/val.jsonl"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "gemma4": {
        "baseline": "google/gemma-4-E4B-it",
        "target": f"{MOUNT_ROOT}/merged/sv13-gemma4-e4b-r2-75aff1db",
        "report_name": "bench146_gemma4.json",
        "attn_impl": "eager",
        "max_new_tokens": 1024,
        "num_shards": 2,
        "use_qwen_image": False,
        "disable_thinking": False,
    },
    "qwen35": {
        "baseline": "Qwen/Qwen3.5-9B",
        "target": f"{MOUNT_ROOT}/merged/sv13-qwen35-9b-r2-sft-e7e808c8",
        "report_name": "bench146_qwen35.json",
        "attn_impl": "auto",
        "max_new_tokens": 1024,
        "num_shards": 2,
        "use_qwen_image": True,
        "disable_thinking": True,
    },
    "ministral3": {
        "baseline": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "target": f"{MOUNT_ROOT}/merged/sv13-ministral3-8b-r3-27eacab7",
        "report_name": "bench146_ministral3.json",
        "attn_impl": "auto",
        "max_new_tokens": 1024,
        "num_shards": 2,
        "use_qwen_image": False,
        "disable_thinking": False,
    },
    "inkling2": {
        "baseline": "thinkingmachines/Inkling-2-Mini",
        "target": f"{MOUNT_ROOT}/merged/sv13-inkling2-mini-r3-9c9dc607",
        "report_name": "bench146_inkling2.json",
        "attn_impl": "eager",
        "max_new_tokens": 512,
        "num_shards": 6,
        "use_qwen_image": False,
        "disable_thinking": False,
    },
}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

_ENV = {
    "PYTHONPATH": "/workspace",
    "HALO_IN_CONTAINER": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{MOUNT_ROOT}/hf",
    "HF_DATASETS_CACHE": f"{MOUNT_ROOT}/hf/datasets",
    "TMPDIR": f"{MOUNT_ROOT}/tmp",
    "HALO_DATA_ROOT": MOUNT_ROOT,
}

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' opencv-python-headless scipy",
        "python3 -c 'import torchvision' 2>/dev/null || pip install --no-cache-dir --no-deps torchvision",
    )
    .env(_ENV)
    .add_local_dir(str(VISION_DIR), remote_path="/workspace/scripts/vision")
    .add_local_dir(str(SEG_DIR), remote_path="/workspace/scripts/segmentation")
    .add_local_dir(str(EXAMPLES_DIR), remote_path="/workspace/examples/sft")
)

halo_image_qwen = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' opencv-python-headless scipy tilelang",
        "python3 -c 'import torchvision' 2>/dev/null || pip install --no-cache-dir --no-deps torchvision",
    )
    .env(_ENV)
    .add_local_dir(str(VISION_DIR), remote_path="/workspace/scripts/vision")
    .add_local_dir(str(SEG_DIR), remote_path="/workspace/scripts/segmentation")
    .add_local_dir(str(EXAMPLES_DIR), remote_path="/workspace/examples/sft")
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")


def _run_shard_impl(
    model_id: str,
    shard_idx: int,
    num_shards: int,
    attn_impl: str,
    max_new_tokens: int,
    disable_thinking: bool,
    tag: str,
) -> dict[str, Any]:
    import torch

    sys.path.insert(0, "/workspace")
    from scripts.vision import eval_multitask_vision as emv
    from scripts.vision.super_vision_13 import eval_super_vision_13 as esv

    if disable_thinking:
        def _prep(processor, pil_images, system_prompt, user_prompt):
            msgs = emv.build_gemma4_chat_messages(
                system_prompt=system_prompt, user_prompt=user_prompt, num_images=len(pil_images)
            )
            try:
                pt = processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                pt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if len(pil_images) == 0:
                inp = processor(text=[pt], return_tensors="pt")
            elif len(pil_images) == 1:
                inp = processor(text=[pt], images=[pil_images[0]], return_tensors="pt")
            else:
                try:
                    inp = processor(text=[pt], images=[pil_images], return_tensors="pt")
                except (ValueError, TypeError):
                    inp = processor(text=pt, images=pil_images, return_tensors="pt")
            return pt, inp

        emv.prepare_processor_inputs = _prep

    volume.reload()
    t_wall0 = time.perf_counter()
    examples = esv.load_examples(VAL_JSONL, max_per_task=None, tasks=None)
    shard_items = [(i, ex) for i, ex in enumerate(examples) if i % num_shards == shard_idx]
    print(
        f"[{tag}] shard {shard_idx}/{num_shards}: loading {model_id} for {len(shard_items)}/{len(examples)} examples",
        flush=True,
    )

    t_load0 = time.perf_counter()
    model, processor = esv.load_model(model_id, None, attn_impl, "bf16")
    load_sec = time.perf_counter() - t_load0

    preds: list[tuple[int, str, float]] = []
    for j, (orig_idx, ex) in enumerate(shard_items):
        imgs = emv._load_pil_images(ex["images"], images_root=None)
        t_ex0 = time.perf_counter()
        try:
            pred = emv.generate_prediction(
                model, processor, imgs, ex["system_prompt"], ex["prompt"], max_new_tokens, 0.0
            )
        except Exception as exc:
            print(f"[warn] {tag} shard={shard_idx} {ex['id']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            pred = ""
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        ex_sec = round(time.perf_counter() - t_ex0, 4)
        preds.append((orig_idx, pred, ex_sec))
        if (j + 1) % 5 == 0 or j + 1 == len(shard_items):
            print(f"  [{tag} shard {shard_idx}/{num_shards}] {j + 1}/{len(shard_items)} ({ex['task']}, {ex_sec:.1f}s)", flush=True)

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wall_sec = round(time.perf_counter() - t_wall0, 2)
    return {
        "shard_idx": shard_idx,
        "preds": preds,
        "load_sec": round(load_sec, 2),
        "wall_sec": wall_sec,
    }


@app.function(image=halo_image, gpu="H200", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=3 * 3600)
def run_eval_shard(
    model_id: str,
    shard_idx: int,
    num_shards: int,
    attn_impl: str,
    max_new_tokens: int,
    disable_thinking: bool,
    tag: str,
) -> dict[str, Any]:
    return _run_shard_impl(model_id, shard_idx, num_shards, attn_impl, max_new_tokens, disable_thinking, tag)


@app.function(image=halo_image_qwen, gpu="H200", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=3 * 3600)
def run_eval_shard_qwen(
    model_id: str,
    shard_idx: int,
    num_shards: int,
    attn_impl: str,
    max_new_tokens: int,
    disable_thinking: bool,
    tag: str,
) -> dict[str, Any]:
    return _run_shard_impl(model_id, shard_idx, num_shards, attn_impl, max_new_tokens, disable_thinking, tag)


def _merge_shards(
    esv: Any,
    examples: list[dict[str, Any]],
    shard_results: list[dict[str, Any]],
    model_id: str,
) -> dict[str, Any]:
    pred_map: dict[int, str] = {}
    lat_map: dict[int, float] = {}
    wall_max = 0.0
    load_secs: list[float] = []
    for sr in shard_results:
        wall_max = max(wall_max, float(sr.get("wall_sec", 0.0)))
        load_secs.append(float(sr.get("load_sec", 0.0)))
        for idx, pred, ex_sec in sr["preds"]:
            pred_map[int(idx)] = str(pred)
            lat_map[int(idx)] = float(ex_sec)
    assert len(pred_map) == len(examples), f"Expected {len(examples)} preds for {model_id}, got {len(pred_map)}"
    preds = [pred_map[i] for i in range(len(examples))]
    lats = [lat_map[i] for i in range(len(examples))]

    res = esv.aggregate(examples, preds)
    for item, lat in zip(res["per_example"], lats):
        item["latency_sec"] = round(lat, 4)

    infer_total_sec = sum(lats)
    avg_load_sec = sum(load_secs) / len(load_secs) if load_secs else 0.0
    res.update(
        model=model_id,
        adapter=None,
        elapsed_sec=round(infer_total_sec + avg_load_sec, 2),
        inference_sec=round(infer_total_sec, 2),
        mean_latency_sec=round(infer_total_sec / len(examples), 4) if examples else 0.0,
        load_sec=round(avg_load_sec, 2),
        wall_elapsed_sec=round(wall_max, 2),
        num_shards=len(shard_results),
    )
    return res


@app.function(image=halo_image, volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=1800)
def aggregate_full146(
    model_key: str,
    base_shards: list[dict[str, Any]],
    tuned_shards: list[dict[str, Any]],
) -> dict[str, Any]:
    sys.path.insert(0, "/workspace")
    from scripts.vision.super_vision_13 import eval_super_vision_13 as esv

    spec = MODEL_SPECS[model_key]
    volume.reload()
    examples = esv.load_examples(VAL_JSONL, max_per_task=None, tasks=None)
    base = _merge_shards(esv, examples, base_shards, spec["baseline"])
    tuned = _merge_shards(esv, examples, tuned_shards, spec["target"])

    report = {
        "eval_dataset": VAL_JSONL,
        "max_per_task": None,
        "max_new_tokens": spec["max_new_tokens"],
        "temperature": 0.0,
        "tasks": list(esv.ALL_TASKS),
        "baseline": base,
        "target": tuned,
    }
    print(f"\n=== FULL-146 RESULTS: {model_key} ===", flush=True)
    print(esv.format_table(base, tuned), flush=True)

    report_path = f"{MOUNT_ROOT}/evals/{spec['report_name']}"
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    Path(report_path).write_text(txt, encoding="utf-8")
    volume.commit()
    return {"report_path": report_path, "report_text": txt}


@app.local_entrypoint()
def main(model: str = "gemma4", num_shards: int = 0) -> None:
    if model not in MODEL_SPECS:
        raise ValueError(f"--model must be one of {list(MODEL_SPECS)}")
    spec = MODEL_SPECS[model]
    k = num_shards if num_shards > 0 else int(spec["num_shards"])
    fn = run_eval_shard_qwen if spec["use_qwen_image"] else run_eval_shard

    print(
        f"Launching FULL-146 benchmark for {model}: {k} base shards + {k} tuned shards "
        f"(max_new_tokens={spec['max_new_tokens']}, disable_thinking={spec['disable_thinking']})",
        flush=True,
    )

    # Spawn all Base and Tuned shards in parallel!
    base_calls = [
        fn.spawn(
            spec["baseline"],
            i,
            k,
            spec["attn_impl"],
            spec["max_new_tokens"],
            spec["disable_thinking"],
            f"{model}-base",
        )
        for i in range(k)
    ]
    tuned_calls = [
        fn.spawn(
            spec["target"],
            i,
            k,
            spec["attn_impl"],
            spec["max_new_tokens"],
            spec["disable_thinking"],
            f"{model}-tuned",
        )
        for i in range(k)
    ]

    base_shards = [c.get() for c in base_calls]
    tuned_shards = [c.get() for c in tuned_calls]

    out = aggregate_full146.remote(model, base_shards, tuned_shards)
    local_dir = REPO_ROOT / "data" / "benchmarks" / "full_146"
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / spec["report_name"]
    local_path.write_text(out["report_text"], encoding="utf-8")
    print(f"Saved {out['report_path']} -> {local_path}", flush=True)
