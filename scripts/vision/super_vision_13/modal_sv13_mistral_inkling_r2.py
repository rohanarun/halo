#!/usr/bin/env python3
"""
Round-2 targeted curriculum Modal runner for BOTH:
  1. Ministral 3 8B (`ft-mistral`) -> standalone merged weights on `rohanarun/Super-Vision-Ministral3-8B`
  2. Inkling 2 Mini (`ft-inkling`) -> merged on Modal + exact combined r=64 PEFT LoRA on `rohanarun/Super-Vision-Inkling2-Mini`

Supports parallel SFT + merge + push + eval (standard for Ministral 3 8B; 6-shard parallel for Inkling 2 Mini).

Usage (from repo root):
  MODAL_PROFILE=rohan-95788 /Users/rohanarun/Library/Python/3.9/bin/uv run --no-project --with modal \
    modal run scripts/vision/super_vision_13/modal_sv13_mistral_inkling_r2.py --model ministral --stage all
  MODAL_PROFILE=rohan-95788 /Users/rohanarun/Library/Python/3.9/bin/uv run --no-project --with modal \
    modal run scripts/vision/super_vision_13/modal_sv13_mistral_inkling_r2.py --model inkling --stage all
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import uuid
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

APP_NAME = "halo-sv13-r2-mistral-inkling"
VOLUME_NAME = "halo-gemma4-seg"
MOUNT_ROOT = "/mnt/halo"

R2_TRAIN_JSONL = f"{MOUNT_ROOT}/data/super_vision_13_r2/train.jsonl"
VAL_JSONL = f"{MOUNT_ROOT}/data/super_vision_13/val.jsonl"

MINISTRAL_BASE_HUB = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MINISTRAL_INIT_CKPT = f"{MOUNT_ROOT}/merged/sv13-ministral3-8b-r2-f525fa4c"
MINISTRAL_YAML = "examples/sft/ministral3/ministral3-8b-super-vision-13.yaml"
MINISTRAL_HF_REPO = "rohanarun/Super-Vision-Ministral3-8B"
MINISTRAL_REPORT = "eval_sv13_ministral3_r2.json"

INKLING_BASE_HUB = "thinkingmachines/Inkling-2-Mini"
INKLING_INIT_CKPT = f"{MOUNT_ROOT}/merged/sv13-inkling2-mini-r2-9217fff6"
INKLING_R1_ADAPTER = f"{MOUNT_ROOT}/checkpoints/sv13-inkling2-mini-r2-9217fff6"
INKLING_YAML = "examples/sft/inkling2/inkling2-mini-super-vision-13.yaml"
INKLING_HF_REPO = "rohanarun/Super-Vision-Inkling2-Mini"
INKLING_REPORT = "eval_sv13_inkling2_r2.json"
INKLING_R1_REPORT = f"{MOUNT_ROOT}/evals/eval_sv13_inkling2.json"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' opencv-python-headless scipy",
        "python3 -c 'import torchvision' 2>/dev/null || pip install --no-cache-dir --no-deps torchvision",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MOUNT_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{MOUNT_ROOT}/hf/datasets",
            "TMPDIR": f"{MOUNT_ROOT}/tmp",
            "HALO_DATA_ROOT": MOUNT_ROOT,
        }
    )
    .add_local_dir(str(VISION_DIR), remote_path="/workspace/scripts/vision")
    .add_local_dir(str(SEG_DIR), remote_path="/workspace/scripts/segmentation")
    .add_local_dir(str(EXAMPLES_DIR), remote_path="/workspace/examples/sft")
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")


def _run_cmd(cmd: list[str], cwd: str = "/workspace") -> None:
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _ensure_volume_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "evals", "merged"):
        (Path(MOUNT_ROOT) / sub).mkdir(parents=True, exist_ok=True)


def _resolve_checkpoint_or_adapter(ckpt_dir: str) -> tuple[str, bool]:
    p = Path(ckpt_dir)
    if (p / "adapter_config.json").exists():
        return str(p), True
    if not (p / "config.json").exists() and p.is_dir():
        subs = sorted(
            [d for d in p.glob("checkpoint-*") if d.is_dir()],
            key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
        )
        if subs:
            return str(subs[-1]), (subs[-1] / "adapter_config.json").exists()
    return str(p), False


def _build_runtime_sft_config(
    base_cfg: dict[str, Any],
    *,
    init_model: str,
    dataset_source: str,
    output_subdir: str,
    learning_rate: float,
    num_train_epochs: float,
    max_steps: int = -1,
    seed: int = 2026,
    attn_impl: str = "eager",
) -> tuple[dict[str, Any], str]:
    cfg = dict(base_cfg)
    out_dir = f"{MOUNT_ROOT}/checkpoints/{output_subdir}-{uuid.uuid4().hex[:8]}"
    cfg["model_name_or_path"] = init_model
    cfg["dataset"] = [dataset_source]
    cfg["expert_parallel_size"] = 1
    for k in ("fp32_experts", "fp32_router", "moe_balancing"):
        cfg.pop(k, None)
    cfg["attn_implementation"] = attn_impl
    cfg["learning_rate"] = float(learning_rate)
    cfg["num_train_epochs"] = float(num_train_epochs)
    if max_steps > 0:
        cfg["max_steps"] = int(max_steps)
    cfg["output_dir"] = out_dir
    cfg["save_steps"] = 250
    cfg["eval_steps"] = 250
    cfg["report_to"] = "none"
    cfg["seed"] = int(seed)
    return cfg, out_dir


def _merge_adapter(adapter_dir: str, base_model: str, merged_dir: str) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"Merging adapter {adapter_dir} into {base_model} -> {merged_dir}", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="5GB")
    try:
        proc = AutoProcessor.from_pretrained(adapter_dir, trust_remote_code=True)
    except Exception:
        proc = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    proc.save_pretrained(merged_dir)
    del model
    gc.collect()
    return merged_dir


def _combine_sequential_loras(
    r1_adapter_dir: str,
    r2_adapter_dir: str,
    out_dir: str,
    base_model_hub: str,
) -> str:
    """Exact rank-(r1+r2) combination of two sequential LoRA adapters on identical linear modules."""
    import shutil
    import torch
    from safetensors.torch import load_file, save_file

    r1_path, is_a1 = _resolve_checkpoint_or_adapter(r1_adapter_dir)
    r2_path, is_a2 = _resolve_checkpoint_or_adapter(r2_adapter_dir)
    assert is_a1 and is_a2, f"Expected two PEFT adapters: {r1_path} ({is_a1}), {r2_path} ({is_a2})"

    cfg1 = json.loads((Path(r1_path) / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((Path(r2_path) / "adapter_config.json").read_text(encoding="utf-8"))
    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    r_comb = r1 + r2
    alpha_comb = s1 * r_comb  # keep scaling == s1; scale B2 by (s2/s1) if different
    b2_scale = s2 / s1

    w1 = load_file(str(Path(r1_path) / "adapter_model.safetensors"))
    w2 = load_file(str(Path(r2_path) / "adapter_model.safetensors"))
    assert set(w1.keys()) == set(w2.keys()), f"Key mismatch between R1 and R2 adapters: {len(w1)} vs {len(w2)}"

    combined: dict[str, torch.Tensor] = {}
    for k in sorted(w1.keys()):
        t1, t2 = w1[k], w2[k]
        if ".lora_A." in k:
            combined[k] = torch.cat([t1, t2], dim=0).contiguous()
        elif ".lora_B." in k:
            t2_scaled = t2 if abs(b2_scale - 1.0) < 1e-8 else (t2.float() * b2_scale).to(t2.dtype)
            combined[k] = torch.cat([t1, t2_scaled], dim=1).contiguous()
        else:
            combined[k] = t2

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(combined, str(out / "adapter_model.safetensors"))

    comb_cfg = dict(cfg2)
    comb_cfg["base_model_name_or_path"] = base_model_hub
    comb_cfg["r"] = r_comb
    comb_cfg["lora_alpha"] = int(round(alpha_comb)) if abs(alpha_comb - round(alpha_comb)) < 1e-6 else alpha_comb
    (out / "adapter_config.json").write_text(json.dumps(comb_cfg, indent=2), encoding="utf-8")

    # Copy tokenizer/chat files from r2_path if present
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        src = Path(r2_path) / fname
        if src.exists():
            shutil.copy2(src, out / fname)
    print(f"Combined R1 ({r1_path}, r={r1}) + R2 ({r2_path}, r={r2}) -> {out_dir} (r={r_comb}, alpha={comb_cfg['lora_alpha']})", flush=True)
    return str(out)


def _push_folder(folder: str, repo: str, readme: str, msg: str) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=folder,
        repo_id=repo,
        repo_type="model",
        ignore_patterns=["README.md"],
        commit_message=msg,
    )
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="model",
        commit_message="Update model card",
    )
    print(f"Pushed https://huggingface.co/{repo}", flush=True)


def make_readme(
    *,
    hf_model_repo: str,
    base_hub: str,
    init_ckpt: str,
    epochs: float,
    lr: float,
    merged: bool,
    results_md: str = "_Round-2 evaluation table pending._",
) -> str:
    name = hf_model_repo.split("/")[-1]
    lib = "transformers" if merged else "peft"
    kind = (
        "Standalone merged full weights (Round-1 + Round-2 LoRA merged via `merge_and_unload`)"
        if merged
        else "Exact combined Round-1 + Round-2 PEFT LoRA adapter (`r=64`, `lora_alpha=128`) on top of base weights"
    )
    if merged:
        usage = f"""```python
from transformers import AutoModelForImageTextToText, AutoProcessor
model = AutoModelForImageTextToText.from_pretrained("{hf_model_repo}", torch_dtype="bfloat16", device_map="auto")
processor = AutoProcessor.from_pretrained("{hf_model_repo}")
```"""
    else:
        usage = f"""```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
base = AutoModelForImageTextToText.from_pretrained("{base_hub}", torch_dtype="bfloat16", device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(base, "{hf_model_repo}")
processor = AutoProcessor.from_pretrained("{base_hub}", trust_remote_code=True)
```"""
    return f"""---
license: apache-2.0
base_model: {base_hub}
library_name: {lib}
pipeline_tag: image-text-to-text
tags: [vision, segmentation, grounding, reasoning, halo, whitecircle, super-vision]
---
# {name}

{kind}: one unified 13-task vision model (open-vocab seg, referring seg, pointing/counting, pose keypoints,
GUI grounding, depth/3D, doc/OCR/diagram, video tracking, counterfactual physics, meaningful absence,
gaze/intent, causal hazard, SQL-over-pixels), trained in 2 rounds of Halo VLM SFT (Round-1 unified 13-task + Round-2 hard-task targeted curriculum).

Built for the WhiteCircle Halo competition with Halo (`whitecircle/halo:hopper-1.3.0`).
Platforms used: Modal (H200), Hugging Face, Halo.

- Base: `{base_hub}`
- Round-2 init: `{init_ckpt}`
- Round-2 training: Halo VLM SFT + LoRA (`r=32`, `alpha=64`), `lr={lr}`, `epochs={epochs}`, targeted curriculum dataset `/mnt/halo/data/super_vision_13_r2/train.jsonl`

## Usage
{usage}

## Base vs Round-2 Tuned (13 tasks)
{results_md}
"""


def _table_md(rep: dict[str, Any]) -> str:
    b, t = rep.get("baseline", {}), rep["target"]
    rows = ["| Task | Base reward | Tuned reward | Delta | Base fmt% | Tuned fmt% |", "|---|---|---|---|---|---|"]
    for k, tv in t["per_task"].items():
        bv = b.get("per_task", {}).get(k, {})
        br, tr = bv.get("mean_reward", 0.0), tv["mean_reward"]
        rows.append(
            f"| {k} | {br:.3f} | {tr:.3f} | {tr - br:+.3f} | {bv.get('format_valid_rate', 0) * 100:.0f} | {tv['format_valid_rate'] * 100:.0f} |"
        )
    bs, ts = b.get("summary", {}), t["summary"]
    rows.append(
        f"| **MACRO** | {bs.get('macro_reward', 0):.3f} | {ts['macro_reward']:.3f} | {ts['macro_reward'] - bs.get('macro_reward', 0):+.3f} | {bs.get('macro_format_valid_rate', 0) * 100:.0f} | {ts['macro_format_valid_rate'] * 100:.0f} |"
    )
    return "\n".join(rows)


@app.function(image=halo_image, gpu="H200", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=8 * 3600)
def run_ministral_sft_merge_push(
    dataset_source: str = R2_TRAIN_JSONL,
    init_model: str = MINISTRAL_INIT_CKPT,
    learning_rate: float = 8e-5,
    num_epochs: float = 1.2,
    max_steps: int = -1,
    seed: int = 2026,
    push_hf: bool = True,
) -> dict[str, str]:
    import yaml

    _ensure_volume_dirs()
    volume.reload()
    base_cfg = yaml.safe_load((Path("/workspace") / MINISTRAL_YAML).read_text(encoding="utf-8"))
    runtime, out_dir = _build_runtime_sft_config(
        base_cfg,
        init_model=init_model,
        dataset_source=dataset_source,
        output_subdir="sv13-ministral3-8b-r3",
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        seed=seed,
        attn_impl="eager",
    )
    cfg_path = Path(f"{MOUNT_ROOT}/tmp/runtime_sft_{Path(out_dir).name}.yaml")
    cfg_path.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
    _run_cmd(["torchrun", "--nproc_per_node=1", "/workspace/scripts/training/sft.py", str(cfg_path)])
    volume.commit()

    resolved, is_adapter = _resolve_checkpoint_or_adapter(out_dir)
    merged_dir = f"{MOUNT_ROOT}/merged/{Path(out_dir).name}"
    if is_adapter:
        final = _merge_adapter(resolved, init_model, merged_dir)
    else:
        final = resolved
    volume.commit()

    if push_hf:
        readme = make_readme(
            hf_model_repo=MINISTRAL_HF_REPO,
            base_hub=MINISTRAL_BASE_HUB,
            init_ckpt=init_model,
            epochs=num_epochs,
            lr=learning_rate,
            merged=True,
        )
        _push_folder(final, MINISTRAL_HF_REPO, readme, "Upload Round-2 standalone merged Super-Vision-13 Ministral-3-8B weights")
    return {"output_dir": out_dir, "resolved": resolved, "merged": final}


@app.function(image=halo_image, gpu="H200", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=8 * 3600)
def run_inkling_sft_merge_push(
    dataset_source: str = R2_TRAIN_JSONL,
    init_model: str = INKLING_INIT_CKPT,
    learning_rate: float = 8e-5,
    num_epochs: float = 1.2,
    max_steps: int = -1,
    seed: int = 2026,
    push_hf: bool = True,
) -> dict[str, str]:
    import yaml

    _ensure_volume_dirs()
    volume.reload()
    base_cfg = yaml.safe_load((Path("/workspace") / INKLING_YAML).read_text(encoding="utf-8"))
    runtime, out_dir = _build_runtime_sft_config(
        base_cfg,
        init_model=init_model,
        dataset_source=dataset_source,
        output_subdir="sv13-inkling2-mini-r3",
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        seed=seed,
        attn_impl="eager",
    )
    cfg_path = Path(f"{MOUNT_ROOT}/tmp/runtime_sft_{Path(out_dir).name}.yaml")
    cfg_path.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
    _run_cmd(["torchrun", "--nproc_per_node=1", "/workspace/scripts/training/sft.py", str(cfg_path)])
    volume.commit()

    resolved, is_adapter = _resolve_checkpoint_or_adapter(out_dir)
    merged_dir = f"{MOUNT_ROOT}/merged/{Path(out_dir).name}"
    if is_adapter:
        final = _merge_adapter(resolved, init_model, merged_dir)
    else:
        final = resolved
    volume.commit()

    combined_adapter_dir = f"{MOUNT_ROOT}/merged/{Path(out_dir).name}-combined-lora"
    if is_adapter:
        _combine_sequential_loras(INKLING_R1_ADAPTER, resolved, combined_adapter_dir, INKLING_BASE_HUB)
        volume.commit()
        if push_hf:
            readme = make_readme(
                hf_model_repo=INKLING_HF_REPO,
                base_hub=INKLING_BASE_HUB,
                init_ckpt=init_model,
                epochs=num_epochs,
                lr=learning_rate,
                merged=False,
            )
            _push_folder(
                combined_adapter_dir,
                INKLING_HF_REPO,
                readme,
                "Upload Round-2 exact combined r=64 PEFT LoRA adapter for Inkling-2-Mini",
            )
    return {
        "output_dir": out_dir,
        "resolved": resolved,
        "merged": final,
        "combined_adapter": combined_adapter_dir,
    }


@app.function(image=halo_image, gpu="H200", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=3 * 3600)
def run_ministral_eval(
    target_checkpoint: str,
    report_name: str = MINISTRAL_REPORT,
    max_per_task: int = 6,
) -> dict[str, Any]:
    _ensure_volume_dirs()
    volume.reload()
    report_path = f"{MOUNT_ROOT}/evals/{report_name}"
    cmd = [
        "python3",
        "/workspace/scripts/vision/super_vision_13/eval_super_vision_13.py",
        "--baseline-model",
        MINISTRAL_BASE_HUB,
        "--model-name-or-path",
        target_checkpoint,
        "--eval-dataset",
        VAL_JSONL,
        "--output-json",
        report_path,
        "--max-per-task",
        str(max_per_task),
        "--max-new-tokens",
        "1024",
    ]
    _run_cmd(cmd)
    volume.commit()
    return {"report_path": report_path, "report_text": Path(report_path).read_text(encoding="utf-8")}


@app.function(image=halo_image, gpu="H200", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=2 * 3600)
def run_inkling_eval_shard(
    target_checkpoint: str,
    shard_idx: int,
    num_shards: int = 6,
    max_per_task: int = 6,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    import torch

    sys.path.insert(0, "/workspace")
    from scripts.vision import eval_multitask_vision as emv
    from scripts.vision.super_vision_13 import eval_super_vision_13 as esv

    volume.reload()
    t0 = time.perf_counter()
    examples = esv.load_examples(VAL_JSONL, max_per_task=max_per_task, tasks=None)
    shard_items = [(i, ex) for i, ex in enumerate(examples) if i % num_shards == shard_idx]
    model, processor = esv.load_model(target_checkpoint, None, "eager", "bf16")
    preds: list[tuple[int, str]] = []
    for j, (orig_idx, ex) in enumerate(shard_items):
        imgs = emv._load_pil_images(ex["images"], images_root=None)
        try:
            pred = emv.generate_prediction(
                model, processor, imgs, ex["system_prompt"], ex["prompt"], max_new_tokens, 0.0
            )
        except Exception as exc:
            print(f"[warn] shard={shard_idx} {ex['id']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            pred = ""
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        preds.append((orig_idx, pred))
        print(f"  [inkling shard {shard_idx}/{num_shards}] {j + 1}/{len(shard_items)} ({ex['task']})", flush=True)
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"shard_idx": shard_idx, "preds": preds, "elapsed_sec": round(time.perf_counter() - t0, 2)}


@app.function(image=halo_image, volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=1800)
def aggregate_inkling_eval(
    target_checkpoint: str,
    shard_results: list[dict[str, Any]],
    report_name: str = INKLING_REPORT,
    max_per_task: int = 6,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    sys.path.insert(0, "/workspace")
    from scripts.vision.super_vision_13 import eval_super_vision_13 as esv

    volume.reload()
    examples = esv.load_examples(VAL_JSONL, max_per_task=max_per_task, tasks=None)
    pred_map: dict[int, str] = {}
    total_sec = 0.0
    for sr in shard_results:
        total_sec = max(total_sec, float(sr.get("elapsed_sec", 0.0)))
        for idx, pred in sr["preds"]:
            pred_map[int(idx)] = str(pred)
    assert len(pred_map) == len(examples), f"Expected {len(examples)} preds, got {len(pred_map)}"
    preds = [pred_map[i] for i in range(len(examples))]

    tuned = esv.aggregate(examples, preds)
    tuned.update(model=target_checkpoint, adapter=None, elapsed_sec=round(total_sec, 2))

    # Reuse exact deterministic baseline (temperature=0.0, max_new_tokens=512) from Round-1 report
    r1_rep = json.loads(Path(INKLING_R1_REPORT).read_text(encoding="utf-8"))
    base = r1_rep["baseline"]
    base_ids = [e["id"] for e in base["per_example"]]
    cur_ids = [e["id"] for e in examples]
    assert base_ids == cur_ids, "Example ID mismatch with Round-1 baseline!"

    report = {
        "eval_dataset": VAL_JSONL,
        "max_per_task": max_per_task,
        "max_new_tokens": max_new_tokens,
        "temperature": 0.0,
        "tasks": list(esv.ALL_TASKS),
        "baseline": base,
        "target": tuned,
    }
    print(esv.format_table(base, tuned), flush=True)
    report_path = f"{MOUNT_ROOT}/evals/{report_name}"
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    Path(report_path).write_text(txt, encoding="utf-8")
    volume.commit()
    return {"report_path": report_path, "report_text": txt}


@app.function(image=halo_image, volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=600)
def run_update_readme(
    hf_model_repo: str,
    base_hub: str,
    init_ckpt: str,
    epochs: float,
    lr: float,
    merged: bool,
    results_md: str,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    readme = make_readme(
        hf_model_repo=hf_model_repo,
        base_hub=base_hub,
        init_ckpt=init_ckpt,
        epochs=epochs,
        lr=lr,
        merged=merged,
        results_md=results_md,
    )
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=hf_model_repo,
        repo_type="model",
        commit_message="Update README with Round-2 13-task eval table",
    )
    print(f"Updated README on https://huggingface.co/{hf_model_repo}", flush=True)


@app.local_entrypoint()
def main(
    model: str = "ministral",
    stage: str = "all",
    learning_rate: float = 8e-5,
    num_epochs: float = 1.2,
    max_steps: int = -1,
    target_checkpoint: str = "",
    num_shards: int = 6,
    update_readme: bool = True,
) -> None:
    local_dir = REPO_ROOT / "data" / "smoke_inspect"
    local_dir.mkdir(parents=True, exist_ok=True)

    if model == "ministral":
        ckpt = target_checkpoint
        if stage in ("sft", "all"):
            res = run_ministral_sft_merge_push.remote(
                learning_rate=learning_rate,
                num_epochs=num_epochs,
                max_steps=max_steps,
                push_hf=True,
            )
            print("Ministral R2 SFT result:", res)
            ckpt = res["merged"]
        if stage in ("eval", "all"):
            assert ckpt, "Pass --target-checkpoint for --stage eval"
            ev = run_ministral_eval.remote(target_checkpoint=ckpt)
            out_path = local_dir / MINISTRAL_REPORT
            out_path.write_text(ev["report_text"], encoding="utf-8")
            print(f"Saved Ministral R2 eval -> {out_path}")
            if update_readme:
                rep = json.loads(ev["report_text"])
                run_update_readme.remote(
                    MINISTRAL_HF_REPO,
                    MINISTRAL_BASE_HUB,
                    MINISTRAL_INIT_CKPT,
                    num_epochs,
                    learning_rate,
                    True,
                    _table_md(rep),
                )
    elif model == "inkling":
        ckpt = target_checkpoint
        if stage in ("sft", "all"):
            res = run_inkling_sft_merge_push.remote(
                learning_rate=learning_rate,
                num_epochs=num_epochs,
                max_steps=max_steps,
                push_hf=True,
            )
            print("Inkling R2 SFT result:", res)
            ckpt = res["merged"]
        if stage in ("eval", "all"):
            assert ckpt, "Pass --target-checkpoint for --stage eval"
            shard_results = list(
                run_inkling_eval_shard.map(
                    [ckpt] * num_shards,
                    list(range(num_shards)),
                    [num_shards] * num_shards,
                )
            )
            ev = aggregate_inkling_eval.remote(target_checkpoint=ckpt, shard_results=shard_results)
            out_path = local_dir / INKLING_REPORT
            out_path.write_text(ev["report_text"], encoding="utf-8")
            print(f"Saved Inkling R2 eval -> {out_path}")
            if update_readme:
                rep = json.loads(ev["report_text"])
                run_update_readme.remote(
                    INKLING_HF_REPO,
                    INKLING_BASE_HUB,
                    INKLING_INIT_CKPT,
                    num_epochs,
                    learning_rate,
                    False,
                    _table_md(rep),
                )
    else:
        raise ValueError("--model must be ministral|inkling")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args, _ = ap.parse_known_args()
    if args.self_test:
        import yaml

        for y in (MINISTRAL_YAML, INKLING_YAML):
            cfg = yaml.safe_load((REPO_ROOT / y).read_text(encoding="utf-8"))
            rt, out = _build_runtime_sft_config(
                cfg, init_model="x", dataset_source=R2_TRAIN_JSONL, output_subdir="t", learning_rate=8e-5, num_train_epochs=1.2
            )
            assert rt["learning_rate"] == 8e-5 and rt["num_train_epochs"] == 1.2
            assert rt["dataset"] == [R2_TRAIN_JSONL]
        print("[self-test] PASS modal_sv13_mistral_inkling_r2")
