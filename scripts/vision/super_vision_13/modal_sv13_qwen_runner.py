#!/usr/bin/env python3
"""
Reusable Modal runner for the unified 13-task Super-Vision (data -> sft -> merge/push -> eval).

Run (from repo root):
  MODAL_PROFILE=rohan-95788 /Users/rohanarun/Library/Python/3.9/bin/uv run --no-project --with modal \
    modal run scripts/vision/super_vision_13/modal_sv13_runner.py --stage data
  ... --stage sft  --base-model <init ckpt or HF id> --base-yaml examples/sft/<family>/<cfg>.yaml \
        --hf-model-repo rohanarun/Super-Vision-X --merge-and-push --num-epochs 2 --learning-rate 2e-4
  ... --stage eval --base-model <baseline HF id> --target-checkpoint <hf repo or path> --max-per-task 6 \
        --report-name eval_sv13_X.json

Flags (modal local_entrypoint, underscores become dashes):
  --stage data|sft|eval|all     --base-model (SFT init / merge base; eval baseline via --baseline-model)
  --init-checkpoint (alias of base-model for SFT; wins if set)
  --base-yaml (repo-relative YAML)  --hf-model-repo  --merge-and-push  --num-epochs  --learning-rate
  --max-per-task  --report-name  --target-checkpoint  --baseline-model  --output-subdir  --hf-dataset-repo
  --lora-target-modules (optional comma-list override)  --attn-impl (optional override)
Other agents with a different model family should pass --output-subdir and --report-name to avoid clashes
(each SFT run already gets a UUID output_dir).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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

APP_NAME = "halo-sv13-qwen"
VOLUME_NAME = "halo-gemma4-seg"
MOUNT_ROOT = "/mnt/halo"

DEFAULT_INIT_MODEL = f"{MOUNT_ROOT}/checkpoints/gemma4-26b-a4b-seg-smpo-91973a45/merged-E4B-smpo"
DEFAULT_BASELINE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_BASE_YAML = "examples/sft/gemma4/gemma4-e4b-multitask-vision-sft.yaml"
DEFAULT_HF_MODEL_REPO = "rohanarun/Super-Vision"
DEFAULT_HF_DATASET_REPO = "rohanarun/Super-Vision-13-dataset"
DATA_DIR = f"{MOUNT_ROOT}/data/super_vision_13"
TRAIN_JSONL = f"{DATA_DIR}/train.jsonl"
VAL_JSONL = f"{DATA_DIR}/val.jsonl"
DEFAULT_OUTPUT_SUBDIR = "sv13-gemma4-e4b-sft"
DEFAULT_REPORT = "eval_sv13_gemma4.json"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' opencv-python-headless scipy tilelang",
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
    for sub in ("hf", "hf/datasets", "tmp", "data/super_vision_13", "checkpoints", "evals", "merged"):
        (Path(MOUNT_ROOT) / sub).mkdir(parents=True, exist_ok=True)


def _resolve_checkpoint_or_adapter(ckpt_dir: str) -> tuple[str, bool]:
    """Return (path, is_adapter), descending into latest checkpoint-* if needed."""
    p = Path(ckpt_dir)
    if not p.exists() and p.parent.is_dir():
        cands = sorted([d for d in p.parent.glob(f"{p.name}*") if d.is_dir()], key=lambda d: d.stat().st_mtime)
        if cands:
            p = cands[-1]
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
    seed: int = 42,
    lora_target_modules: str = "",
    attn_impl: str = "",
) -> tuple[dict[str, Any], str]:
    cfg = dict(base_cfg)
    out_dir = f"{MOUNT_ROOT}/checkpoints/{output_subdir}-{uuid.uuid4().hex[:8]}"
    cfg["model_name_or_path"] = init_model
    cfg["dataset"] = [dataset_source]
    cfg["expert_parallel_size"] = 1
    for k in ("fp32_experts", "fp32_router", "moe_balancing"):
        cfg.pop(k, None)
    cfg["attn_implementation"] = attn_impl or cfg.get("attn_implementation") or "eager"
    if lora_target_modules:
        cfg["lora_target_modules"] = [m.strip() for m in lora_target_modules.split(",") if m.strip()]
    cfg["learning_rate"] = float(learning_rate)
    cfg["num_train_epochs"] = float(num_train_epochs)
    cfg["output_dir"] = out_dir
    cfg["report_to"] = "none"
    cfg["seed"] = int(seed)
    return cfg, out_dir


def make_readme(
    hf_model_repo: str, base_model: str, init_model: str, epochs: float, lr: float,
    results_md: str = "_Results table is added after evaluation._", merged: bool = True,
) -> str:
    base_hub = base_model if "/" in base_model and not base_model.startswith("/") else DEFAULT_BASELINE_MODEL
    name = hf_model_repo.split("/")[-1]
    kind = "Standalone merged full weights (LoRA merged via merge_and_unload)" if merged else "LoRA adapter"
    return f"""---
license: apache-2.0
base_model: {base_hub}
library_name: transformers
pipeline_tag: image-text-to-text
tags: [vision, segmentation, grounding, reasoning, halo, whitecircle, super-vision]
---
# {name}

{kind}: one unified 13-task vision model (open-vocab seg, referring seg, pointing/counting, pose keypoints,
GUI grounding, depth/3D, doc/OCR/diagram, video tracking, counterfactual physics, meaningful absence,
gaze/intent, causal hazard, SQL-over-pixels), fine-tuned with Halo SFT.

Built for the WhiteCircle Halo competition with Halo (`whitecircle/halo:hopper-1.3.0`).
Platforms used: Modal (H200), Hugging Face, Halo.

- Base: `{base_hub}`; init checkpoint: `{init_model}` (stage-2 SMPO-merged E4B where applicable)
- Training: Halo VLM SFT + LoRA, lr={lr}, epochs={epochs}, dataset `{DEFAULT_HF_DATASET_REPO}` (private)

## Usage
```python
from transformers import AutoModelForImageTextToText, AutoProcessor
m = AutoModelForImageTextToText.from_pretrained("{hf_model_repo}", torch_dtype="bfloat16", device_map="auto")
p = AutoProcessor.from_pretrained("{hf_model_repo}")
```

## Base vs Tuned (13 tasks)
{results_md}
"""


@app.function(image=halo_image, gpu="H100", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=3 * 3600)
def run_data(hf_dataset_repo: str = DEFAULT_HF_DATASET_REPO, seed: int = 42) -> dict[str, str]:
    """Merge multitask + reasoning datasets into /mnt/halo/data/super_vision_13/{train,val}.jsonl."""
    _ensure_volume_dirs()
    volume.reload()
    cmd = ["python3", "/workspace/scripts/vision/super_vision_13/merge_13task_dataset.py"]
    if hf_dataset_repo:
        cmd += ["--hf-repo-id", hf_dataset_repo, "--hf-private"]
    _run_cmd(cmd)
    volume.commit()
    return {"train_jsonl": TRAIN_JSONL, "val_jsonl": VAL_JSONL}


def _merge_adapter(adapter_dir: str, base_model: str, merged_dir: str) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"Merging adapter {adapter_dir} into {base_model} -> {merged_dir}", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="5GB")
    try:
        proc = AutoProcessor.from_pretrained(adapter_dir)
    except Exception:
        proc = AutoProcessor.from_pretrained(base_model)
    proc.save_pretrained(merged_dir)
    return merged_dir


def _push_folder(folder: str, repo: str, readme: str, msg: str) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo, repo_type="model", ignore_patterns=["README.md"], commit_message=msg)
    api.upload_file(path_or_fileobj=readme.encode("utf-8"), path_in_repo="README.md", repo_id=repo, repo_type="model", commit_message="Update model card")
    print(f"Pushed https://huggingface.co/{repo}", flush=True)


@app.function(image=halo_image, gpu="H200", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=8 * 3600)
def run_sft(
    base_model: str = DEFAULT_INIT_MODEL,
    baseline_model: str = DEFAULT_BASELINE_MODEL,
    base_yaml: str = DEFAULT_BASE_YAML,
    dataset_source: str = TRAIN_JSONL,
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
    learning_rate: float = 2e-4,
    num_epochs: float = 2.0,
    hf_model_repo: str = DEFAULT_HF_MODEL_REPO,
    merge_and_push: bool = True,
    lora_target_modules: str = "",
    attn_impl: str = "",
    seed: int = 42,
) -> dict[str, str]:
    import yaml

    _ensure_volume_dirs()
    volume.reload()
    yaml_path = Path("/workspace") / base_yaml
    base_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    runtime, out_dir = _build_runtime_sft_config(
        base_cfg, init_model=base_model, dataset_source=dataset_source, output_subdir=output_subdir,
        learning_rate=learning_rate, num_train_epochs=num_epochs, seed=seed,
        lora_target_modules=lora_target_modules, attn_impl=attn_impl,
    )
    cfg_path = Path(f"{MOUNT_ROOT}/tmp/runtime_sft_{Path(out_dir).name}.yaml")
    cfg_path.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
    _run_cmd(["torchrun", "--nproc_per_node=1", "/workspace/scripts/training/sft.py", str(cfg_path)])
    volume.commit()

    result = {"output_dir": out_dir}
    resolved, is_adapter = _resolve_checkpoint_or_adapter(out_dir)
    result["resolved"] = resolved
    if merge_and_push:
        final = resolved
        if is_adapter:
            ac = json.loads((Path(resolved) / "adapter_config.json").read_text())
            merge_base = ac.get("base_model_name_or_path") or base_model
            final = _merge_adapter(resolved, merge_base, f"{MOUNT_ROOT}/merged/{Path(out_dir).name}")
            volume.commit()
        result["merged"] = final
        readme = make_readme(hf_model_repo, baseline_model, base_model, num_epochs, learning_rate, merged=is_adapter)
        _push_folder(final, hf_model_repo, readme, "Upload standalone merged Super-Vision-13 weights")
    volume.commit()
    return result


@app.function(image=halo_image, volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=3600)
def run_update_readme(hf_model_repo: str, results_md: str, base_model: str, init_model: str, epochs: float, lr: float) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    readme = make_readme(hf_model_repo, base_model, init_model, epochs, lr, results_md=results_md)
    api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=hf_model_repo, repo_type="model", commit_message="Add real 13-task eval table")


@app.function(image=halo_image, gpu="H200", volumes={MOUNT_ROOT: volume}, secrets=[HF_SECRET], timeout=3 * 3600)
def run_eval(
    target_checkpoint: str = DEFAULT_HF_MODEL_REPO,
    baseline_model: str = DEFAULT_BASELINE_MODEL,
    eval_dataset: str = VAL_JSONL,
    report_name: str = DEFAULT_REPORT,
    max_per_task: int = 6,
    seed: int = 42,
    attn_impl: str = "",
) -> str:
    _ensure_volume_dirs()
    volume.reload()
    report_path = f"{MOUNT_ROOT}/evals/{report_name}"
    cli_args = [
        "--baseline-model", baseline_model,
        "--model-name-or-path", target_checkpoint,
        "--eval-dataset", eval_dataset,
        "--output-json", report_path,
        "--max-per-task", str(max_per_task),
    ]
    if attn_impl:
        cli_args += ["--attn-implementation", attn_impl]
    wrapper = """
from scripts.vision import eval_multitask_vision as emv
from scripts.vision.super_vision_13 import eval_super_vision_13 as ev

def _prep(processor, pil_images, system_prompt, user_prompt):
    msgs = emv.build_gemma4_chat_messages(
        system_prompt=system_prompt, user_prompt=user_prompt, num_images=len(pil_images)
    )
    try:
        pt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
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
ev.main()
"""
    cmd = ["python3", "-c", wrapper, *cli_args]
    _run_cmd(cmd)
    volume.commit()
    return report_path


@app.function(image=halo_image, volumes={MOUNT_ROOT: volume}, timeout=600)
def read_report(path: str) -> str:
    volume.reload()
    return Path(path).read_text(encoding="utf-8")


def _table_md(rep: dict[str, Any]) -> str:
    b, t = rep.get("baseline", {}), rep["target"]
    rows = ["| Task | Base reward | Tuned reward | Delta | Base fmt% | Tuned fmt% |", "|---|---|---|---|---|---|"]
    for k, tv in t["per_task"].items():
        bv = b.get("per_task", {}).get(k, {})
        br, tr = bv.get("mean_reward", 0.0), tv["mean_reward"]
        rows.append(f"| {k} | {br:.3f} | {tr:.3f} | {tr - br:+.3f} | {bv.get('format_valid_rate', 0) * 100:.0f} | {tv['format_valid_rate'] * 100:.0f} |")
    bs, ts = b.get("summary", {}), t["summary"]
    rows.append(f"| **MACRO** | {bs.get('macro_reward', 0):.3f} | {ts['macro_reward']:.3f} | {ts['macro_reward'] - bs.get('macro_reward', 0):+.3f} | {bs.get('macro_format_valid_rate', 0) * 100:.0f} | {ts['macro_format_valid_rate'] * 100:.0f} |")
    return "\n".join(rows)


@app.local_entrypoint()
def main(
    stage: str = "data",
    base_model: str = DEFAULT_INIT_MODEL,
    init_checkpoint: str = "",
    train_dataset: str = TRAIN_JSONL,
    base_yaml: str = DEFAULT_BASE_YAML,
    baseline_model: str = DEFAULT_BASELINE_MODEL,
    hf_model_repo: str = DEFAULT_HF_MODEL_REPO,
    hf_dataset_repo: str = DEFAULT_HF_DATASET_REPO,
    merge_and_push: bool = False,
    num_epochs: float = 2.0,
    learning_rate: float = 2e-4,
    max_per_task: int = 6,
    report_name: str = DEFAULT_REPORT,
    target_checkpoint: str = "",
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
    lora_target_modules: str = "",
    attn_impl: str = "",
    seed: int = 42,
    update_readme: bool = True,
) -> None:
    init = init_checkpoint or base_model

    def _eval() -> str:
        rp = run_eval.remote(
            target_checkpoint=target_checkpoint or hf_model_repo, baseline_model=baseline_model,
            eval_dataset=VAL_JSONL, report_name=report_name, max_per_task=max_per_task, attn_impl=attn_impl,
        )
        txt = read_report.remote(rp)
        local = Path.cwd() / report_name
        local.write_text(txt, encoding="utf-8")
        print("Eval report:", rp, "-> local", local)
        if update_readme and hf_model_repo:
            data = json.loads(txt)
            md = _table_md(data)
            run_update_readme.remote(hf_model_repo, md, baseline_model, init, num_epochs, learning_rate)
        return rp

    if stage == "data":
        print("Dataset:", run_data.remote(hf_dataset_repo=hf_dataset_repo, seed=seed))
    elif stage == "sft":
        print("SFT:", run_sft.remote(
            base_model=init, baseline_model=baseline_model, base_yaml=base_yaml, dataset_source=train_dataset,
            output_subdir=output_subdir, learning_rate=learning_rate,
            num_epochs=num_epochs, hf_model_repo=hf_model_repo, merge_and_push=merge_and_push,
            lora_target_modules=lora_target_modules, attn_impl=attn_impl, seed=seed,
        ))
    elif stage == "eval":
        _eval()
    elif stage == "all":
        print("Dataset:", run_data.remote(hf_dataset_repo=hf_dataset_repo, seed=seed))
        res = run_sft.remote(
            base_model=init, baseline_model=baseline_model, base_yaml=base_yaml, dataset_source=train_dataset,
            output_subdir=output_subdir, learning_rate=learning_rate,
            num_epochs=num_epochs, hf_model_repo=hf_model_repo, merge_and_push=True,
            lora_target_modules=lora_target_modules, attn_impl=attn_impl, seed=seed,
        )
        print("SFT:", res)
        _eval()
    else:
        raise ValueError("--stage must be data|sft|eval|all")


def _run_self_test() -> None:
    import yaml

    cfg = yaml.safe_load((REPO_ROOT / DEFAULT_BASE_YAML).read_text(encoding="utf-8"))
    assert cfg["images_field"] == "images" and cfg["packing"] is False
    rt, out = _build_runtime_sft_config(cfg, init_model="x", dataset_source="d", output_subdir="s", learning_rate=2e-4, num_train_epochs=2.0)
    assert rt["num_train_epochs"] == 2.0 and out.startswith(f"{MOUNT_ROOT}/checkpoints/s-")
    assert "Standalone" in make_readme("a/b", "google/gemma-4-E4B-it", "i", 2.0, 2e-4)
    print("[self-test] PASS modal_sv13_runner")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a, _ = ap.parse_known_args()
    if a.self_test:
        _run_self_test()
    else:
        print("Use: MODAL_PROFILE=rohan-95788 uv run --no-project --with modal modal run scripts/vision/super_vision_13/modal_sv13_runner.py --stage data")
