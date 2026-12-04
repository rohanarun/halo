#!/usr/bin/env python3
"""
Modal GPU runner for Gemma 4 E4B Reasoning Token-Native Vision SFT & Evaluation in Halo.

Uses:
  - Modal profile `rohan-95788` (enforced via MODAL_PROFILE=rohan-95788)
  - Modal secret `huggingface-secret` (providing HF_TOKEN)
  - Persistent Modal Volume v2 `halo-gemma4-seg` mounted at `/mnt/halo`
  - Prebuilt Halo container `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (H100 / H200)
    with local `scripts/vision`, `scripts/segmentation`, and
    `examples/sft/gemma4/gemma4-e4b-reasoning-vision-sft.yaml` mounted into `/workspace`.

Stages supported via `--stage`:
  1. `data` : (H100) Run `scripts/vision/reasoning/build_reasoning_dataset.py` to generate
              `/mnt/halo/data/reasoning_vision/train.jsonl` and `val.jsonl`
  2. `sft`  : (H200) Run Halo VLM SFT (`torchrun --nproc_per_node=1 /workspace/scripts/training/sft.py`)
              initialized from `/mnt/halo/checkpoints/gemma4-26b-a4b-seg-smpo-91973a45/merged-E4B-smpo`
              on `/mnt/halo/data/reasoning_vision/train.jsonl` (lr=2e-4, epochs=3.0, UUID output_dir)
              and push LoRA adapter to `rohanarun/Super-Vision-v2`
  3. `eval` : (H200) Run `scripts/vision/eval_reasoning_vision.py` comparing Base
              `google/gemma-4-E4B-it` vs the newly trained reasoning checkpoint on
              `/mnt/halo/data/reasoning_vision/val.jsonl` (`--max-per-task 8`), saving
              `/mnt/halo/evals/eval_reasoning_base_vs_tuned.json`
  4. `all`  : Run `data` -> `sft` -> `eval` end-to-end in sequence.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import modal

# Default to profile `rohan-95788` unless caller explicitly overrides MODAL_PROFILE.
os.environ.setdefault("MODAL_PROFILE", "rohan-95788")

_SCRIPT_PATH = Path(__file__).resolve()
if len(_SCRIPT_PATH.parents) >= 4 and (_SCRIPT_PATH.parents[3] / "scripts" / "vision").exists():
    REPO_ROOT = _SCRIPT_PATH.parents[3]
else:
    REPO_ROOT = Path("/workspace")

VISION_DIR = REPO_ROOT / "scripts" / "vision"
SEG_DIR = REPO_ROOT / "scripts" / "segmentation"
SFT_CFG_LOCAL = REPO_ROOT / "examples" / "sft" / "gemma4" / "gemma4-e4b-reasoning-vision-sft.yaml"

APP_NAME = "halo-gemma4-reasoning-vision"
VOLUME_NAME = "halo-gemma4-seg"
MOUNT_ROOT = "/mnt/halo"

DEFAULT_INIT_MODEL = f"{MOUNT_ROOT}/checkpoints/gemma4-26b-a4b-seg-smpo-91973a45/merged-E4B-smpo"
DEFAULT_BASELINE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_HF_MODEL_REPO = "rohanarun/Super-Vision-v2"
DEFAULT_DATA_DIR = f"{MOUNT_ROOT}/data/reasoning_vision"
DEFAULT_TRAIN_JSONL = f"{DEFAULT_DATA_DIR}/train.jsonl"
DEFAULT_VAL_JSONL = f"{DEFAULT_DATA_DIR}/val.jsonl"
DEFAULT_OUTPUT_SUBDIR = "gemma4-e4b-reasoning-vision-sft"
DEFAULT_EVAL_REPORT = "eval_reasoning_base_vs_tuned.json"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Hopper image supports both H200 (141 GB) and H100 (80 GB) out of the box.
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
    .add_local_file(
        str(SFT_CFG_LOCAL),
        remote_path="/workspace/examples/sft/gemma4/gemma4-e4b-reasoning-vision-sft.yaml",
    )
)


def _resolve_checkpoint_or_adapter(ckpt_dir: str) -> tuple[str, bool]:
    """Return (resolved_path, is_adapter), descending into latest checkpoint-* if needed."""
    p = Path(ckpt_dir)
    if not p.exists() and p.parent.is_dir():
        candidates = sorted(
            [d for d in p.parent.glob(f"{p.name}*") if d.is_dir()],
            key=lambda d: d.stat().st_mtime,
        )
        if candidates:
            p = candidates[-1]
    if (p / "adapter_config.json").exists():
        return str(p), True
    if not (p / "config.json").exists() and p.is_dir():
        subs = sorted(
            [d for d in p.glob("checkpoint-*") if d.is_dir()],
            key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
        )
        if subs:
            latest = subs[-1]
            return str(latest), (latest / "adapter_config.json").exists()
    return str(p), False


README_MD = """---
license: gemma
base_model: google/gemma-4-E4B-it
library_name: peft
tags: [vision, reasoning, gaze, hazard, halo, whitecircle]
---
# Super-Vision v2

LoRA adapter on Gemma 4 E4B-it for 5 reasoning-CV tasks (impossible-vision set incl. gaze/intent grounding and causal hazard localization), trained with Halo SFT.

Built for the WhiteCircle Halo competition with Halo (whitecircle/halo:hopper-1.3.0).
Platforms used: Modal (H100/H200), Hugging Face, Halo.
Init: Stage-2 SMPO E4B merged checkpoint. lr=2e-4, 3 epochs.

## Base vs Tuned
_See results table (updated after evaluation)._
"""


def _push_checkpoint_to_hub(ckpt_dir: str, hf_model_repo: str) -> None:
    """Upload trained checkpoint (or latest checkpoint-* adapter dir) to Hugging Face Hub."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set; cannot push checkpoint to Hugging Face Hub.")

    resolved_ckpt, _ = _resolve_checkpoint_or_adapter(ckpt_dir)
    upload_path = Path(resolved_ckpt)
    if not upload_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {upload_path}")

    api = HfApi(token=token)
    api.create_repo(repo_id=hf_model_repo, repo_type="model", private=True, exist_ok=True)
    print(f"Uploading checkpoint {upload_path} to Hugging Face model repo {hf_model_repo}...", flush=True)
    api.upload_folder(
        folder_path=str(upload_path),
        repo_id=hf_model_repo,
        repo_type="model",
        ignore_patterns=["README.md"],
        commit_message=f"Upload Gemma 4 reasoning vision SFT checkpoint from {upload_path.name}",
    )
    api.upload_file(
        path_or_fileobj=README_MD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=hf_model_repo,
        repo_type="model",
        commit_message="Add model card",
    )
    print(f"Uploaded checkpoint to https://huggingface.co/{hf_model_repo}", flush=True)


def _ensure_volume_dirs() -> None:
    for sub in (
        "hf",
        "hf/datasets",
        "tmp",
        "data/reasoning_vision",
        "data/reasoning_vision/images",
        "checkpoints",
        "evals",
    ):
        (Path(MOUNT_ROOT) / sub).mkdir(parents=True, exist_ok=True)


def _run_cmd(cmd: list[str], cwd: str = "/workspace") -> None:
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _build_runtime_sft_config(
    base_cfg: dict[str, Any],
    *,
    init_model: str,
    dataset_source: str,
    output_subdir: str,
    learning_rate: float = 2e-4,
    num_train_epochs: float = 3.0,
    max_steps: int = -1,
    seed: int = 42,
    mount_root: str = MOUNT_ROOT,
) -> tuple[dict[str, Any], str]:
    """Build runtime Halo SFT config dict with UUID-suffixed output_dir."""
    cfg = dict(base_cfg)
    out_dir = f"{mount_root}/checkpoints/{output_subdir}-{uuid.uuid4().hex[:8]}"
    cfg["model_name_or_path"] = init_model
    cfg["dataset"] = [dataset_source]
    cfg["expert_parallel_size"] = 1
    cfg.pop("fp32_experts", None)
    cfg.pop("fp32_router", None)
    cfg.pop("moe_balancing", None)
    cfg["attn_implementation"] = "eager"
    cfg["learning_rate"] = float(learning_rate)
    cfg["num_train_epochs"] = float(num_train_epochs)
    cfg["output_dir"] = out_dir
    cfg["report_to"] = "none"
    cfg["seed"] = int(seed)
    if max_steps > 0:
        cfg["max_steps"] = int(max_steps)
        cfg["save_strategy"] = "steps"
        cfg["save_steps"] = int(max_steps)
        cfg["eval_strategy"] = "no"
    return cfg, out_dir


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def run_data(
    output_dir: str = DEFAULT_DATA_DIR,
    hf_repo_id: str | None = None,
    seed: int = 42,
) -> dict[str, str]:
    """Generate reasoning vision train.jsonl and val.jsonl on H100."""
    _ensure_volume_dirs()
    cmd = [
        "python3",
        "-m",
        "scripts.vision.reasoning.build_reasoning_dataset",
        "--output-dir",
        output_dir,
        "--seed",
        str(seed),
    ]
    if hf_repo_id:
        cmd.extend(["--hf-repo-id", hf_repo_id])

    _run_cmd(cmd)
    volume.commit()
    return {
        "train_jsonl": f"{output_dir}/train.jsonl",
        "val_jsonl": f"{output_dir}/val.jsonl",
    }


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def run_sft(
    init_model: str = DEFAULT_INIT_MODEL,
    dataset_source: str = DEFAULT_TRAIN_JSONL,
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
    learning_rate: float = 2e-4,
    num_train_epochs: float = 3.0,
    max_steps: int = -1,
    hf_model_repo: str | None = DEFAULT_HF_MODEL_REPO,
    seed: int = 42,
) -> str:
    """
    Run Halo VLM SFT on a single H200 (141 GB VRAM, expert_parallel_size=1),
    initialized from the Stage-2 SMPO merged Gemma 4 E4B checkpoint.
    """
    import yaml

    _ensure_volume_dirs()
    base_cfg = yaml.safe_load(
        Path("/workspace/examples/sft/gemma4/gemma4-e4b-reasoning-vision-sft.yaml").read_text(
            encoding="utf-8"
        )
    )
    runtime_dict, out_dir = _build_runtime_sft_config(
        base_cfg,
        init_model=init_model,
        dataset_source=dataset_source,
        output_subdir=output_subdir,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        seed=seed,
    )

    runtime_cfg = Path(f"{MOUNT_ROOT}/tmp/runtime_sft_{output_subdir}.yaml")
    runtime_cfg.write_text(yaml.safe_dump(runtime_dict, sort_keys=False), encoding="utf-8")

    _run_cmd(
        [
            "torchrun",
            "--nproc_per_node=1",
            "/workspace/scripts/training/sft.py",
            str(runtime_cfg),
        ]
    )
    if hf_model_repo:
        _push_checkpoint_to_hub(out_dir, hf_model_repo)
    volume.commit()
    return out_dir


@app.function(
    image=halo_image,
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_push(ckpt_dir: str, hf_model_repo: str = DEFAULT_HF_MODEL_REPO, readme_text: str = "") -> None:
    """Push an existing checkpoint (and optional README text) to the Hub."""
    global README_MD
    if readme_text:
        README_MD = readme_text
    _push_checkpoint_to_hub(ckpt_dir, hf_model_repo)


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_eval(
    target_checkpoint: str = f"{MOUNT_ROOT}/checkpoints/{DEFAULT_OUTPUT_SUBDIR}",
    baseline_model: str = DEFAULT_BASELINE_MODEL,
    eval_dataset: str = DEFAULT_VAL_JSONL,
    report_name: str = DEFAULT_EVAL_REPORT,
    max_per_task: int = 8,
    seed: int = 42,
) -> str:
    """Evaluate Base google/gemma-4-E4B-it vs Reasoning Fine-Tuned checkpoint on val.jsonl."""
    _ensure_volume_dirs()
    report_path = f"{MOUNT_ROOT}/evals/{report_name}"

    resolved_ckpt, is_adapter = _resolve_checkpoint_or_adapter(target_checkpoint)
    eval_base = DEFAULT_INIT_MODEL
    if is_adapter:
        ac_path = Path(resolved_ckpt) / "adapter_config.json"
        if ac_path.exists():
            ac = json.loads(ac_path.read_text(encoding="utf-8"))
            cfg_base = ac.get("base_model_name_or_path")
            if cfg_base and (Path(cfg_base).exists() or "/" in cfg_base):
                eval_base = cfg_base

    cmd = [
        "python3",
        "/workspace/scripts/vision/reasoning/eval_and_render_reasoning.py",
        "--mode",
        "eval",
        "--model-name-or-path",
        eval_base if is_adapter else resolved_ckpt,
        "--eval-dataset",
        eval_dataset,
        "--output-json",
        report_path,
        "--max-per-task",
        str(max_per_task),
        "--seed",
        str(seed),
    ]
    if is_adapter:
        cmd.extend(["--adapter-path", resolved_ckpt])
    if baseline_model:
        cmd.extend(["--baseline-model", baseline_model])

    _run_cmd(cmd)
    volume.commit()
    return report_path


@app.local_entrypoint()
def main(
    stage: str = "data",
    init_model: str = DEFAULT_INIT_MODEL,
    baseline_model: str = DEFAULT_BASELINE_MODEL,
    data_dir: str = DEFAULT_DATA_DIR,
    train_jsonl: str = DEFAULT_TRAIN_JSONL,
    val_jsonl: str = DEFAULT_VAL_JSONL,
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
    learning_rate: float = 2e-4,
    num_train_epochs: float = 3.0,
    max_steps: int = -1,
    hf_dataset_repo: str = "",
    hf_model_repo: str = DEFAULT_HF_MODEL_REPO,
    target_checkpoint: str = "",
    report_name: str = DEFAULT_EVAL_REPORT,
    max_per_task: int = 8,
    seed: int = 42,
) -> None:
    """
    Dispatch reasoning vision stages on Modal (`MODAL_PROFILE=rohan-95788`):
      modal run scripts/vision/reasoning/modal_reasoning_runner.py --stage data
      modal run scripts/vision/reasoning/modal_reasoning_runner.py --stage sft
      modal run scripts/vision/reasoning/modal_reasoning_runner.py --stage eval --target-checkpoint /mnt/halo/checkpoints/...
      modal run scripts/vision/reasoning/modal_reasoning_runner.py --stage all
    """
    if stage == "data":
        result = run_data.remote(
            output_dir=data_dir,
            hf_repo_id=hf_dataset_repo or None,
            seed=seed,
        )
        print("Reasoning dataset:", result)
    elif stage == "sft":
        ckpt = run_sft.remote(
            init_model=init_model,
            dataset_source=train_jsonl,
            output_subdir=output_subdir,
            learning_rate=learning_rate,
            num_train_epochs=num_train_epochs,
            max_steps=max_steps,
            hf_model_repo=hf_model_repo or None,
            seed=seed,
        )
        print("Reasoning SFT checkpoint:", ckpt)
    elif stage == "push":
        rp = Path("/tmp/readme_v2.md")
        rt = rp.read_text(encoding="utf-8") if rp.exists() else ""
        run_push.remote(ckpt_dir=target_checkpoint, hf_model_repo=hf_model_repo, readme_text=rt)
    elif stage == "eval":
        report = run_eval.remote(
            target_checkpoint=target_checkpoint or f"{MOUNT_ROOT}/checkpoints/{output_subdir}",
            baseline_model=baseline_model,
            eval_dataset=val_jsonl,
            report_name=report_name,
            max_per_task=max_per_task,
            seed=seed,
        )
        print("Reasoning eval report:", report)
    elif stage == "all":
        data_res = run_data.remote(
            output_dir=data_dir,
            hf_repo_id=hf_dataset_repo or None,
            seed=seed,
        )
        print("1/3 Reasoning dataset:", data_res)

        ckpt = run_sft.remote(
            init_model=init_model,
            dataset_source=data_res["train_jsonl"],
            output_subdir=output_subdir,
            learning_rate=learning_rate,
            num_train_epochs=num_train_epochs,
            max_steps=max_steps,
            hf_model_repo=hf_model_repo or None,
            seed=seed,
        )
        print("2/3 Reasoning SFT checkpoint:", ckpt)

        report = run_eval.remote(
            target_checkpoint=ckpt,
            baseline_model=baseline_model,
            eval_dataset=data_res["val_jsonl"],
            report_name=report_name,
            max_per_task=max_per_task,
            seed=seed,
        )
        print("3/3 Reasoning eval report:", report)
    else:
        raise ValueError(f"Unknown --stage {stage!r}. Choose from: data, sft, eval, all.")


def _run_self_test() -> None:
    """Offline self-test verifying local assets, YAML config, and helper logic."""
    import yaml

    assert VISION_DIR.is_dir(), f"Missing VISION_DIR: {VISION_DIR}"
    assert SEG_DIR.is_dir(), f"Missing SEG_DIR: {SEG_DIR}"
    assert SFT_CFG_LOCAL.is_file(), f"Missing SFT_CFG_LOCAL: {SFT_CFG_LOCAL}"

    base_cfg = yaml.safe_load(SFT_CFG_LOCAL.read_text(encoding="utf-8"))
    assert base_cfg["images_field"] == "images", f"Unexpected images_field: {base_cfg.get('images_field')}"
    assert base_cfg["conversation_field"] == "messages", f"Unexpected conversation_field: {base_cfg.get('conversation_field')}"
    assert base_cfg["packing"] is False, "VLM SFT requires packing=false"
    assert base_cfg["use_peft"] is True, "Expected use_peft=true"

    runtime_dict, out_dir = _build_runtime_sft_config(
        base_cfg,
        init_model=DEFAULT_INIT_MODEL,
        dataset_source=DEFAULT_TRAIN_JSONL,
        output_subdir=DEFAULT_OUTPUT_SUBDIR,
        learning_rate=2e-4,
        num_train_epochs=3.0,
        max_steps=-1,
        seed=42,
    )
    assert runtime_dict["model_name_or_path"] == DEFAULT_INIT_MODEL
    assert runtime_dict["dataset"] == [DEFAULT_TRAIN_JSONL]
    assert runtime_dict["attn_implementation"] == "eager"
    assert runtime_dict["learning_rate"] == 2e-4
    assert runtime_dict["num_train_epochs"] == 3.0
    assert out_dir.startswith(f"{MOUNT_ROOT}/checkpoints/{DEFAULT_OUTPUT_SUBDIR}-")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ckpt_dir = root / "run-12345678"
        sub = ckpt_dir / "checkpoint-250"
        sub.mkdir(parents=True)
        (sub / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": DEFAULT_INIT_MODEL}), encoding="utf-8"
        )
        resolved, is_adapter = _resolve_checkpoint_or_adapter(str(ckpt_dir))
        assert resolved == str(sub), f"Expected {sub}, got {resolved}"
        assert is_adapter is True

        # Prefix glob fallback
        resolved_glob, is_adapter_glob = _resolve_checkpoint_or_adapter(str(root / "run-"))
        assert resolved_glob == str(sub)
        assert is_adapter_glob is True

    print(
        "[self-test] PASS: reasoning/modal_reasoning_runner.py verified "
        f"(app={APP_NAME}, volume={VOLUME_NAME}, init_model={DEFAULT_INIT_MODEL})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Modal runner for Gemma 4 reasoning vision SFT/eval.")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test and exit.")
    args, _ = parser.parse_known_args()
    if args.self_test:
        _run_self_test()
    else:
        print(
            "Use Modal CLI: MODAL_PROFILE=rohan-95788 "
            "/Users/rohanarun/Library/Python/3.9/bin/uv run --no-project --with modal "
            "modal run scripts/vision/reasoning/modal_reasoning_runner.py --stage data"
        )
