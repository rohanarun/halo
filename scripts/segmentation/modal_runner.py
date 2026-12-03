#!/usr/bin/env python3
"""
Modal GPU runner for Gemma 4 SAM 3 image segmentation post-training in Halo.

Uses:
  - Modal profile `rohan-95788` (enforced in entrypoint or via MODAL_PROFILE=rohan-95788)
  - Modal secret `huggingface-secret` (providing HF_TOKEN)
  - Persistent Modal Volume v2 `halo-gemma4-seg` mounted at `/mnt/halo`
  - Prebuilt Halo container `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (H200 / H100)
    with local segmentation scripts and configs mounted into `/workspace`.

Stages supported via `--stage`:
  1. `manifest` : Build OpenImages V7 manifest + download JPEGs directly onto `/mnt/halo`
  2. `sam3`     : Run `generate_sam3_seg_data.py` on GPU (supports SAM 3 processor overlay)
  3. `sft`      : Run Stage-1 Halo VLM SFT (`scripts/training/sft.py`) on 1x H200
  4. `pairs`    : Run `build_smpo_pairs.py` (K=8 rollouts + Hungarian IoU scoring)
  5. `smpo`     : Run Stage-2 Halo VLM SMPO (`scripts/training/preference/smpo.py`) on 1x H200
  6. `eval`     : Run `eval_segmentation.py` (base vs tuned mIoU, cIoU, neg_fpr)
  7. `smoke`    : End-to-end 16-image smoke test across manifest -> sam3 -> sft (5 steps) -> eval
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

# Default to profile `rohan-95788` unless caller explicitly overrides MODAL_PROFILE.
os.environ.setdefault("MODAL_PROFILE", "rohan-95788")

_SCRIPT_PATH = Path(__file__).resolve()
if len(_SCRIPT_PATH.parents) >= 3 and (_SCRIPT_PATH.parents[2] / "scripts" / "segmentation").exists():
    REPO_ROOT = _SCRIPT_PATH.parents[2]
else:
    REPO_ROOT = Path("/workspace")
SEG_DIR = REPO_ROOT / "scripts" / "segmentation"
SFT_CFG_LOCAL = REPO_ROOT / "examples" / "sft" / "gemma4" / "gemma4-26b-a4b-seg-sft.yaml"
SMPO_CFG_LOCAL = REPO_ROOT / "examples" / "preference" / "gemma4" / "gemma4-26b-a4b-seg-smpo.yaml"

APP_NAME = "halo-gemma4-seg"
VOLUME_NAME = "halo-gemma4-seg"
MOUNT_ROOT = "/mnt/halo"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Hopper image supports both H200 (141 GB) and H100 (80 GB) out of the box.
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' opencv-python-headless scipy"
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
    .add_local_dir(str(SEG_DIR), remote_path="/workspace/scripts/segmentation")
    .add_local_file(
        str(SFT_CFG_LOCAL),
        remote_path="/workspace/examples/sft/gemma4/gemma4-26b-a4b-seg-sft.yaml",
    )
    .add_local_file(
        str(SMPO_CFG_LOCAL),
        remote_path="/workspace/examples/preference/gemma4/gemma4-26b-a4b-seg-smpo.yaml",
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


def _push_checkpoint_to_hub(ckpt_dir: str, hf_model_repo: str) -> None:
    """Upload trained checkpoint (or latest checkpoint-* adapter dir) to Hugging Face Hub."""
    import os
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
        commit_message=f"Upload Gemma 4 segmentation checkpoint from {upload_path.name}",
    )
    print(f"Uploaded checkpoint to https://huggingface.co/{hf_model_repo}", flush=True)


def _ensure_volume_dirs() -> None:
    for sub in (
        "hf",
        "hf/datasets",
        "tmp",
        "data/openimages/metadata",
        "data/openimages/images",
        "data/manifests",
        "data/generated",
        "checkpoints",
        "evals",
    ):
        (Path(MOUNT_ROOT) / sub).mkdir(parents=True, exist_ok=True)


def _run_cmd(cmd: list[str], cwd: str = "/workspace") -> None:
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


@app.function(
    image=halo_image,
    cpu=8,
    memory=16384,
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_manifest(
    split: str = "train",
    num_images: int = 3000,
    manifest_name: str = "prompts_train.jsonl",
    seed: int = 42,
) -> str:
    _ensure_volume_dirs()
    manifest_path = f"{MOUNT_ROOT}/data/manifests/{manifest_name}"
    images_dir = f"{MOUNT_ROOT}/data/openimages/images/{split}"
    metadata_dir = f"{MOUNT_ROOT}/data/openimages/metadata"

    _run_cmd(
        [
            "python3",
            "/workspace/scripts/segmentation/build_openimages_manifest.py",
            "--split",
            split,
            "--num-images",
            str(num_images),
            "--output-manifest",
            manifest_path,
            "--images-dir",
            images_dir,
            "--metadata-dir",
            metadata_dir,
            "--num-workers",
            "24",
            "--seed",
            str(seed),
        ]
    )
    volume.commit()
    return manifest_path


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_sam3(
    manifest_name: str = "prompts_train.jsonl",
    output_name: str = "sam3_seg_train.jsonl",
    sam3_model_id: str = "unsloth/sam3.1",
    processor_overlay_repo: str = "",
    batch_size: int = 16,
    max_samples: int | None = None,
    hf_repo_id: str | None = None,
) -> str:
    """
    Run SAM 3 synthetic mask-to-polygon generation on H100.
    If `sam3_model_id` is a weights-only mirror (e.g. `cubert-gmbh/sam3`) lacking
    processor/tokenizer JSONs, `processor_overlay_repo` fills those files into a local snapshot.
    """
    import shutil
    from huggingface_hub import snapshot_download

    _ensure_volume_dirs()
    token = os.environ.get("HF_TOKEN")

    resolved_model = sam3_model_id
    if processor_overlay_repo and sam3_model_id != "facebook/sam3":
        snap = Path(snapshot_download(sam3_model_id, token=token))
        aux = Path(
            snapshot_download(
                processor_overlay_repo,
                allow_patterns=["*processor*", "*tokenizer*"],
                token=token,
            )
        )
        for item in aux.iterdir():
            if item.is_file() and not (snap / item.name).exists():
                shutil.copy2(item, snap / item.name)
        resolved_model = str(snap)

    manifest_path = f"{MOUNT_ROOT}/data/manifests/{manifest_name}"
    output_path = f"{MOUNT_ROOT}/data/generated/{output_name}"

    cmd = [
        "python3",
        "/workspace/scripts/segmentation/generate_sam3_seg_data.py",
        "--model-id",
        resolved_model,
        "--input-manifest",
        manifest_path,
        "--output-jsonl",
        output_path,
        "--batch-size",
        str(batch_size),
    ]
    if max_samples is not None:
        cmd.extend(["--max-samples", str(max_samples)])
    if hf_repo_id:
        cmd.extend(["--hf-repo-id", hf_repo_id, "--hf-private"])

    _run_cmd(cmd)
    volume.commit()
    return output_path


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def run_sft(
    base_model: str = "google/gemma-4-26B-A4B-it",
    dataset_source: str = "rohanarun/gemma4-sam3-seg-sft",
    output_subdir: str = "gemma4-26b-a4b-seg-sft",
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    hf_model_repo: str | None = None,
    seed: int = 42,
) -> str:
    """
    Run Stage-1 Halo VLM SFT on a single H200 (141 GB VRAM, expert_parallel_size=1).
    Writes a derived YAML on `/mnt/halo/tmp` so `dataset` and single-GPU overrides are clean.
    """
    import yaml

    _ensure_volume_dirs()
    base_cfg = yaml.safe_load(
        Path("/workspace/examples/sft/gemma4/gemma4-26b-a4b-seg-sft.yaml").read_text(
            encoding="utf-8"
        )
    )
    import uuid as _uuid; out_dir = f"{MOUNT_ROOT}/checkpoints/{output_subdir}-{_uuid.uuid4().hex[:8]}"
    base_cfg["model_name_or_path"] = base_model
    base_cfg["dataset"] = [dataset_source]
    base_cfg["expert_parallel_size"] = 1
    base_cfg.pop("fp32_experts", None)
    base_cfg.pop("fp32_router", None)
    if "E2B" in base_model or "E4B" in base_model or "31B" in base_model:
        base_cfg.pop("moe_balancing", None)
    if "E2B" in base_model or "E4B" in base_model:
        base_cfg["attn_implementation"] = "eager"
    base_cfg["learning_rate"] = 2e-4
    base_cfg["num_train_epochs"] = max(float(num_train_epochs), 3.0)
    base_cfg["output_dir"] = out_dir
    base_cfg["report_to"] = "none"
    base_cfg["seed"] = int(seed)
    if max_steps > 0:
        base_cfg["max_steps"] = int(max_steps)
        base_cfg["save_strategy"] = "steps"
        base_cfg["save_steps"] = int(max_steps)
        base_cfg["eval_strategy"] = "no"

    runtime_cfg = Path(f"{MOUNT_ROOT}/tmp/runtime_sft_{output_subdir}.yaml")
    runtime_cfg.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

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
    gpu="H200",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_pairs(
    sft_checkpoint: str = f"{MOUNT_ROOT}/checkpoints/gemma4-26b-a4b-seg-sft",
    base_model: str = "google/gemma-4-26B-A4B-it",
    input_dataset: str = f"{MOUNT_ROOT}/data/generated/sam3_seg_train.jsonl",
    output_name: str = "sam3_seg_smpo_pairs.jsonl",
    num_generations: int = 8,
    max_samples: int | None = None,
    hf_repo_id: str | None = None,
    seed: int = 42,
) -> str:
    """Sample K=8 rollouts from the Stage-1 SFT model and score with polygon_seg_reward.py."""
    _ensure_volume_dirs()
    output_path = f"{MOUNT_ROOT}/data/generated/{output_name}"

    resolved_ckpt, is_adapter = _resolve_checkpoint_or_adapter(sft_checkpoint)

    cmd = [
        "python3",
        "/workspace/scripts/segmentation/build_smpo_pairs.py",
        "--model-name-or-path",
        base_model if is_adapter else resolved_ckpt,
        "--input-dataset",
        input_dataset,
        "--output-jsonl",
        output_path,
        "--num-generations",
        str(num_generations),
        "--seed",
        str(seed),
    ]
    if is_adapter:
        cmd.extend(["--adapter-path", resolved_ckpt])
    if max_samples is not None:
        cmd.extend(["--max-samples", str(max_samples)])
    if hf_repo_id:
        cmd.extend(["--hf-repo-id", hf_repo_id, "--hf-private"])

    _run_cmd(cmd)
    volume.commit()
    return output_path


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_smpo(
    sft_checkpoint: str = f"{MOUNT_ROOT}/checkpoints/gemma4-26b-a4b-seg-sft",
    base_model: str = "google/gemma-4-E4B-it",
    dataset_source: str = "rohanarun/gemma4-sam3-seg-smpo",
    output_subdir: str = "gemma4-26b-a4b-seg-smpo",
    max_steps: int = -1,
    num_train_epochs: float = 1.0,
    hf_model_repo: str | None = None,
    seed: int = 42,
) -> str:
    """Run Stage-2 Halo VLM SMPO on a single H200 (141 GB VRAM, expert_parallel_size=1)."""
    import uuid as _uuid
    import yaml

    _ensure_volume_dirs()
    resolved_ckpt, is_adapter = _resolve_checkpoint_or_adapter(sft_checkpoint)
    model_path = resolved_ckpt
    if is_adapter:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        tag = "E4B" if "E4B" in base_model else ("E2B" if "E2B" in base_model else "base")
        merged_dir = f"{MOUNT_ROOT}/checkpoints/merged-{tag}-sft-{_uuid.uuid4().hex[:8]}"
        print(f"Merging LoRA adapter {resolved_ckpt} into {base_model} -> {merged_dir}...", flush=True)
        proc = AutoProcessor.from_pretrained(base_model)
        mdl = AutoModelForImageTextToText.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager" if ("E2B" in base_model or "E4B" in base_model) else "sdpa",
            device_map="auto",
        )
        mdl = PeftModel.from_pretrained(mdl, resolved_ckpt).merge_and_unload()
        mdl.save_pretrained(merged_dir)
        proc.save_pretrained(merged_dir)
        del mdl
        torch.cuda.empty_cache()
        model_path = merged_dir

    base_cfg = yaml.safe_load(
        Path("/workspace/examples/preference/gemma4/gemma4-26b-a4b-seg-smpo.yaml").read_text(
            encoding="utf-8"
        )
    )
    out_dir = f"{MOUNT_ROOT}/checkpoints/{output_subdir}-{_uuid.uuid4().hex[:8]}"
    base_cfg["model_name_or_path"] = model_path
    base_cfg["dataset"] = dataset_source
    base_cfg["expert_parallel_size"] = 1
    base_cfg.pop("fp32_experts", None)
    base_cfg.pop("fp32_router", None)
    model_tag = f"{base_model} {sft_checkpoint}"
    if "E2B" in model_tag or "E4B" in model_tag or "31B" in model_tag:
        base_cfg.pop("moe_balancing", None)
    if "E2B" in model_tag or "E4B" in model_tag:
        base_cfg["attn_implementation"] = "eager"
    base_cfg["output_dir"] = out_dir
    base_cfg["report_to"] = "none"
    base_cfg["num_train_epochs"] = float(num_train_epochs)
    base_cfg["seed"] = int(seed)
    if max_steps > 0:
        base_cfg["max_steps"] = int(max_steps)
        base_cfg["save_strategy"] = "steps"
        base_cfg["save_steps"] = int(max_steps)
        base_cfg["eval_strategy"] = "no"

    runtime_cfg = Path(f"{MOUNT_ROOT}/tmp/runtime_smpo_{output_subdir}.yaml")
    runtime_cfg.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

    _run_cmd(
        [
            "torchrun",
            "--nproc_per_node=1",
            "/workspace/scripts/training/preference/smpo.py",
            str(runtime_cfg),
        ]
    )
    resolved_out, out_is_adapter = _resolve_checkpoint_or_adapter(out_dir)
    upload_target = out_dir
    if out_is_adapter and is_adapter:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor

        tag = "E4B" if "E4B" in base_model else ("E2B" if "E2B" in base_model else "base")
        final_merged = f"{out_dir}/merged-{tag}-smpo"
        print(f"Merging Stage-2 SMPO adapter {resolved_out} into {model_path} -> {final_merged}...", flush=True)
        proc = AutoProcessor.from_pretrained(model_path)
        mdl = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager" if ("E2B" in base_model or "E4B" in base_model) else "sdpa",
            device_map="auto",
        )
        mdl = PeftModel.from_pretrained(mdl, resolved_out).merge_and_unload()
        mdl.save_pretrained(final_merged)
        proc.save_pretrained(final_merged)
        del mdl
        torch.cuda.empty_cache()
        upload_target = final_merged

    if hf_model_repo:
        _push_checkpoint_to_hub(upload_target, hf_model_repo)
    volume.commit()
    return upload_target


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_eval(
    target_checkpoint: str = f"{MOUNT_ROOT}/checkpoints/gemma4-26b-a4b-seg-smpo",
    baseline_model: str = "google/gemma-4-26B-A4B-it",
    eval_dataset: str = f"{MOUNT_ROOT}/data/generated/sam3_seg_val.jsonl",
    report_name: str = "eval_base_vs_tuned.json",
    max_samples: int | None = None,
    seed: int = 42,
) -> str:
    """Evaluate base vs fine-tuned Gemma 4 segmentation (mIoU, cIoU, neg_fpr)."""
    _ensure_volume_dirs()
    report_path = f"{MOUNT_ROOT}/evals/{report_name}"

    resolved_ckpt, is_adapter = _resolve_checkpoint_or_adapter(target_checkpoint)
    eval_base = baseline_model
    if is_adapter:
        import json as _json

        ac_path = Path(resolved_ckpt) / "adapter_config.json"
        if ac_path.exists():
            ac = _json.loads(ac_path.read_text(encoding="utf-8"))
            cfg_base = ac.get("base_model_name_or_path")
            if cfg_base and (Path(cfg_base).exists() or "/" in cfg_base):
                eval_base = cfg_base

    cmd = [
        "python3",
        "/workspace/scripts/segmentation/eval_segmentation.py",
        "--model-name-or-path",
        eval_base if is_adapter else resolved_ckpt,
        "--eval-dataset",
        eval_dataset,
        "--output-json",
        report_path,
        "--seed",
        str(seed),
    ]
    if is_adapter:
        cmd.extend(["--adapter-path", resolved_ckpt])
    if baseline_model:
        cmd.extend(["--baseline-model", baseline_model])
    if max_samples is not None:
        cmd.extend(["--max-samples", str(max_samples)])

    _run_cmd(cmd)
    volume.commit()
    return report_path


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    sam3_model_id: str = "unsloth/sam3.1",
    base_model: str = "google/gemma-4-E4B-it",
    split: str = "train",
    manifest_name: str = "",
    output_name: str = "",
    num_images: int = 20,
    max_samples: int = 0,
    max_steps: int = 5,
    hf_dataset_repo: str = "",
    hf_model_repo: str = "",
    target_checkpoint: str = "",
    report_name: str = "eval_base_vs_tuned.json",
    seed: int = 42,
) -> None:
    """
    Dispatch stages on Modal (`profile=rohan-95788`):
      modal run scripts/segmentation/modal_runner.py --stage smoke
      modal run scripts/segmentation/modal_runner.py --stage manifest --num-images 3000
      modal run scripts/segmentation/modal_runner.py --stage sam3 --sam3-model-id facebook/sam3
      modal run scripts/segmentation/modal_runner.py --stage sft --base-model google/gemma-4-26B-A4B-it
    """
    if stage == "smoke":
        manifest = run_manifest.remote(
            split="val",
            num_images=num_images,
            manifest_name="prompts_val_smoke.jsonl",
            seed=seed,
        )
        print("1/4 Manifest:", manifest)

        seg_jsonl = run_sam3.remote(
            manifest_name="prompts_val_smoke.jsonl",
            output_name="sam3_seg_val_smoke.jsonl",
            sam3_model_id=sam3_model_id,
            batch_size=4,
            max_samples=16,
        )
        print("2/4 SAM 3 JSONL:", seg_jsonl)

        sft_ckpt = run_sft.remote(
            base_model=base_model,
            dataset_source=seg_jsonl,
            output_subdir="smoke-gemma4-seg-sft",
            max_steps=max_steps,
            hf_model_repo=hf_model_repo or None,
            seed=seed,
        )
        print("3/4 SFT checkpoint:", sft_ckpt)

        eval_report = run_eval.remote(
            target_checkpoint=sft_ckpt,
            baseline_model=base_model,
            eval_dataset=seg_jsonl,
            report_name="eval_smoke.json",
            max_samples=8,
            seed=seed,
        )
        print("4/4 Eval report:", eval_report)
        return

    if stage == "manifest":
        m_name = manifest_name or f"prompts_{split}.jsonl"
        print("Manifest:", run_manifest.remote(split=split, num_images=num_images, manifest_name=m_name, seed=seed))
    elif stage == "sam3":
        m_name = manifest_name or f"prompts_{split}.jsonl"
        o_name = output_name or f"sam3_seg_{split}.jsonl"
        print(
            "SAM 3 JSONL:",
            run_sam3.remote(
                manifest_name=m_name,
                output_name=o_name,
                sam3_model_id=sam3_model_id,
                hf_repo_id=hf_dataset_repo or None,
            ),
        )
    elif stage == "sft":
        print(
            "SFT checkpoint:",
            run_sft.remote(
                base_model=base_model,
                dataset_source=hf_dataset_repo or f"{MOUNT_ROOT}/data/generated/sam3_seg_train.jsonl",
                max_steps=max_steps,
                hf_model_repo=hf_model_repo or None,
                seed=seed,
            ),
        )
    elif stage == "pairs":
        print(
            "SMPO pairs:",
            run_pairs.remote(
                sft_checkpoint=target_checkpoint or f"{MOUNT_ROOT}/checkpoints/gemma4-26b-a4b-seg-sft",
                base_model=base_model,
                max_samples=max_samples if max_samples > 0 else None,
                hf_repo_id=hf_dataset_repo or None,
                seed=seed,
            ),
        )
    elif stage == "smpo":
        print(
            "SMPO checkpoint:",
            run_smpo.remote(
                sft_checkpoint=target_checkpoint or f"{MOUNT_ROOT}/checkpoints/gemma4-26b-a4b-seg-sft",
                base_model=base_model,
                dataset_source=hf_dataset_repo or f"{MOUNT_ROOT}/data/generated/sam3_seg_smpo_pairs.jsonl",
                max_steps=max_steps,
                hf_model_repo=hf_model_repo or None,
                seed=seed,
            ),
        )
    elif stage == "eval":
        print(
            "Eval report:",
            run_eval.remote(
                target_checkpoint=target_checkpoint or f"{MOUNT_ROOT}/checkpoints/gemma4-26b-a4b-seg-sft",
                baseline_model=base_model,
                eval_dataset=hf_dataset_repo or f"{MOUNT_ROOT}/data/generated/sam3_seg_val_smoke.jsonl",
                report_name=report_name,
                max_samples=max_samples if max_samples > 0 else None,
                seed=seed,
            ),
        )
    else:
        raise ValueError(
            f"Unknown --stage {stage!r}. Choose from: smoke, manifest, sam3, sft, pairs, smpo, eval."
        )


if __name__ == "__main__":
    print("Use Modal CLI: MODAL_PROFILE=rohan-95788 modal run scripts/segmentation/modal_runner.py --stage smoke")
