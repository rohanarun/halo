#!/usr/bin/env python3
"""Modal H200 + CPU16 Runner for Portable Halo Genetic Optimization.

Runs real Halo reference benchmarks (`scripts/benchmarks/reference/compare.py measure`)
for candidate optimization genomes on Modal H200 GPUs and 16-CPU workers using:
  - Modal profile: `rohan-95788` (enforced via `MODAL_PROFILE=rohan-95788`)
  - Modal secret:  `huggingface-secret` (providing `HF_TOKEN`)
  - Persistent Modal Volume v2: `halo-gemma4-seg` mounted at `/mnt/halo`
  - Prebuilt Halo Hopper container: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`

Usage:
  # Run all 6 official Halo tracks (2x 1-H200 SFT + 4x 16-CPU tokenization), 3 gens x 4 pop:
  MODAL_PROFILE=rohan-95788 /Users/rohanarun/Library/Python/3.9/bin/uv run --no-project --with modal \\
      modal run scripts/opt_evo/modal_opt_evo.py --campaign --generations 3 --population 4

  # Single track:
  MODAL_PROFILE=rohan-95788 /Users/rohanarun/Library/Python/3.9/bin/uv run --no-project --with modal \\
      modal run scripts/opt_evo/modal_opt_evo.py --track opt-hf --generations 3 --population 4
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Default to Rohan's Modal profile unless caller explicitly overrides MODAL_PROFILE.
os.environ.setdefault("MODAL_PROFILE", "rohan-95788")

_SCRIPT_PATH = Path(__file__).resolve()
if len(_SCRIPT_PATH.parents) >= 3 and (_SCRIPT_PATH.parents[2] / "scripts" / "opt_evo").exists():
    REPO_ROOT = _SCRIPT_PATH.parents[2]
else:
    REPO_ROOT = Path("/workspace")

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.opt_evo.code_patches import (  # noqa: E402
    CODE_PATCH_SPECS,
    TRACK_CODE_PATCHES,
    apply_code_patches,
    restore_code_patches,
)
from scripts.opt_evo.genome import (  # noqa: E402
    TRACK_SPECS,
    HaloGenome,
    baseline_genome,
    crossover_genomes,
    diff_genomes,
    genome_to_compare_command,
    genome_to_config_overrides,
    genome_to_env,
    is_preparation_row,
    load_reference_row_matrix,
    mutate_genome,
    random_genome,
)

APP_NAME = "halo-opt-evo-h200"
VOLUME_NAME = "halo-gemma4-seg"
MOUNT_ROOT = "/mnt/halo"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
RESULT_PREFIX = "REFERENCE_RESULT "

# Official 6-track campaign matrix using single-H200 and 16-CPU rows from rows.yaml.
CAMPAIGN_TRACK_ROWS: dict[str, tuple[str, str, str]] = {
    # track_id: (row_id, point, worker_kind)
    "opt-hf": ("qwen3-4b-sft-1gpu", "4096x2", "h200_1gpu"),
    "opt-inkling": ("inkling2-mini-sft-lora-1gpu", "4096x1", "h200_1gpu"),
    "opt-gemma": ("gemma4-26b-a4b-tokenization-cpu16", "sample", "cpu16"),
    "opt-mistral": ("mistral-small-4-tokenization-cpu16", "sample", "cpu16"),
    "opt-gpt-oss": ("gpt-oss-20b-tokenization-cpu16", "sample", "cpu16"),
    "opt-nemotron": ("nemotron-3.5-lightning-tokenization-cpu16", "sample", "cpu16"),
}

try:
    import modal
except ImportError:  # pragma: no cover - allows offline use without modal installed
    modal = None  # type: ignore[assignment]


def _parse_measure_output(stdout: str, measure_json_path: Path | None = None) -> dict[str, Any]:
    """Extract the `build_measurement` dict from compare.py stdout or measure.json."""
    if measure_json_path is not None and measure_json_path.is_file():
        return json.loads(measure_json_path.read_text(encoding="utf-8"))
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :].strip())
    raise RuntimeError("compare.py measure did not emit REFERENCE_RESULT or measure.json")


def _compute_metrics_from_measure(
    measure_result: dict[str, Any],
    row_id: str,
    point: str,
    world_size: int,
) -> tuple[float, float, float]:
    """Convert `compare.py measure` result into (step_time_ms, tokens_per_sec, peak_vram_gb)."""
    rate = float(measure_result.get("rate", 0.0) or 0.0)
    seconds = float(measure_result.get("seconds", 0.0) or 0.0)

    if is_preparation_row(row_id):
        # For CPU16 tokenization/data-processing rows: rate is text-tokens/s (or rows/s),
        # and step_time_ms is total cold-run duration in ms (lower is faster, inversely proportional to rate).
        step_time_ms = round(seconds * 1000.0, 2)
        return step_time_ms, round(rate, 1), 0.0

    gpus = max(1, int(measure_result.get("world_size") or world_size or 1))
    total_tps = rate * gpus

    seq_len, batch_size = 4096, 1
    if point and "x" in point:
        parts = point.lower().split("x", 1)
        try:
            seq_len = int(parts[0])
            batch_size = int(parts[1])
        except ValueError:
            pass

    tokens_per_step = seq_len * batch_size * gpus
    if total_tps > 0:
        step_time_ms = (tokens_per_step / total_tps) * 1000.0
    else:
        step_time_ms = seconds * 1000.0

    peak_vram_gb = round(
        float(
            measure_result.get("peak_mem_reserved_gib")
            or measure_result.get("peak_mem_allocated_gib")
            or 0.0
        ),
        2,
    )
    return round(step_time_ms, 2), round(total_tps, 1), peak_vram_gb


def _apply_overrides_to_config(config_path: Path, overrides: dict[str, Any]) -> None:
    """Merge genome YAML overrides into a Halo benchmark config."""
    if not overrides:
        return
    import yaml  # type: ignore

    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for key, val in overrides.items():
        data[key] = val
    config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _prepare_data_in_container(
    row_id: str,
    point: str,
    root_dir: str = f"{MOUNT_ROOT}/reference",
) -> dict[str, Any]:
    """Pre-build canonical data / FineWeb-Edu sample once on the shared Modal volume."""
    repo = Path("/workspace") if Path("/workspace/scripts/benchmarks/reference/compare.py").exists() else REPO_ROOT
    cmd = ["python3", "scripts/benchmarks/reference/compare.py", "data", row_id, "--root", root_dir]
    if not is_preparation_row(row_id) and point and "x" in point:
        seq = point.lower().split("x", 1)[0]
        cmd += ["--seq", seq]
    started = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, check=False)
    return {
        "row_id": row_id,
        "returncode": proc.returncode,
        "seconds": round(time.monotonic() - started, 2),
        "tail": "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-15:]),
    }


def _run_compare_in_container(
    genome_dict: dict[str, Any],
    baseline_step_time_ms: float,
    baseline_tokens_per_sec: float = 0.0,
    root_dir: str = f"{MOUNT_ROOT}/reference",
    timeout_s: int = 1800,
) -> dict[str, Any]:
    """Execute one candidate genome inside the Halo container via `compare.py measure`."""
    genome = HaloGenome.from_dict(genome_dict)
    spec = TRACK_SPECS[genome.track_id]
    is_prep = is_preparation_row(genome.row_id)
    started = time.monotonic()

    work_dir = Path(tempfile.mkdtemp(prefix=f"opt_evo_{genome.genome_id}_"))
    out_dir = work_dir / "measure_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        repo = Path("/workspace") if Path("/workspace/scripts/benchmarks/reference/compare.py").exists() else REPO_ROOT
        rows_yaml = repo / "scripts" / "benchmarks" / "reference" / "rows.yaml"
        import yaml  # type: ignore

        rows_raw = yaml.safe_load(rows_yaml.read_text(encoding="utf-8")) or {}
        row_meta = next((r for r in rows_raw.get("rows", []) if r.get("id") == genome.row_id), None)
        if row_meta is None:
            raise ValueError(f"Reference row {genome.row_id!r} not found in {rows_yaml}")

        cfg_rel = row_meta["config"]
        src_cfg = repo / cfg_rel
        backup_cfg = work_dir / "orig_config.yaml"
        shutil.copy2(src_cfg, backup_cfg)

        is_code_evo = genome.mutation_op.startswith("code_") or bool(genome.code_patches)
        overrides = {} if (genome.mutation_op == "baseline" or is_code_evo) else genome_to_config_overrides(genome)
        env = dict(os.environ) if is_code_evo else {**os.environ, **genome_to_env(genome)}
        cmd = genome_to_compare_command(
            genome,
            mode="measure",
            root_dir=root_dir,
            out_dir=str(out_dir),
        )
        cmd += ["--timeout", str(timeout_s)]

        code_backups: dict[str, str] = {}
        try:
            if genome.code_patches:
                code_backups = apply_code_patches(repo, genome.code_patches, patch_params=genome.genes)
            _apply_overrides_to_config(src_cfg, overrides)
            proc = subprocess.run(
                cmd,
                cwd=str(repo),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s + 120,
                check=False,
            )
        finally:
            shutil.copy2(backup_cfg, src_cfg)
            if code_backups:
                restore_code_patches(repo, code_backups)

        wall_s = round(time.monotonic() - started, 2)
        if proc.returncode != 0:
            tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
            return {
                "valid": False,
                "genome_id": genome.genome_id,
                "step_time_ms": 0.0,
                "tokens_per_sec": 0.0,
                "peak_vram_gb": 0.0,
                "speedup_x": 0.0,
                "wall_seconds": wall_s,
                "gpu_name": "Modal CPU-16" if is_prep else "NVIDIA H200",
                "error": f"compare.py exited {proc.returncode}: {tail}",
            }

        measure_result = _parse_measure_output(proc.stdout, out_dir / "measure.json")
        step_time_ms, total_tps, peak_vram_gb = _compute_metrics_from_measure(
            measure_result, genome.row_id, genome.point, spec.default_gpus
        )
        if is_prep and baseline_tokens_per_sec > 0:
            speedup_x = round(total_tps / baseline_tokens_per_sec, 4)
        else:
            base_ms = baseline_step_time_ms if baseline_step_time_ms > 0 else step_time_ms
            speedup_x = round(base_ms / max(step_time_ms, 1e-3), 4) if step_time_ms > 0 else 0.0

        return {
            "valid": True,
            "genome_id": genome.genome_id,
            "step_time_ms": step_time_ms,
            "tokens_per_sec": total_tps,
            "peak_vram_gb": peak_vram_gb,
            "speedup_x": speedup_x,
            "step1_loss": measure_result.get("step1_loss"),
            "last_loss": measure_result.get("last_loss"),
            "content_sha256": measure_result.get("content_sha256"),
            "time_to_first_step_s": measure_result.get("time_to_first_step_s"),
            "wall_seconds": wall_s,
            "gpu_name": str(measure_result.get("gpu_name") or ("Modal CPU-16" if is_prep else "NVIDIA H200")),
            "code_patches": list(genome.code_patches),
            "raw_measure": measure_result,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "valid": False,
            "genome_id": genome.genome_id,
            "step_time_ms": 0.0,
            "tokens_per_sec": 0.0,
            "peak_vram_gb": 0.0,
            "speedup_x": 0.0,
            "wall_seconds": round(time.monotonic() - started, 2),
            "gpu_name": "Modal CPU-16" if is_prep else "NVIDIA H200",
            "error": str(exc),
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if modal is not None:
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    hf_secret = modal.Secret.from_name("huggingface-secret")

    opt_evo_image = (
        modal.Image.from_registry(HALO_IMAGE_URI)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "HALO_IN_CONTAINER": "1",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{MOUNT_ROOT}/hf",
                "HF_DATASETS_CACHE": f"{MOUNT_ROOT}/hf/datasets",
                "HALO_DATA_ROOT": MOUNT_ROOT,
                "REF_ROOT": f"{MOUNT_ROOT}/reference",
            }
        )
        .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
        .add_local_dir(str(REPO_ROOT / "scripts" / "opt_evo"), remote_path="/workspace/scripts/opt_evo")
        .add_local_dir(
            str(REPO_ROOT / "scripts" / "benchmarks" / "reference"),
            remote_path="/workspace/scripts/benchmarks/reference",
        )
        .add_local_dir(str(REPO_ROOT / "scripts" / "training"), remote_path="/workspace/scripts/training")
        .add_local_dir(str(REPO_ROOT / "scripts" / "before_training"), remote_path="/workspace/scripts/before_training")
        .add_local_file(str(REPO_ROOT / "scripts" / "cli_arguments.py"), remote_path="/workspace/scripts/cli_arguments.py")
        .add_local_dir(str(REPO_ROOT / "tests" / "common"), remote_path="/workspace/tests/common")
    )

    @app.function(
        image=opt_evo_image,
        cpu=8.0,
        memory=32768,
        volumes={MOUNT_ROOT: volume},
        secrets=[hf_secret],
        timeout=1200,
    )
    def prepare_row_data_cpu(row_id: str, point: str = "4096x2") -> dict[str, Any]:
        res = _prepare_data_in_container(row_id, point)
        try:
            volume.commit()
        except Exception:
            pass
        return res

    @app.function(
        image=opt_evo_image,
        cpu=16.0,
        memory=32768,
        volumes={MOUNT_ROOT: volume},
        secrets=[hf_secret],
        timeout=1200,
    )
    def run_genome_cpu16(
        genome_dict: dict[str, Any],
        baseline_step_time_ms: float,
        baseline_tokens_per_sec: float = 0.0,
        root_dir: str = f"{MOUNT_ROOT}/reference",
    ) -> dict[str, Any]:
        return _run_compare_in_container(
            genome_dict,
            baseline_step_time_ms,
            baseline_tokens_per_sec=baseline_tokens_per_sec,
            root_dir=root_dir,
        )

    @app.function(
        image=opt_evo_image,
        gpu="H200:1",
        volumes={MOUNT_ROOT: volume},
        secrets=[hf_secret],
        timeout=2400,
    )
    def run_genome_h200_1gpu(
        genome_dict: dict[str, Any],
        baseline_step_time_ms: float,
        baseline_tokens_per_sec: float = 0.0,
        root_dir: str = f"{MOUNT_ROOT}/reference",
    ) -> dict[str, Any]:
        return _run_compare_in_container(
            genome_dict,
            baseline_step_time_ms,
            baseline_tokens_per_sec=baseline_tokens_per_sec,
            root_dir=root_dir,
        )

    @app.function(
        image=opt_evo_image,
        gpu="H200:2",
        volumes={MOUNT_ROOT: volume},
        secrets=[hf_secret],
        timeout=2400,
    )
    def run_genome_h200_2gpu(
        genome_dict: dict[str, Any],
        baseline_step_time_ms: float,
        baseline_tokens_per_sec: float = 0.0,
        root_dir: str = f"{MOUNT_ROOT}/reference",
    ) -> dict[str, Any]:
        return _run_compare_in_container(
            genome_dict,
            baseline_step_time_ms,
            baseline_tokens_per_sec=baseline_tokens_per_sec,
            root_dir=root_dir,
        )


def evaluate_genome_on_modal(
    genome: HaloGenome,
    baseline_step_time_ms: float,
    baseline_tokens_per_sec: float = 0.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Dispatch a HaloGenome to the appropriate Modal H200 or CPU16 worker."""
    spec = TRACK_SPECS[genome.track_id]
    if dry_run:
        cmd = genome_to_compare_command(genome, mode="measure", root_dir=f"{MOUNT_ROOT}/reference")
        return {
            "valid": True,
            "genome_id": genome.genome_id,
            "step_time_ms": spec.baseline_step_time_ms,
            "tokens_per_sec": spec.baseline_tokens_per_sec,
            "peak_vram_gb": spec.baseline_peak_vram_gb,
            "speedup_x": 1.0,
            "wall_seconds": 0.0,
            "gpu_name": f"Modal dry-run ({genome.row_id})",
            "dry_run_cmd": cmd,
        }

    if modal is None:
        raise RuntimeError("The `modal` package is not installed in this Python environment.")

    if is_preparation_row(genome.row_id):
        return run_genome_cpu16.remote(genome.to_dict(), baseline_step_time_ms, baseline_tokens_per_sec)
    if spec.default_gpus == 2 and "ep2" in genome.row_id:
        return run_genome_h200_2gpu.remote(genome.to_dict(), baseline_step_time_ms, baseline_tokens_per_sec)
    return run_genome_h200_1gpu.remote(genome.to_dict(), baseline_step_time_ms, baseline_tokens_per_sec)


def _focused_mutate_for_row(
    parent: HaloGenome,
    rng: random.Random,
    genome_id: str,
    generation: int,
) -> HaloGenome:
    """Mutate genes that have real, direct runtime effect on the target Modal row."""
    if is_preparation_row(parent.row_id):
        # Mutate real CPU16 tokenization/preparation knobs recorded by preparation.py
        new_genes = dict(parent.genes)
        cpu_knobs = {
            "tokenizers_parallelism": ("false", "true"),
            "rayon_num_threads": (1, 2, 4, 8),
            "omp_num_threads": (1, 2, 4),
            "tokenization_batch_size": (256, 1000, 4096, 8192),
        }
        keys = list(cpu_knobs.keys())
        rng.shuffle(keys)
        changed = []
        for k in keys[: rng.choice((1, 2))]:
            old = new_genes.get(k)
            alts = [c for c in cpu_knobs[k] if c != old]
            if alts:
                nv = rng.choice(alts)
                new_genes[k] = nv
                changed.append(f"{k}: {old}->{nv}")
        return HaloGenome(
            genome_id=genome_id,
            track_id=parent.track_id,
            row_id=parent.row_id,
            point=parent.point,
            genes=new_genes,
            generation=generation,
            parent_ids=[parent.genome_id],
            mutation_op="mutate",
            mutation_summary="; ".join(changed) or "cpu-probe",
            code_patches=[],
        )

    # 1x H200 SFT row: focus on safe, real Hopper SFT levers (avoid crashing on unbuilt kernels)
    new_genes = dict(parent.genes)
    gpu_knobs: dict[str, tuple[Any, ...]] = {
        "attn_implementation": ("sdpa", "flash_attention_2"),
        "use_liger_kernel": (True, False),
        "gradient_checkpointing": (True,) if parent.track_id == "opt-inkling" else (False, True),
        "optim": ("adamw_torch_fused", "adamw_torch"),
        "dataloader_num_workers": (0, 2, 4, 8),
        "dataloader_pin_memory": (True, False),
        "dataloader_persistent_workers": (False, True),
        "dataloader_prefetch_factor": (2, 4, 6),
        "cuda_alloc_conf": (
            "expandable_segments:True",
            "expandable_segments:True,garbage_collection_threshold:0.8",
            "expandable_segments:True,max_split_size_mb:256",
        ),
        "cuda_device_max_connections": (1, 2, 4),
    }
    keys = list(gpu_knobs.keys())
    rng.shuffle(keys)
    changed = []
    for k in keys[: rng.choice((1, 2))]:
        old = new_genes.get(k)
        alts = [c for c in gpu_knobs[k] if c != old]
        if alts:
            nv = rng.choice(alts)
            new_genes[k] = nv
            changed.append(f"{k}: {old}->{nv}")
    if new_genes.get("dataloader_num_workers", 2) == 0:
        new_genes["dataloader_persistent_workers"] = False
        new_genes["dataloader_prefetch_factor"] = 2
    return HaloGenome(
        genome_id=genome_id,
        track_id=parent.track_id,
        row_id=parent.row_id,
        point=parent.point,
        genes=new_genes,
        generation=generation,
        parent_ids=[parent.genome_id],
        mutation_op="mutate",
        mutation_summary="; ".join(changed) or "gpu-probe",
        code_patches=[],
    )


def _code_patch_mutate(
    parent: HaloGenome,
    rng: random.Random,
    genome_id: str,
    generation: int,
) -> HaloGenome:
    """Mutate real Halo code-level patches (and baked tokenization batch size for CPU16)."""
    pool = list(TRACK_CODE_PATCHES.get(parent.track_id, ()))
    current = set(parent.code_patches)
    new_genes = dict(parent.genes)
    changed: list[str] = []

    if pool:
        k = rng.choice((1, 2)) if len(pool) >= 2 else 1
        for pid in rng.sample(pool, k=min(k, len(pool))):
            if pid in current:
                current.remove(pid)
                changed.append(f"-{pid}")
            else:
                current.add(pid)
                changed.append(f"+{pid}")

    if is_preparation_row(parent.row_id) and "fast_batched_text_tokenization" in current:
        choices = (1024, 2048, 4096, 8192)
        old_bs = int(new_genes.get("tokenization_batch_size", 2048))
        if not changed or rng.random() < 0.6:
            alts = [c for c in choices if c != old_bs]
            if alts:
                nv = rng.choice(alts)
                new_genes["tokenization_batch_size"] = nv
                changed.append(f"batch_size:{old_bs}->{nv}")

    ordered = sorted(current)
    return HaloGenome(
        genome_id=genome_id,
        track_id=parent.track_id,
        row_id=parent.row_id,
        point=parent.point,
        genes=new_genes,
        generation=generation,
        parent_ids=[parent.genome_id],
        mutation_op="code_mutate",
        mutation_summary="; ".join(changed) or "code-probe",
        code_patches=ordered,
    )


def _code_patch_crossover(
    pa: HaloGenome,
    pb: HaloGenome,
    rng: random.Random,
    genome_id: str,
    generation: int,
) -> HaloGenome:
    """Combine code patches from two elite parents."""
    pool = list(TRACK_CODE_PATCHES.get(pa.track_id, ()))
    sa, sb = set(pa.code_patches), set(pb.code_patches)
    child_set: set[str] = set()
    for pid in pool:
        in_a, in_b = pid in sa, pid in sb
        if in_a and in_b:
            child_set.add(pid)
        elif in_a or in_b:
            if rng.random() < 0.65:
                child_set.add(pid)
    new_genes = dict(pa.genes)
    if is_preparation_row(pa.row_id):
        new_genes["tokenization_batch_size"] = rng.choice(
            (
                int(pa.genes.get("tokenization_batch_size", 2048)),
                int(pb.genes.get("tokenization_batch_size", 2048)),
            )
        )
    ordered = sorted(child_set)
    return HaloGenome(
        genome_id=genome_id,
        track_id=pa.track_id,
        row_id=pa.row_id,
        point=pa.point,
        genes=new_genes,
        generation=generation,
        parent_ids=[pa.genome_id, pb.genome_id],
        mutation_op="code_crossover",
        mutation_summary="xover(" + "+".join(ordered) + ")" if ordered else "xover(base)",
        code_patches=ordered,
    )


def _seed_code_evo_gen0(
    base: HaloGenome,
    population_size: int,
    rng: random.Random,
) -> list[HaloGenome]:
    """Seed Gen 0 with high-signal code-patch candidates for the target track."""
    if base.track_id == "opt-hf":
        presets: list[tuple[list[str], dict[str, Any], str]] = [
            (["qwen3_compile_decoder_layers"], {}, "code: qwen3 per-layer torch.compile(dynamic=True)"),
            (["qwen3_compile_full_model"], {}, "code: qwen3 full-model torch.compile(default)"),
            (
                ["qwen3_compile_decoder_layers", "efficiency_defer_log_sync", "token_metrics_defer_sync"],
                {},
                "code: qwen3 per-layer compile + defer log sync + async token metrics",
            ),
        ]
    elif base.track_id == "opt-inkling":
        presets = [
            (["inkling2_native_rmsnorm", "sft_masked_metrics"], {}, "code: inkling2 native rmsnorm + masked metrics"),
            (
                ["inkling2_native_rmsnorm", "inkling2_compiled_loop_ops", "sft_masked_metrics"],
                {},
                "code: inkling2 native rmsnorm + compiled loop ops + masked metrics",
            ),
            (
                [
                    "inkling2_native_rmsnorm",
                    "inkling2_compiled_loop_ops",
                    "inkling2_flex_fastpath",
                    "sft_masked_metrics",
                    "efficiency_defer_log_sync",
                ],
                {},
                "code: inkling2 full stack (native rmsnorm + compiled loop + flex fastpath + masked + defer sync)",
            ),
        ]
    else:
        presets = [
            (["fast_batched_text_tokenization"], {"tokenization_batch_size": 2048}, "code: batched encode_batch_fast (2048) + inline filter"),
            (["pin_worker_tokenizer_threads"], {}, "code: pin Rayon/OMP threads=1 in multi-worker map"),
            (
                ["fast_batched_text_tokenization", "pin_worker_tokenizer_threads"],
                {"tokenization_batch_size": 4096},
                "code: batched encode_batch_fast (4096) + inline filter + pin threads=1",
            ),
        ]

    children: list[HaloGenome] = []
    for slot in range(1, population_size):
        gid = f"{base.track_id}-g00-c{slot:02d}"
        if slot - 1 < len(presets):
            pids, gene_ovr, summary = presets[slot - 1]
            new_genes = dict(base.genes)
            new_genes.update(gene_ovr)
            children.append(
                HaloGenome(
                    genome_id=gid,
                    track_id=base.track_id,
                    row_id=base.row_id,
                    point=base.point,
                    genes=new_genes,
                    generation=0,
                    parent_ids=[base.genome_id],
                    mutation_op="code_seed",
                    mutation_summary=summary,
                    code_patches=sorted(pids),
                )
            )
        else:
            children.append(_code_patch_mutate(base, rng, gid, generation=0))
    return children


def _run_parallel_track_on_modal(
    track_id: str,
    row_id: str,
    point: str,
    generations: int,
    population_size: int,
    output_dir: Path,
    seed: int = 42,
    code_evo: bool = False,
) -> dict[str, Any]:
    """Run one real genetic optimization track on Modal with parallel per-generation evaluation."""
    from scripts.opt_evo.evo_engine import (  # noqa: E402
        EvalMetrics,
        EvaluatedCandidate,
        EvoConfig,
        build_lineage_dag,
        compute_fitness,
        compute_pareto_frontier,
    )

    spec = TRACK_SPECS[track_id]
    is_prep = is_preparation_row(row_id)
    rng = random.Random(seed)
    track_out = output_dir / track_id
    track_out.mkdir(parents=True, exist_ok=True)
    gen_log = track_out / "generations.jsonl"
    gen_log.write_text("")

    print(f"[{track_id}] Preparing canonical data for {row_id} ({point}) on Modal volume...", flush=True)
    prep_res = prepare_row_data_cpu.remote(row_id, point)
    if prep_res["returncode"] != 0:
        raise RuntimeError(f"[{track_id}] data prep failed: {prep_res['tail']}")
    print(f"[{track_id}] Data ready in {prep_res['seconds']}s.", flush=True)

    base = baseline_genome(track_id, row_id=row_id, point=point)
    # 1. Measure exact baseline first so all speedups are anchored to real measured baseline!
    print(f"[{track_id}] Measuring real baseline {base.genome_id} on Modal...", flush=True)
    base_raw = evaluate_genome_on_modal(base, 0.0, 0.0)
    if not base_raw.get("valid"):
        raise RuntimeError(f"[{track_id}] Baseline failed on Modal: {base_raw.get('error')}")

    base_ms = float(base_raw["step_time_ms"])
    base_tps = float(base_raw["tokens_per_sec"])
    base_vram = float(base_raw["peak_vram_gb"])
    base_step1_loss = base_raw.get("step1_loss")
    base_last_loss = base_raw.get("last_loss")
    base_sha256 = base_raw.get("content_sha256")
    print(
        f"[{track_id}] BASELINE measured: step={base_ms:.1f}ms | rate={base_tps:.1f} | "
        f"vram={base_vram:.1f}GB | step1_loss={base_step1_loss} | last_loss={base_last_loss} | sha={base_sha256}",
        flush=True,
    )

    def _check_parity(raw: dict[str, Any]) -> tuple[bool, str | None]:
        """Verify numerical loss parity (SFT) or bit-exact SHA-256 parity (tokenization)."""
        if is_prep:
            cand_sha = raw.get("content_sha256")
            if base_sha256 and cand_sha and cand_sha != base_sha256:
                return False, f"SHA-256 mismatch: {cand_sha} != {base_sha256}"
            return True, None
        c_s1 = raw.get("step1_loss")
        c_last = raw.get("last_loss")
        if base_step1_loss is not None and c_s1 is not None and abs(float(base_step1_loss)) > 1e-6:
            rel1 = abs(float(c_s1) - float(base_step1_loss)) / abs(float(base_step1_loss))
            if rel1 > 0.015:
                return False, f"step1_loss parity fail: {c_s1:.4f} vs base {base_step1_loss:.4f} ({rel1*100:.2f}%)"
        if base_last_loss is not None and c_last is not None and abs(float(base_last_loss)) > 1e-6:
            rel_last = abs(float(c_last) - float(base_last_loss)) / abs(float(base_last_loss))
            if rel_last > 0.05:
                return False, f"last_loss parity fail: {c_last:.4f} vs base {base_last_loss:.4f} ({rel_last*100:.2f}%)"
        return True, None

    def _to_candidate(g: HaloGenome, raw: dict[str, Any]) -> EvaluatedCandidate:
        valid = bool(raw.get("valid", False))
        err = raw.get("error")
        if valid and g.mutation_op != "baseline":
            parity_ok, parity_err = _check_parity(raw)
            if not parity_ok:
                valid = False
                err = parity_err
        step_ms = float(raw.get("step_time_ms", 0.0))
        tps = float(raw.get("tokens_per_sec", 0.0))
        vram = float(raw.get("peak_vram_gb", 0.0))
        if valid:
            spd = round(tps / base_tps, 4) if (is_prep and base_tps > 0) else round(base_ms / max(step_ms, 1e-3), 4)
        else:
            spd = 0.0
        fit = compute_fitness(spd, vram, spec.vram_budget_gb, vram_weight=0.08 if not is_prep else 0.0, valid=valid)
        m = EvalMetrics(
            valid=valid,
            step_time_ms=step_ms,
            tokens_per_sec=tps,
            peak_vram_gb=vram,
            speedup_x=spd,
            fitness=fit,
            step1_loss=raw.get("step1_loss"),
            last_loss=raw.get("last_loss"),
            time_to_first_step_s=raw.get("time_to_first_step_s"),
            wall_seconds=float(raw.get("wall_seconds", 0.0)),
            gpu_name=str(raw.get("gpu_name", "Modal CPU-16" if is_prep else "NVIDIA H200")),
            evaluator=("modal_code_cpu16" if is_prep else "modal_code_h200") if code_evo else ("modal_cpu16" if is_prep else "modal_h200"),
            error=err,
            raw_result=raw,
        )
        return EvaluatedCandidate(
            genome=g,
            metrics=m,
            timestamp=time.time(),
            compare_cmd=genome_to_compare_command(g, mode="measure", root_dir=f"{MOUNT_ROOT}/reference"),
            config_overrides={} if code_evo else genome_to_config_overrides(g),
            env_overrides={} if code_evo else genome_to_env(g),
            diff_from_baseline=diff_genomes(base, g),
        )

    def _eval_batch_parallel(genomes: list[HaloGenome]) -> list[EvaluatedCandidate]:
        if not genomes:
            return []
        worker_fn = run_genome_cpu16 if is_prep else run_genome_h200_1gpu
        inputs = [(g.to_dict(), base_ms, base_tps) for g in genomes]
        raws = list(worker_fn.starmap(inputs))
        return [_to_candidate(g, r) for g, r in zip(genomes, raws)]

    all_candidates: list[EvaluatedCandidate] = [_to_candidate(base, base_raw)]
    seen_fps = {base.fingerprint()}
    gen_history: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []

    def _record_gen(gen: int, pop: list[EvaluatedCandidate]) -> None:
        valid = [c for c in pop if c.metrics.valid]
        all_valid = [c for c in all_candidates if c.metrics.valid]
        inc = max(all_valid, key=lambda c: c.metrics.fitness) if all_valid else all_candidates[0]
        gbest = max(valid, key=lambda c: c.metrics.fitness) if valid else pop[0]
        summary = {
            "generation": gen,
            "population_size": len(pop),
            "valid_count": len(valid),
            "gen_best_id": gbest.genome.genome_id,
            "gen_best_speedup_x": gbest.metrics.speedup_x,
            "gen_best_fitness": gbest.metrics.fitness,
            "incumbent_id": inc.genome.genome_id,
            "incumbent_speedup_x": inc.metrics.speedup_x,
            "incumbent_step_time_ms": inc.metrics.step_time_ms,
            "incumbent_tokens_per_sec": inc.metrics.tokens_per_sec,
            "incumbent_peak_vram_gb": inc.metrics.peak_vram_gb,
            "incumbent_fitness": inc.metrics.fitness,
            "mean_fitness": round(sum(c.metrics.fitness for c in valid) / len(valid), 4) if valid else 0.0,
            "mean_speedup_x": round(sum(c.metrics.speedup_x for c in valid) / len(valid), 4) if valid else 0.0,
        }
        gen_history.append(summary)
        selections.append(
            {
                "generation": gen,
                "selected": inc.genome.genome_id,
                "speedup_x": inc.metrics.speedup_x,
                "fitness": inc.metrics.fitness,
                "candidate_ids": [c.genome.genome_id for c in pop],
            }
        )
        with gen_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary) + "\n")
        print(
            f"[{track_id}] Gen {gen}: incumbent={inc.genome.genome_id} "
            f"speedup={inc.metrics.speedup_x:.3f}x step={inc.metrics.step_time_ms:.1f}ms "
            f"rate={inc.metrics.tokens_per_sec:.1f} vram={inc.metrics.peak_vram_gb:.1f}GB",
            flush=True,
        )

    # Gen 0 remaining candidates
    g0_children: list[HaloGenome] = []
    if code_evo:
        for cand_g in _seed_code_evo_gen0(base, population_size, rng):
            if cand_g.fingerprint() not in seen_fps:
                seen_fps.add(cand_g.fingerprint())
                g0_children.append(cand_g)
    else:
        for slot in range(1, population_size):
            for _ in range(12):
                cand_g = _focused_mutate_for_row(base, rng, f"{track_id}-g00-c{slot:02d}", generation=0)
                if cand_g.fingerprint() not in seen_fps:
                    seen_fps.add(cand_g.fingerprint())
                    g0_children.append(cand_g)
                    break
    g0_eval = _eval_batch_parallel(g0_children)
    all_candidates.extend(g0_eval)
    population = [all_candidates[0]] + g0_eval
    _record_gen(0, population)

    # Generations 1..generations
    for gen in range(1, generations + 1):
        ranked = sorted(population, key=lambda c: c.metrics.fitness, reverse=True)
        elites = ranked[: min(2, len(ranked))]
        valid_pool = [c for c in ranked if c.metrics.valid] or ranked
        children: list[HaloGenome] = []
        for slot in range(1, max(1, population_size - len(elites)) + 1):
            gid = f"{track_id}-g{gen:02d}-c{slot:02d}"
            chosen: HaloGenome | None = None
            for _ in range(16):
                if code_evo:
                    if len(valid_pool) >= 2 and rng.random() < 0.35:
                        pa, pb = rng.sample(valid_pool, 2)
                        c_g = _code_patch_crossover(pa.genome, pb.genome, rng, genome_id=gid, generation=gen)
                        c_g = _code_patch_mutate(c_g, rng, genome_id=gid, generation=gen)
                        c_g.parent_ids = [pa.genome.genome_id, pb.genome.genome_id]
                        c_g.mutation_op = "code_crossover+mutate"
                    else:
                        parent = max(rng.sample(valid_pool, k=min(2, len(valid_pool))), key=lambda x: x.metrics.fitness)
                        c_g = _code_patch_mutate(parent.genome, rng, genome_id=gid, generation=gen)
                else:
                    if len(valid_pool) >= 2 and rng.random() < 0.35:
                        pa, pb = rng.sample(valid_pool, 2)
                        c_g = crossover_genomes(pa.genome, pb.genome, rng, genome_id=gid, generation=gen)
                        c_g = _focused_mutate_for_row(c_g, rng, genome_id=gid, generation=gen)
                        c_g.parent_ids = [pa.genome.genome_id, pb.genome.genome_id]
                        c_g.mutation_op = "crossover+mutate"
                    else:
                        parent = max(rng.sample(valid_pool, k=min(2, len(valid_pool))), key=lambda x: x.metrics.fitness)
                        c_g = _focused_mutate_for_row(parent.genome, rng, genome_id=gid, generation=gen)
                if c_g.fingerprint() not in seen_fps:
                    seen_fps.add(c_g.fingerprint())
                    chosen = c_g
                    break
            if chosen is not None:
                children.append(chosen)
        eval_children = _eval_batch_parallel(children)
        all_candidates.extend(eval_children)
        population = list(elites) + eval_children
        _record_gen(gen, population)

    pareto_ids = compute_pareto_frontier(all_candidates)
    valid_all = [c for c in all_candidates if c.metrics.valid]
    leader = max(valid_all, key=lambda c: c.metrics.fitness) if valid_all else all_candidates[0]
    lineage = build_lineage_dag(all_candidates, leader.genome.genome_id)

    cfg = EvoConfig(
        track_id=track_id,
        row_id=row_id,
        point=point,
        population_size=population_size,
        generations=generations,
        seed=seed,
    )
    payload = {
        "track_id": track_id,
        "display_name": spec.display_name,
        "model_family": spec.model_family,
        "model_id": spec.model_id,
        "row_id": row_id,
        "point": point,
        "default_gpus": 0 if is_prep else 1,
        "vram_budget_gb": spec.vram_budget_gb,
        "categories": list(spec.categories),
        "notes": spec.notes,
        "evaluator": "modal_cpu16" if is_prep else "modal_h200",
        "config": asdict(cfg),
        "baseline": all_candidates[0].to_dict(),
        "leader": leader.to_dict(),
        "pareto_ids": pareto_ids,
        "generations": gen_history,
        "selections": selections,
        "lineage": lineage,
        "candidates": [c.to_dict() for c in all_candidates],
    }
    (track_out / "TRACK_RESULT.json").write_text(json.dumps(payload, indent=2) + "\n")
    (track_out / "LEADER.json").write_text(json.dumps(payload["leader"], indent=2) + "\n")
    (track_out / "SELECTIONS.json").write_text(json.dumps(payload["selections"], indent=2) + "\n")
    return payload


if modal is not None:

    @app.local_entrypoint()
    def modal_main(
        track: str = "opt-hf",
        point: str = "",
        generations: int = 3,
        population: int = 4,
        out: str = "data/opt_evo",
        campaign: bool = False,
        tracks: str = "",
        code_evo: bool = False,
        export_html: str = "data/opt_evo/dashboard.html",
        export_html_extra: str = "",
        dry_run: bool = False,
    ) -> None:
        """Run real Modal H200 + CPU16 genetic optimization and export the multi-model dashboard."""
        from scripts.opt_evo.dashboard import export_static_html  # noqa: E402

        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)

        if campaign or tracks:
            selected = (
                [t.strip() for t in tracks.split(",") if t.strip()]
                if tracks
                else list(CAMPAIGN_TRACK_ROWS.keys())
            )
            mode_label = "CODE-LEVEL PATCH" if code_evo else "CONFIG/ENV"
            print(
                f"[modal_opt_evo] Starting REAL Modal {mode_label} campaign across {len(selected)} tracks "
                f"({generations} gens x {population} pop): {selected}",
                flush=True,
            )
            row_matrix = load_reference_row_matrix()
            track_payloads: dict[str, Any] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as pool:
                fut_map = {}
                for idx, tid in enumerate(selected):
                    row_id, pt, _ = CAMPAIGN_TRACK_ROWS[tid]
                    fut = pool.submit(
                        _run_parallel_track_on_modal,
                        tid,
                        row_id,
                        pt,
                        generations,
                        population,
                        out_dir,
                        42 + idx * 101,
                        code_evo,
                    )
                    fut_map[fut] = tid
                for fut in concurrent.futures.as_completed(fut_map):
                    tid = fut_map[fut]
                    track_payloads[tid] = fut.result()

            ordered_payloads = {tid: track_payloads[tid] for tid in selected if tid in track_payloads}
            state = {
                "schema_version": "halo-opt-evo/v1",
                "generated_at": time.time(),
                "evaluator": "modal_code_evo_h200+cpu16_live" if code_evo else "modal_h200+cpu16_live",
                "track_order": list(ordered_payloads.keys()),
                "reference_matrix": {
                    "total_rows": row_matrix["total_rows"],
                    "by_track_counts": {k: len(v) for k, v in row_matrix["by_track"].items()},
                    "by_category_counts": {k: len(v) for k, v in row_matrix["by_category"].items()},
                },
                "tracks": ordered_payloads,
            }
            dash_json = out_dir / ("CODE_DASHBOARD.json" if code_evo else "DASHBOARD.json")
            dash_json.write_text(json.dumps(state, indent=2) + "\n")
            if export_html:
                export_static_html(state, Path(export_html))
                print(f"[modal_opt_evo] Exported dashboard HTML -> {export_html}", flush=True)
            if export_html_extra:
                export_static_html(state, Path(export_html_extra))
                print(f"[modal_opt_evo] Exported dashboard HTML -> {export_html_extra}", flush=True)
            print(f"\n=== REAL MODAL {mode_label} GENETIC OPTIMIZATION SUMMARY ===", flush=True)
            for tid, tp in ordered_payloads.items():
                b = tp["baseline"]["metrics"]
                l = tp["leader"]["metrics"]
                patches = tp["leader"]["genome"].get("code_patches", [])
                print(
                    f"  {tid:13s} | {tp['row_id']:38s} | "
                    f"base={b['step_time_ms']:8.1f}ms ({b['tokens_per_sec']:10.1f}/s) -> "
                    f"best={l['step_time_ms']:8.1f}ms ({l['tokens_per_sec']:10.1f}/s) | "
                    f"speedup={l['speedup_x']:.3f}x | vram={l['peak_vram_gb']:.1f}GB | "
                    f"loss={b.get('step1_loss')}->{l.get('step1_loss')} | patches={patches}",
                    flush=True,
                )
            return

        if generations <= 0:
            g = baseline_genome(track, point=point or None)
            spec = TRACK_SPECS[track]
            res = evaluate_genome_on_modal(g, spec.baseline_step_time_ms, dry_run=dry_run)
            print(json.dumps(res, indent=2))
            return

        row_id, pt, _ = CAMPAIGN_TRACK_ROWS.get(track, (TRACK_SPECS[track].primary_row, TRACK_SPECS[track].primary_point, "h200_1gpu"))
        if point:
            pt = point
        tp = _run_parallel_track_on_modal(track, row_id, pt, generations, population, out_dir, code_evo=code_evo)
        print(f"[modal_opt_evo] Finished {track}: speedup={tp['leader']['metrics']['speedup_x']:.3f}x", flush=True)
