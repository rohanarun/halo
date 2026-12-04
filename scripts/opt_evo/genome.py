"""Halo Optimization Genome, Per-Track Search Spaces, and compare.py Generators.

Defines:
  - Track specifications for ALL 7 Halo optimization tracks:
      opt-gemma, opt-hf, opt-mistral, opt-inkling, opt-gpt-oss, opt-nemotron, opt-meta
  - Exact alignment with `scripts/benchmarks/reference/rows.yaml` and `compare.py`
    categories (`sft-step-time`, `data-processing`, `tokenization`, `async-rl`, `weight-sync`).
  - Gene spaces covering training, kernel, memory, dataloader, torch.compile, fusion,
    parallelism, and code-patch candidate hooks.
  - Mutation, crossover, diffing, YAML override, env-var, and `compare.py` CLI generators.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = REPO_ROOT / "scripts" / "benchmarks" / "reference"
ROWS_YAML_PATH = REFERENCE_DIR / "rows.yaml"

ALL_TRACKS: tuple[str, ...] = (
    "opt-gemma",
    "opt-hf",
    "opt-mistral",
    "opt-inkling",
    "opt-gpt-oss",
    "opt-nemotron",
    "opt-meta",
)

# Canonical user-facing categories aligned with Halo's reference benchmark suite.
CATEGORIES: tuple[str, ...] = (
    "sft-step-time",
    "data-processing",
    "tokenization",
    "async-rl",
    "weight-sync",
)

# Mapping from rows.yaml category values to canonical CATEGORIES.
RAW_TO_CANONICAL_CATEGORY: dict[str, str] = {
    "step-time": "sft-step-time",
    "data-processing": "data-processing",
    "tokenization": "tokenization",
    "rl": "async-rl",
    "weight-sync": "weight-sync",
}


@dataclass(frozen=True)
class GeneSpec:
    """Single optimizable gene in a Halo optimization genome."""

    name: str
    group: str  # training | kernel | memory | dataloader | compile | fusion | parallelism | patch
    choices: tuple[Any, ...]
    default: Any
    description: str
    affects_equivalence: bool = False


@dataclass(frozen=True)
class TrackSpec:
    """Metadata and default benchmark anchor for a Halo optimization track."""

    track_id: str
    display_name: str
    model_family: str
    primary_row: str
    primary_point: str
    model_id: str
    default_gpus: int
    vram_budget_gb: float
    baseline_step_time_ms: float
    baseline_tokens_per_sec: float
    baseline_peak_vram_gb: float
    categories: tuple[str, ...]
    row_prefixes: tuple[str, ...]
    extra_genes: tuple[str, ...] = ()
    notes: str = ""


# ---------------------------------------------------------------------------
# Master Gene Library (training / kernel / memory / dataloader / compile /
# fusion / parallelism / code-patch candidate hooks)
# ---------------------------------------------------------------------------

GENE_LIBRARY: dict[str, GeneSpec] = {
    # --- Kernel & Fusion ---
    "attn_implementation": GeneSpec(
        name="attn_implementation",
        group="kernel",
        choices=("sdpa", "flash_attention_2", "flash_attention_3"),
        default="sdpa",
        description="Attention kernel backend (SDPA, FA2, FA3 Hopper).",
    ),
    "use_liger_kernel": GeneSpec(
        name="use_liger_kernel",
        group="fusion",
        choices=(True, False),
        default=True,
        description="Enable fused Liger RMSNorm, RoPE, SwiGLU, and cross-entropy kernels.",
    ),
    "liger_fused_linear_ce": GeneSpec(
        name="liger_fused_linear_ce",
        group="fusion",
        choices=(False, True),
        default=False,
        description="Use Liger fused linear + cross-entropy to avoid materializing full vocab logits.",
    ),
    "use_grouped_gemm": GeneSpec(
        name="use_grouped_gemm",
        group="kernel",
        choices=(True, False),
        default=True,
        description="Use grouped GEMM / Triton fused MoE dispatch instead of looped experts.",
    ),
    "fp32_experts": GeneSpec(
        name="fp32_experts",
        group="kernel",
        choices=(False, True),
        default=False,
        description="Keep MoE expert weights in bf16 (False) vs fp32 (True).",
    ),
    "moe_permute_fusion": GeneSpec(
        name="moe_permute_fusion",
        group="fusion",
        choices=(False, True),
        default=False,
        description="Fuse token permutation & unpermutation kernels around MoE routing.",
    ),
    # --- Compile ---
    "torch_compile": GeneSpec(
        name="torch_compile",
        group="compile",
        choices=(False, True),
        default=False,
        description="Enable torch.compile on transformer blocks.",
    ),
    "torch_compile_mode": GeneSpec(
        name="torch_compile_mode",
        group="compile",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        default="default",
        description="Inductor compilation mode when torch_compile is enabled.",
    ),
    "inductor_epilogue_fusion": GeneSpec(
        name="inductor_epilogue_fusion",
        group="compile",
        choices=(False, True),
        default=False,
        description="Enable TorchInductor pointwise epilogue fusion.",
    ),
    # --- Memory ---
    "gradient_checkpointing": GeneSpec(
        name="gradient_checkpointing",
        group="memory",
        choices=(False, True),
        default=False,
        description="Activation checkpointing (trades ~20% compute for ~35% VRAM reduction).",
    ),
    "activation_offload": GeneSpec(
        name="activation_offload",
        group="memory",
        choices=(False, True),
        default=False,
        description="Async CPU offload of saved activations during backward.",
    ),
    "cuda_alloc_conf": GeneSpec(
        name="cuda_alloc_conf",
        group="memory",
        choices=(
            "expandable_segments:True",
            "expandable_segments:True,garbage_collection_threshold:0.8",
            "expandable_segments:True,max_split_size_mb:256",
            "default",
        ),
        default="expandable_segments:True",
        description="PYTORCH_CUDA_ALLOC_CONF allocator tuning for fragmentation control.",
    ),
    "ep_lazy_loading": GeneSpec(
        name="ep_lazy_loading",
        group="memory",
        choices=(True, False),
        default=True,
        description="Lazy-load only local expert shards per EP rank.",
    ),
    # --- Training / Optimizer ---
    "optim": GeneSpec(
        name="optim",
        group="training",
        choices=("adamw_torch_fused", "adamw_torch", "adamw_8bit"),
        default="adamw_torch_fused",
        description="Optimizer kernel implementation.",
    ),
    "bf16_full_eval": GeneSpec(
        name="bf16_full_eval",
        group="training",
        choices=(True, False),
        default=True,
        description="Keep buffers and auxiliary ops in bf16.",
    ),
    "zero_grad_set_to_none": GeneSpec(
        name="zero_grad_set_to_none",
        group="training",
        choices=(True, False),
        default=True,
        description="Use set_to_none=True in optimizer.zero_grad() to eliminate memset overhead.",
    ),
    "cuda_device_max_connections": GeneSpec(
        name="cuda_device_max_connections",
        group="training",
        choices=(1, 2, 4, 8),
        default=1,
        description="CUDA_DEVICE_MAX_CONNECTIONS for comm/compute overlap vs deterministic stream ordering.",
    ),
    # --- Dataloader & CPU Preparation ---
    "dataloader_num_workers": GeneSpec(
        name="dataloader_num_workers",
        group="dataloader",
        choices=(0, 2, 4, 8),
        default=2,
        description="PyTorch DataLoader worker count.",
    ),
    "dataloader_pin_memory": GeneSpec(
        name="dataloader_pin_memory",
        group="dataloader",
        choices=(True, False),
        default=True,
        description="Pin host memory for non-blocking H2D batch copies.",
    ),
    "dataloader_prefetch_factor": GeneSpec(
        name="dataloader_prefetch_factor",
        group="dataloader",
        choices=(2, 4, 6),
        default=2,
        description="Number of batches prefetched per DataLoader worker.",
    ),
    "dataloader_persistent_workers": GeneSpec(
        name="dataloader_persistent_workers",
        group="dataloader",
        choices=(False, True),
        default=False,
        description="Keep DataLoader workers alive across epochs/steps.",
    ),
    "tokenization_batch_size": GeneSpec(
        name="tokenization_batch_size",
        group="dataloader",
        choices=(256, 1000, 4096, 8192),
        default=1000,
        description="Batch size for Arrow/Rust fast tokenizer map in data-processing/tokenization rows.",
    ),
    "tokenizers_parallelism": GeneSpec(
        name="tokenizers_parallelism",
        group="dataloader",
        choices=("false", "true"),
        default="false",
        description="TOKENIZERS_PARALLELISM for Rust fast tokenizers under multiprocessing.",
    ),
    "rayon_num_threads": GeneSpec(
        name="rayon_num_threads",
        group="dataloader",
        choices=(1, 2, 4, 8),
        default=1,
        description="RAYON_NUM_THREADS per worker for HuggingFace Rust tokenizers.",
    ),
    "omp_num_threads": GeneSpec(
        name="omp_num_threads",
        group="dataloader",
        choices=(1, 2, 4),
        default=1,
        description="OMP_NUM_THREADS for CPU workers to avoid thread oversubscription.",
    ),
    # --- Parallelism & Comm ---
    "expert_parallel_overlap": GeneSpec(
        name="expert_parallel_overlap",
        group="parallelism",
        choices=(False, True),
        default=False,
        description="Overlap All-to-All MoE dispatch/combine with shared-expert / attention compute.",
    ),
    "fsdp_prefetch_policy": GeneSpec(
        name="fsdp_prefetch_policy",
        group="parallelism",
        choices=("none", "backward_pre", "forward_and_backward"),
        default="backward_pre",
        description="FSDP2 all-gather prefetching policy.",
    ),
    "nccl_buffsize_mb": GeneSpec(
        name="nccl_buffsize_mb",
        group="parallelism",
        choices=(4, 8, 16, 32),
        default=8,
        description="NCCL_BUFFSIZE (MiB) for NVLink/IB collective throughput.",
    ),
    "async_weight_sync_bucket_mb": GeneSpec(
        name="async_weight_sync_bucket_mb",
        group="parallelism",
        choices=(64, 128, 256, 512),
        default=128,
        description="Bucket size (MiB) for online RL trainer->rollout weight sync.",
    ),
    # --- Code-Patch Candidate Hooks ---
    "patch_hook": GeneSpec(
        name="patch_hook",
        group="patch",
        choices=(
            "none",
            "fused_moe_router_topk",
            "async_alltoall_dispatch",
            "zero_copy_collator",
            "chunked_ce_loss",
            "fused_lora_qkv_proj",
            "fast_rust_chat_template",
            "bucketed_weight_broadcast",
        ),
        default="none",
        description="Named Halo code-patch candidate hook to apply in isolated worktree.",
    ),
}

COMMON_GENES: tuple[str, ...] = (
    "attn_implementation",
    "use_liger_kernel",
    "liger_fused_linear_ce",
    "torch_compile",
    "torch_compile_mode",
    "inductor_epilogue_fusion",
    "gradient_checkpointing",
    "activation_offload",
    "cuda_alloc_conf",
    "optim",
    "zero_grad_set_to_none",
    "cuda_device_max_connections",
    "dataloader_num_workers",
    "dataloader_pin_memory",
    "dataloader_prefetch_factor",
    "dataloader_persistent_workers",
    "tokenization_batch_size",
    "tokenizers_parallelism",
    "rayon_num_threads",
    "omp_num_threads",
    "fsdp_prefetch_policy",
    "nccl_buffsize_mb",
    "patch_hook",
)

MOE_EXTRA_GENES: tuple[str, ...] = (
    "use_grouped_gemm",
    "fp32_experts",
    "moe_permute_fusion",
    "ep_lazy_loading",
    "expert_parallel_overlap",
)

RL_EXTRA_GENES: tuple[str, ...] = (
    "async_weight_sync_bucket_mb",
)


TRACK_SPECS: dict[str, TrackSpec] = {
    "opt-gemma": TrackSpec(
        track_id="opt-gemma",
        display_name="Gemma 4 (26B-A4B MoE)",
        model_family="Gemma 4",
        primary_row="gemma4-26b-a4b-sft-ep2",
        primary_point="4096x2",
        model_id="google/gemma-4-26B-A4B-it",
        default_gpus=2,
        vram_budget_gb=141.0,
        baseline_step_time_ms=1420.0,
        baseline_tokens_per_sec=11538.0,
        baseline_peak_vram_gb=86.4,
        categories=("sft-step-time", "data-processing", "tokenization"),
        row_prefixes=("gemma4-",),
        extra_genes=MOE_EXTRA_GENES,
        notes="Gemma 4 26B-A4B MoE SFT (EP2/EP8), SMPO, DPO-LoRA, Reward, Embedding, Self-Distill, Offline-GRPO, CPU prep.",
    ),
    "opt-hf": TrackSpec(
        track_id="opt-hf",
        display_name="HF Dense & MoE (Qwen3 / Qwen3.5)",
        model_family="Qwen3 / Qwen3.5",
        primary_row="qwen3-4b-sft-1gpu",
        primary_point="4096x2",
        model_id="Qwen/Qwen3-4B-Instruct-2507",
        default_gpus=1,
        vram_budget_gb=141.0,
        baseline_step_time_ms=415.0,
        baseline_tokens_per_sec=19739.0,
        baseline_peak_vram_gb=44.2,
        categories=("sft-step-time", "data-processing", "tokenization"),
        row_prefixes=("qwen3-", "qwen3.5-"),
        extra_genes=MOE_EXTRA_GENES,
        notes="Qwen3-4B 1GPU SFT/LoRA/Offline-GRPO, Qwen3-8B FSDP2/CP2/TP2, Qwen3.5-9B KTO, Qwen3.5-35B-A3B EP8.",
    ),
    "opt-mistral": TrackSpec(
        track_id="opt-mistral",
        display_name="Mistral Small 4 (119B MoE)",
        model_family="Mistral Small 4",
        primary_row="mistral-small-4-sft-ep8",
        primary_point="4096x1",
        model_id="mistralai/Mistral-Small-4-119B-2603",
        default_gpus=8,
        vram_budget_gb=141.0,
        baseline_step_time_ms=2680.0,
        baseline_tokens_per_sec=12226.0,
        baseline_peak_vram_gb=118.5,
        categories=("sft-step-time", "data-processing", "tokenization"),
        row_prefixes=("mistral-small-4-",),
        extra_genes=MOE_EXTRA_GENES,
        notes="Mistral Small 4 119B BF16 SFT EP8, Offline-GRPO EP8, CPU data-processing & tokenization.",
    ),
    "opt-inkling": TrackSpec(
        track_id="opt-inkling",
        display_name="Inkling-2 (Mini 1GPU / Small EP4)",
        model_family="Inkling-2",
        primary_row="inkling2-mini-sft-lora-1gpu",
        primary_point="4096x2",
        model_id="thinkingmachines/Inkling-2-Mini",
        default_gpus=1,
        vram_budget_gb=141.0,
        baseline_step_time_ms=340.0,
        baseline_tokens_per_sec=24094.0,
        baseline_peak_vram_gb=31.8,
        categories=("sft-step-time", "data-processing", "tokenization"),
        row_prefixes=("inkling2-",),
        extra_genes=MOE_EXTRA_GENES,
        notes="Inkling-2 Mini 1GPU LoRA SFT, Inkling-2 Small EP4 LoRA SFT, CPU data-processing & tokenization.",
    ),
    "opt-gpt-oss": TrackSpec(
        track_id="opt-gpt-oss",
        display_name="GPT-OSS 20B (MoE + Online RL)",
        model_family="GPT-OSS 20B",
        primary_row="gpt-oss-20b-sft-ep2",
        primary_point="4096x2",
        model_id="openai/gpt-oss-20b",
        default_gpus=2,
        vram_budget_gb=141.0,
        baseline_step_time_ms=1180.0,
        baseline_tokens_per_sec=13884.0,
        baseline_peak_vram_gb=74.6,
        categories=("sft-step-time", "data-processing", "tokenization", "async-rl", "weight-sync"),
        row_prefixes=("gpt-oss-20b-",),
        extra_genes=MOE_EXTRA_GENES + RL_EXTRA_GENES,
        notes="Full 20-row suite: SFT EP2/EP8/CP8/TP2/ETP2, SMPO, DPO, Reward, Cls, Emb, Self-Distill, Online/Offline GRPO, Weight-Sync.",
    ),
    "opt-nemotron": TrackSpec(
        track_id="opt-nemotron",
        display_name="Nemotron 3.5 Lightning (30B-A3B)",
        model_family="Nemotron 3.5",
        primary_row="nemotron-3.5-lightning-sft-ep8",
        primary_point="4096x2",
        model_id="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        default_gpus=8,
        vram_budget_gb=141.0,
        baseline_step_time_ms=1310.0,
        baseline_tokens_per_sec=25013.0,
        baseline_peak_vram_gb=68.2,
        categories=("sft-step-time", "data-processing", "tokenization"),
        row_prefixes=("nemotron-3.5-",),
        extra_genes=MOE_EXTRA_GENES,
        notes="Nemotron 3.5 Lightning 30B-A3B hybrid Mamba-MoE SFT/LoRA, SMPO, DPO, Offline-GRPO, CPU prep.",
    ),
    "opt-meta": TrackSpec(
        track_id="opt-meta",
        display_name="Halo Meta-Optimizer (Cross-Track)",
        model_family="All Halo Tracks",
        primary_row="qwen3-4b-sft-1gpu",
        primary_point="4096x2",
        model_id="cross-track-portfolio",
        default_gpus=1,
        vram_budget_gb=141.0,
        baseline_step_time_ms=980.0,
        baseline_tokens_per_sec=16500.0,
        baseline_peak_vram_gb=64.0,
        categories=("sft-step-time", "data-processing", "tokenization", "async-rl", "weight-sync"),
        row_prefixes=(),
        extra_genes=MOE_EXTRA_GENES + RL_EXTRA_GENES,
        notes="Cross-track meta-search optimizing shared Halo runtime, kernels, dataloader, and RL weight-sync defaults.",
    ),
}


def track_for_row_id(row_id: str) -> str:
    """Map a Halo reference row id to its optimization track."""
    for track_id, spec in TRACK_SPECS.items():
        if track_id == "opt-meta":
            continue
        if any(row_id.startswith(prefix) for prefix in spec.row_prefixes):
            return track_id
    return "opt-meta"


def load_reference_row_matrix(rows_yaml: Path | None = None) -> dict[str, Any]:
    """Load and group the exact rows from Halo's `scripts/benchmarks/reference/rows.yaml`.

    Falls back gracefully if PyYAML is not installed in a minimal Python environment.
    """
    path = rows_yaml or ROWS_YAML_PATH
    matrix: dict[str, Any] = {
        "rows_yaml": str(path),
        "total_rows": 0,
        "by_track": {t: [] for t in ALL_TRACKS},
        "by_category": {c: [] for c in CATEGORIES},
        "rows": [],
    }
    if not path.is_file():
        return matrix
    try:
        import yaml  # type: ignore

        raw = yaml.safe_load(path.read_text()) or {}
        rows = raw.get("rows") or []
    except Exception:
        return matrix

    for r in rows:
        row_id = str(r.get("id", ""))
        raw_cat = str(r.get("category", "step-time"))
        cat = RAW_TO_CANONICAL_CATEGORY.get(raw_cat, raw_cat)
        track = track_for_row_id(row_id)
        entry = {
            "id": row_id,
            "track": track,
            "category": cat,
            "raw_category": raw_cat,
            "method": str(r.get("method", "")),
            "launcher": str(r.get("launcher", "")),
            "nproc": int(r.get("nproc", 0) or 0),
            "unit": str(r.get("unit", "")),
            "status": str(r.get("status", "ready")),
            "config": str(r.get("config", "")),
            "model": (r.get("model") or {}).get("id", "") if isinstance(r.get("model"), dict) else str(r.get("model", "")),
        }
        matrix["rows"].append(entry)
        matrix["by_track"].setdefault(track, []).append(entry)
        matrix["by_category"].setdefault(cat, []).append(entry)
    matrix["total_rows"] = len(matrix["rows"])
    return matrix


def gene_specs_for_track(track_id: str) -> list[GeneSpec]:
    """Return the ordered list of GeneSpecs active for ``track_id``."""
    if track_id not in TRACK_SPECS:
        raise ValueError(f"Unknown track {track_id!r}; expected one of {ALL_TRACKS}")
    spec = TRACK_SPECS[track_id]
    names = list(COMMON_GENES) + [g for g in spec.extra_genes if g not in COMMON_GENES]
    return [GENE_LIBRARY[n] for n in names]


@dataclass
class HaloGenome:
    """One candidate optimization configuration + lineage metadata."""

    genome_id: str
    track_id: str
    row_id: str
    point: str
    genes: dict[str, Any]
    generation: int = 0
    parent_ids: list[str] = field(default_factory=list)
    mutation_op: str = "baseline"
    mutation_summary: str = "Baseline reference config"
    code_patches: list[str] = field(default_factory=list)

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "track_id": self.track_id,
                "row_id": self.row_id,
                "point": self.point,
                "genes": self.genes,
                "code_patches": sorted(self.code_patches),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "fingerprint": self.fingerprint(),
            "track_id": self.track_id,
            "row_id": self.row_id,
            "point": self.point,
            "genes": dict(self.genes),
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
            "mutation_op": self.mutation_op,
            "mutation_summary": self.mutation_summary,
            "code_patches": list(self.code_patches),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HaloGenome":
        return cls(
            genome_id=str(data["genome_id"]),
            track_id=str(data["track_id"]),
            row_id=str(data["row_id"]),
            point=str(data["point"]),
            genes=dict(data["genes"]),
            generation=int(data.get("generation", 0)),
            parent_ids=list(data.get("parent_ids", [])),
            mutation_op=str(data.get("mutation_op", "loaded")),
            mutation_summary=str(data.get("mutation_summary", "")),
            code_patches=list(data.get("code_patches", [])),
        )


def baseline_genome(
    track_id: str,
    row_id: str | None = None,
    point: str | None = None,
) -> HaloGenome:
    """Construct the exact unmodified baseline genome for a Halo track."""
    spec = TRACK_SPECS[track_id]
    genes = {g.name: g.default for g in gene_specs_for_track(track_id)}
    if track_id == "opt-inkling":
        # Matches scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml
        genes["gradient_checkpointing"] = True
        genes["use_liger_kernel"] = False
    return HaloGenome(
        genome_id=f"{track_id}-g00-base",
        track_id=track_id,
        row_id=row_id or spec.primary_row,
        point=point or spec.primary_point,
        genes=genes,
        generation=0,
        parent_ids=[],
        mutation_op="baseline",
        mutation_summary="Reference baseline configuration",
        code_patches=[],
    )


def random_genome(
    track_id: str,
    rng: random.Random,
    genome_id: str,
    generation: int = 0,
    row_id: str | None = None,
    point: str | None = None,
) -> HaloGenome:
    """Sample a random valid genome in ``track_id``'s search space."""
    spec = TRACK_SPECS[track_id]
    genes: dict[str, Any] = {}
    for g in gene_specs_for_track(track_id):
        genes[g.name] = rng.choice(g.choices)
    _repair_genome_constraints(genes)
    patches = [genes["patch_hook"]] if genes.get("patch_hook", "none") != "none" else []
    return HaloGenome(
        genome_id=genome_id,
        track_id=track_id,
        row_id=row_id or spec.primary_row,
        point=point or spec.primary_point,
        genes=genes,
        generation=generation,
        parent_ids=[],
        mutation_op="random_init",
        mutation_summary="Initial random exploration sample",
        code_patches=patches,
    )


def _repair_genome_constraints(genes: dict[str, Any]) -> None:
    """Enforce inter-gene validity constraints so every candidate is launchable."""
    if not genes.get("torch_compile", False):
        genes["torch_compile_mode"] = "default"
        genes["inductor_epilogue_fusion"] = False
    if not genes.get("use_liger_kernel", True):
        genes["liger_fused_linear_ce"] = False
    if genes.get("dataloader_num_workers", 2) == 0:
        genes["dataloader_persistent_workers"] = False
        genes["dataloader_prefetch_factor"] = 2
    if genes.get("activation_offload", False):
        genes["gradient_checkpointing"] = True


def mutate_genome(
    parent: HaloGenome,
    rng: random.Random,
    genome_id: str,
    generation: int,
    mutation_rate: float = 0.22,
    min_mutations: int = 1,
    max_mutations: int = 3,
) -> HaloGenome:
    """Mutate 1..max_mutations genes of ``parent``, returning a child HaloGenome."""
    specs = gene_specs_for_track(parent.track_id)
    new_genes = copy.deepcopy(parent.genes)
    changed: list[str] = []

    candidates = [s for s in specs if len(s.choices) > 1]
    rng.shuffle(candidates)
    target_changes = max(min_mutations, min(max_mutations, int(round(len(candidates) * mutation_rate))))

    for spec in candidates:
        if len(changed) >= target_changes:
            break
        old_val = new_genes.get(spec.name, spec.default)
        alts = [c for c in spec.choices if c != old_val]
        if not alts:
            continue
        new_val = rng.choice(alts)
        new_genes[spec.name] = new_val
        changed.append(f"{spec.name}: {old_val}->{new_val}")

    _repair_genome_constraints(new_genes)
    patches = [new_genes["patch_hook"]] if new_genes.get("patch_hook", "none") != "none" else []
    summary = "; ".join(changed) if changed else "no-op"
    return HaloGenome(
        genome_id=genome_id,
        track_id=parent.track_id,
        row_id=parent.row_id,
        point=parent.point,
        genes=new_genes,
        generation=generation,
        parent_ids=[parent.genome_id],
        mutation_op="mutate",
        mutation_summary=summary,
        code_patches=patches,
    )


def crossover_genomes(
    parent_a: HaloGenome,
    parent_b: HaloGenome,
    rng: random.Random,
    genome_id: str,
    generation: int,
) -> HaloGenome:
    """Uniform gene-group crossover between two parent genomes."""
    specs = gene_specs_for_track(parent_a.track_id)
    groups = sorted({s.group for s in specs})
    group_owner = {grp: rng.choice(("a", "b")) for grp in groups}
    new_genes: dict[str, Any] = {}
    from_b: list[str] = []
    for spec in specs:
        src = parent_a if group_owner[spec.group] == "a" else parent_b
        val = src.genes.get(spec.name, spec.default)
        new_genes[spec.name] = val
        if group_owner[spec.group] == "b" and val != parent_a.genes.get(spec.name):
            from_b.append(spec.name)

    _repair_genome_constraints(new_genes)
    patches = [new_genes["patch_hook"]] if new_genes.get("patch_hook", "none") != "none" else []
    summary = (
        f"Crossover ({parent_a.genome_id} x {parent_b.genome_id}); took {', '.join(from_b[:4])}"
        + (f" (+{len(from_b) - 4})" if len(from_b) > 4 else "")
        if from_b
        else f"Crossover ({parent_a.genome_id} x {parent_b.genome_id})"
    )
    return HaloGenome(
        genome_id=genome_id,
        track_id=parent_a.track_id,
        row_id=parent_a.row_id,
        point=parent_a.point,
        genes=new_genes,
        generation=generation,
        parent_ids=[parent_a.genome_id, parent_b.genome_id],
        mutation_op="crossover",
        mutation_summary=summary,
        code_patches=patches,
    )


def diff_genomes(base: HaloGenome, candidate: HaloGenome) -> list[dict[str, Any]]:
    """Return structured per-gene diffs between ``base`` and ``candidate``."""
    diffs: list[dict[str, Any]] = []
    for spec in gene_specs_for_track(candidate.track_id):
        old_val = base.genes.get(spec.name, spec.default)
        new_val = candidate.genes.get(spec.name, spec.default)
        if old_val != new_val:
            diffs.append(
                {
                    "gene": spec.name,
                    "group": spec.group,
                    "baseline": old_val,
                    "candidate": new_val,
                    "description": spec.description,
                }
            )
    return diffs


def is_preparation_row(row_id: str) -> bool:
    """Return True if ``row_id`` is a CPU data-processing or tokenization row."""
    return "tokenization" in row_id or "data-processing" in row_id


def genome_to_config_overrides(genome: HaloGenome) -> dict[str, Any]:
    """Translate a HaloGenome into Halo YAML config overrides valid for ``genome.row_id``."""
    g = genome.genes
    if is_preparation_row(genome.row_id):
        # preparation-fineweb-edu.yaml only accepts PrepareDatasetArguments keys.
        return {}
    overrides: dict[str, Any] = {
        "attn_implementation": g.get("attn_implementation", "sdpa"),
        "use_liger_kernel": bool(g.get("use_liger_kernel", True)),
        "gradient_checkpointing": bool(g.get("gradient_checkpointing", False)),
        "optim": g.get("optim", "adamw_torch_fused"),
        "dataloader_num_workers": int(g.get("dataloader_num_workers", 2)),
        "dataloader_pin_memory": bool(g.get("dataloader_pin_memory", True)),
        "dataloader_persistent_workers": bool(g.get("dataloader_persistent_workers", False)),
    }
    if int(g.get("dataloader_num_workers", 2)) > 0:
        overrides["dataloader_prefetch_factor"] = int(g.get("dataloader_prefetch_factor", 2))
    if g.get("torch_compile", False):
        overrides["torch_compile"] = True
        overrides["torch_compile_mode"] = g.get("torch_compile_mode", "default")
    if "use_grouped_gemm" in g and genome.track_id not in ("opt-hf", "opt-inkling"):
        overrides["use_grouped_gemm"] = bool(g["use_grouped_gemm"])
    if "fp32_experts" in g and genome.track_id not in ("opt-hf", "opt-inkling"):
        overrides["fp32_experts"] = bool(g["fp32_experts"])
    if "ep_lazy_loading" in g and genome.track_id not in ("opt-hf", "opt-inkling"):
        overrides["ep_lazy_loading"] = bool(g["ep_lazy_loading"])
    return overrides


def genome_to_env(genome: HaloGenome) -> dict[str, str]:
    """Translate a HaloGenome into process environment variables for Halo launches."""
    g = genome.genes
    env: dict[str, str] = {
        "CUDA_DEVICE_MAX_CONNECTIONS": str(g.get("cuda_device_max_connections", 1)),
        "NCCL_BUFFSIZE": str(int(g.get("nccl_buffsize_mb", 8)) * 1024 * 1024),
        "TOKENIZERS_PARALLELISM": str(g.get("tokenizers_parallelism", "false")),
        "RAYON_NUM_THREADS": str(g.get("rayon_num_threads", 1)),
        "OMP_NUM_THREADS": str(g.get("omp_num_threads", 1)),
        "HALO_OPT_EVO_GENOME_ID": genome.genome_id,
        "HALO_OPT_EVO_PATCH_HOOK": str(g.get("patch_hook", "none")),
        "HALO_OPT_EVO_FUSED_LINEAR_CE": "1" if g.get("liger_fused_linear_ce") else "0",
        "HALO_OPT_EVO_MOE_PERMUTE_FUSION": "1" if g.get("moe_permute_fusion") else "0",
        "HALO_OPT_EVO_EP_OVERLAP": "1" if g.get("expert_parallel_overlap") else "0",
        "HALO_OPT_EVO_FSDP_PREFETCH": str(g.get("fsdp_prefetch_policy", "backward_pre")),
        "HALO_OPT_EVO_TOK_BATCH_SIZE": str(g.get("tokenization_batch_size", 1000)),
    }
    alloc = str(g.get("cuda_alloc_conf", "expandable_segments:True"))
    if alloc and alloc != "default":
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc
    if g.get("inductor_epilogue_fusion"):
        env["TORCHINDUCTOR_EPILOGUE_FUSION"] = "1"
    if "async_weight_sync_bucket_mb" in g:
        env["HALO_WEIGHT_SYNC_BUCKET_MB"] = str(g["async_weight_sync_bucket_mb"])
    return env


def genome_to_compare_command(
    genome: HaloGenome,
    mode: str = "measure",
    base_commit: str | None = None,
    root_dir: str = "/mnt/halo/reference",
    out_dir: str | None = None,
    repeats: int = 3,
) -> list[str]:
    """Generate the exact `scripts/benchmarks/reference/compare.py` CLI invocation."""
    cmd = ["python3", "scripts/benchmarks/reference/compare.py", mode, genome.row_id]
    if mode == "measure":
        if genome.point and genome.point != "sample":
            cmd += ["--point", genome.point]
        cmd += ["--root", root_dir]
        if out_dir:
            cmd += ["--out", out_dir]
    elif mode == "run":
        if base_commit:
            cmd += ["--base", base_commit]
        cmd += ["--repeats", str(repeats)]
        if genome.point and genome.point != "sample":
            cmd += ["--points", genome.point]
        cmd += ["--root", root_dir]
        if out_dir:
            cmd += ["--out", out_dir]
    else:
        raise ValueError(f"Unsupported compare.py mode: {mode!r}")
    return cmd
