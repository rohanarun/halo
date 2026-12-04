#!/usr/bin/env python3
"""Portable Halo Genetic Optimizer Engine.

Modeled after Auto-research-agent's portable evolutionary optimization runner:
  - Maintains a population across generations with elitism, tournament selection,
    mutation, and gene-group crossover.
  - Tracks full mutation lineage DAG (parent -> child edges + winning lineage).
  - Computes the 2D Pareto frontier of throughput/speedup vs. peak VRAM.
  - Writes Auto-research-agent-compatible artifacts (`DASHBOARD.json`, `LEADER.json`,
    `SELECTIONS.json`, `RESULT.json`, `generations.jsonl`) without ever mutating
    the user's original checkout.
  - Supports pluggable evaluators:
      * `OfflineSimulatedEvaluator` — deterministic analytical H200 simulator for
        fast offline search prototyping and `--self-test`.
      * `ModalH200Evaluator` — real Modal H200 execution of Halo's
        `scripts/benchmarks/reference/compare.py` via `modal_opt_evo.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

# Support both `python3 -m scripts.opt_evo.evo_engine` and `python3 scripts/opt_evo/evo_engine.py`.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.opt_evo.genome import (  # noqa: E402
    ALL_TRACKS,
    TRACK_SPECS,
    HaloGenome,
    baseline_genome,
    crossover_genomes,
    diff_genomes,
    genome_to_compare_command,
    genome_to_config_overrides,
    genome_to_env,
    load_reference_row_matrix,
    mutate_genome,
    random_genome,
)


@dataclass
class EvalMetrics:
    """Measured (or simulated) benchmark metrics for a candidate genome."""

    valid: bool
    step_time_ms: float
    tokens_per_sec: float
    peak_vram_gb: float
    speedup_x: float
    fitness: float
    step1_loss: float | None = None
    last_loss: float | None = None
    time_to_first_step_s: float | None = None
    wall_seconds: float = 0.0
    gpu_name: str = "NVIDIA H200 141GB (offline-sim)"
    evaluator: str = "offline_sim"
    error: str | None = None
    raw_result: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluatedCandidate:
    """A genome paired with its evaluation metrics and Pareto status."""

    genome: HaloGenome
    metrics: EvalMetrics
    timestamp: float
    is_pareto: bool = False
    compare_cmd: list[str] = field(default_factory=list)
    config_overrides: dict[str, Any] = field(default_factory=dict)
    env_overrides: dict[str, str] = field(default_factory=dict)
    diff_from_baseline: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome": self.genome.to_dict(),
            "metrics": self.metrics.to_dict(),
            "timestamp": self.timestamp,
            "is_pareto": self.is_pareto,
            "compare_cmd": list(self.compare_cmd),
            "config_overrides": dict(self.config_overrides),
            "env_overrides": dict(self.env_overrides),
            "diff_from_baseline": list(self.diff_from_baseline),
        }


class Evaluator(Protocol):
    """Protocol for evaluating a candidate HaloGenome."""

    name: str

    def evaluate(self, genome: HaloGenome, baseline_metrics: EvalMetrics | None) -> EvalMetrics: ...


def compute_fitness(
    speedup_x: float,
    peak_vram_gb: float,
    vram_budget_gb: float,
    vram_weight: float = 0.12,
    valid: bool = True,
) -> float:
    """Scalar fitness combining throughput speedup with a soft VRAM efficiency bonus.

    Higher is better. OOM or invalid candidates receive -1e6.
    """
    if not valid or peak_vram_gb > vram_budget_gb or speedup_x <= 0.0:
        return -1e6
    headroom_frac = max(0.0, (vram_budget_gb - peak_vram_gb) / max(vram_budget_gb, 1.0))
    return round(speedup_x + vram_weight * headroom_frac, 6)


class OfflineSimulatedEvaluator:
    """Deterministic analytical H200 performance model for offline optimization & self-test.

    Produces reproducible step_time_ms, tokens_per_sec, peak_vram_gb, and speedup_x
    from each genome's kernel, fusion, compile, memory, dataloader, parallelism, and
    code-patch genes, with track-specific sensitivity profiles (MoE vs dense, 1-GPU vs EP8).
    """

    name = "offline_sim"

    def __init__(self, vram_weight: float = 0.12) -> None:
        self.vram_weight = vram_weight

    def evaluate(self, genome: HaloGenome, baseline_metrics: EvalMetrics | None) -> EvalMetrics:
        spec = TRACK_SPECS[genome.track_id]
        g = genome.genes
        is_moe = "use_grouped_gemm" in g and genome.track_id != "opt-hf"
        is_multi_gpu = spec.default_gpus > 1

        # Multiplicative speedup factors (>1.0 means faster) and VRAM multipliers (<1.0 means less VRAM)
        spd = 1.0
        vram = 1.0

        # 1. Attention kernel
        attn = g.get("attn_implementation", "sdpa")
        if attn == "flash_attention_3":
            spd *= 1.11 if is_moe else 1.14
            vram *= 0.96
        elif attn == "flash_attention_2":
            spd *= 1.04
            vram *= 0.98

        # 2. Liger + fused linear cross-entropy
        if not g.get("use_liger_kernel", True):
            spd *= 0.87
            vram *= 1.14
        elif g.get("liger_fused_linear_ce", False):
            spd *= 1.06
            vram *= 0.88

        # 3. MoE kernels
        if "use_grouped_gemm" in g:
            if not g.get("use_grouped_gemm", True):
                spd *= 0.72 if is_moe else 0.96
            if g.get("fp32_experts", False):
                spd *= 0.88
                vram *= 1.24
            if g.get("moe_permute_fusion", False):
                spd *= 1.09 if is_moe else 1.01
                vram *= 0.97
            if g.get("expert_parallel_overlap", False) and is_multi_gpu:
                spd *= 1.08
                vram *= 1.02
            if not g.get("ep_lazy_loading", True):
                vram *= 1.06

        # 4. torch.compile + Inductor
        if g.get("torch_compile", False):
            mode = g.get("torch_compile_mode", "default")
            if mode == "max-autotune-no-cudagraphs":
                spd *= 1.10
                vram *= 1.03
            elif mode == "reduce-overhead":
                spd *= 1.07
                vram *= 1.05
            else:
                spd *= 1.05
                vram *= 1.02
            if g.get("inductor_epilogue_fusion", False):
                spd *= 1.035

        # 5. Memory controls
        if g.get("gradient_checkpointing", False):
            spd *= 0.83
            vram *= 0.67
        if g.get("activation_offload", False):
            spd *= 0.89
            vram *= 0.78
        alloc = str(g.get("cuda_alloc_conf", "expandable_segments:True"))
        if "garbage_collection_threshold" in alloc:
            vram *= 0.95
            spd *= 0.995
        elif "max_split_size_mb" in alloc:
            vram *= 0.97
        elif alloc == "default":
            vram *= 1.04

        # 6. Optimizer & CUDA stream tuning
        opt = g.get("optim", "adamw_torch_fused")
        if opt == "adamw_torch":
            spd *= 0.93
        elif opt == "adamw_8bit":
            spd *= 0.97
            vram *= 0.86
        if not g.get("zero_grad_set_to_none", True):
            spd *= 0.985
        max_conn = int(g.get("cuda_device_max_connections", 1))
        if is_multi_gpu and max_conn == 2:
            spd *= 1.02
        elif is_multi_gpu and max_conn == 8:
            spd *= 0.985

        # 7. DataLoader & preparation
        workers = int(g.get("dataloader_num_workers", 2))
        if workers == 0:
            spd *= 0.92
        elif workers == 4:
            spd *= 1.025
        elif workers == 8:
            spd *= 1.015
        if g.get("dataloader_persistent_workers", False) and workers > 0:
            spd *= 1.012
        if int(g.get("dataloader_prefetch_factor", 2)) == 4 and workers > 0:
            spd *= 1.01
        if not g.get("dataloader_pin_memory", True):
            spd *= 0.97

        # 8. Collective & RL sync tuning
        fsdp = g.get("fsdp_prefetch_policy", "backward_pre")
        if fsdp == "forward_and_backward" and is_multi_gpu:
            spd *= 1.03
            vram *= 1.02
        elif fsdp == "none" and is_multi_gpu:
            spd *= 0.95
        nccl_mb = int(g.get("nccl_buffsize_mb", 8))
        if is_multi_gpu and nccl_mb == 16:
            spd *= 1.018
        elif is_multi_gpu and nccl_mb == 32:
            spd *= 1.012
            vram *= 1.01

        # 9. Code-patch candidate hooks (track-aware synergy!)
        patch = str(g.get("patch_hook", "none"))
        patch_effects: dict[str, tuple[float, float]] = {
            "none": (1.0, 1.0),
            "fused_moe_router_topk": (1.075 if is_moe else 1.005, 0.98),
            "async_alltoall_dispatch": (1.085 if (is_moe and is_multi_gpu) else 1.01, 1.01),
            "zero_copy_collator": (1.045, 0.99),
            "chunked_ce_loss": (1.04, 0.91),
            "fused_lora_qkv_proj": (1.09 if genome.track_id == "opt-inkling" else 1.03, 0.97),
            "fast_rust_chat_template": (1.035, 1.0),
            "bucketed_weight_broadcast": (1.06 if genome.track_id in ("opt-gpt-oss", "opt-meta") else 1.015, 0.99),
        }
        p_spd, p_vram = patch_effects.get(patch, (1.0, 1.0))
        spd *= p_spd
        vram *= p_vram

        # Small deterministic micro-perturbation keyed by fingerprint so ties break realistically
        if genome.mutation_op != "baseline":
            h = int(hashlib.sha256(genome.fingerprint().encode("utf-8")).hexdigest()[:8], 16)
            jitter = 1.0 + ((h % 1000) - 500) / 100000.0  # +/-0.5%
            spd *= jitter

        step_time_ms = round(spec.baseline_step_time_ms / max(spd, 0.05), 2)
        tokens_per_sec = round(spec.baseline_tokens_per_sec * spd, 1)
        peak_vram_gb = round(spec.baseline_peak_vram_gb * vram, 2)

        base_step = baseline_metrics.step_time_ms if baseline_metrics else spec.baseline_step_time_ms
        speedup_x = round(base_step / max(step_time_ms, 1e-3), 4)
        valid = peak_vram_gb <= spec.vram_budget_gb
        error = f"OOM: peak_vram_gb={peak_vram_gb:.2f} > budget={spec.vram_budget_gb:.1f}" if not valid else None
        fitness = compute_fitness(speedup_x, peak_vram_gb, spec.vram_budget_gb, self.vram_weight, valid=valid)

        return EvalMetrics(
            valid=valid,
            step_time_ms=step_time_ms,
            tokens_per_sec=tokens_per_sec,
            peak_vram_gb=peak_vram_gb,
            speedup_x=speedup_x,
            fitness=fitness,
            step1_loss=1.8421,
            last_loss=1.6104,
            time_to_first_step_s=round(18.5 + (14.0 if g.get("torch_compile") else 0.0), 2),
            wall_seconds=round(step_time_ms * 25 / 1000.0 + 18.5, 2),
            gpu_name="NVIDIA H200 141GB (offline-sim)",
            evaluator=self.name,
            error=error,
            raw_result={"simulated": True, "speedup_factor": round(spd, 4), "vram_factor": round(vram, 4)},
        )


class ModalH200Evaluator:
    """Real Modal H200 evaluator backed by `scripts/opt_evo/modal_opt_evo.py`."""

    name = "modal_h200"

    def __init__(self, vram_weight: float = 0.12, dry_run: bool = False) -> None:
        self.vram_weight = vram_weight
        self.dry_run = dry_run

    def evaluate(self, genome: HaloGenome, baseline_metrics: EvalMetrics | None) -> EvalMetrics:
        from scripts.opt_evo.modal_opt_evo import evaluate_genome_on_modal  # noqa: E402

        spec = TRACK_SPECS[genome.track_id]
        base_step = baseline_metrics.step_time_ms if baseline_metrics else spec.baseline_step_time_ms
        raw = evaluate_genome_on_modal(
            genome=genome,
            baseline_step_time_ms=base_step,
            dry_run=self.dry_run,
        )
        valid = bool(raw.get("valid", False))
        step_time_ms = float(raw.get("step_time_ms", 0.0))
        tokens_per_sec = float(raw.get("tokens_per_sec", 0.0))
        peak_vram_gb = float(raw.get("peak_vram_gb", 0.0))
        speedup_x = float(raw.get("speedup_x", 0.0))
        fitness = compute_fitness(speedup_x, peak_vram_gb, spec.vram_budget_gb, self.vram_weight, valid=valid)
        return EvalMetrics(
            valid=valid,
            step_time_ms=step_time_ms,
            tokens_per_sec=tokens_per_sec,
            peak_vram_gb=peak_vram_gb,
            speedup_x=speedup_x,
            fitness=fitness,
            step1_loss=raw.get("step1_loss"),
            last_loss=raw.get("last_loss"),
            time_to_first_step_s=raw.get("time_to_first_step_s"),
            wall_seconds=float(raw.get("wall_seconds", 0.0)),
            gpu_name=str(raw.get("gpu_name", "NVIDIA H200")),
            evaluator=self.name,
            error=raw.get("error"),
            raw_result=raw,
        )


def compute_pareto_frontier(candidates: Sequence[EvaluatedCandidate]) -> list[str]:
    """Compute the 2D Pareto frontier: maximize tokens_per_sec, minimize peak_vram_gb.

    Returns the sorted list of genome_ids on the Pareto frontier and sets `c.is_pareto`.
    """
    valid = [c for c in candidates if c.metrics.valid]
    frontier_ids: set[str] = set()
    for a in valid:
        dominated = False
        for b in valid:
            if a.genome.genome_id == b.genome.genome_id:
                continue
            better_or_eq_tps = b.metrics.tokens_per_sec >= a.metrics.tokens_per_sec
            better_or_eq_vram = b.metrics.peak_vram_gb <= a.metrics.peak_vram_gb
            strictly_better = (
                b.metrics.tokens_per_sec > a.metrics.tokens_per_sec
                or b.metrics.peak_vram_gb < a.metrics.peak_vram_gb
            )
            if better_or_eq_tps and better_or_eq_vram and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier_ids.add(a.genome.genome_id)

    for c in candidates:
        c.is_pareto = c.genome.genome_id in frontier_ids
    return sorted(frontier_ids)


def build_lineage_dag(candidates: Sequence[EvaluatedCandidate], leader_id: str) -> dict[str, Any]:
    """Construct the mutation lineage DAG and trace the winning ancestor path."""
    by_id = {c.genome.genome_id: c for c in candidates}
    nodes = [
        {
            "id": c.genome.genome_id,
            "generation": c.genome.generation,
            "mutation_op": c.genome.mutation_op,
            "mutation_summary": c.genome.mutation_summary,
            "speedup_x": c.metrics.speedup_x,
            "step_time_ms": c.metrics.step_time_ms,
            "tokens_per_sec": c.metrics.tokens_per_sec,
            "peak_vram_gb": c.metrics.peak_vram_gb,
            "fitness": c.metrics.fitness,
            "valid": c.metrics.valid,
            "is_pareto": c.is_pareto,
            "is_leader": c.genome.genome_id == leader_id,
        }
        for c in candidates
    ]
    edges: list[dict[str, str]] = []
    for c in candidates:
        for pid in c.genome.parent_ids:
            if pid in by_id:
                edges.append({"source": pid, "target": c.genome.genome_id, "op": c.genome.mutation_op})

    winning_path: list[str] = []
    visited: set[str] = set()
    stack = [leader_id]
    while stack:
        cur = stack.pop()
        if cur in visited or cur not in by_id:
            continue
        visited.add(cur)
        winning_path.append(cur)
        for pid in by_id[cur].genome.parent_ids:
            stack.append(pid)

    return {"nodes": nodes, "edges": edges, "winning_path": winning_path}


@dataclass
class EvoConfig:
    """Hyperparameters for a single-track genetic optimization run."""

    track_id: str = "opt-gemma"
    row_id: str | None = None
    point: str | None = None
    population_size: int = 8
    generations: int = 5
    elitism: int = 2
    tournament_size: int = 3
    crossover_prob: float = 0.35
    mutation_rate: float = 0.22
    seed: int = 42
    vram_weight: float = 0.12
    compare_root: str = "/mnt/halo/reference"


class HaloEvoEngine:
    """Portable genetic optimizer for one Halo optimization track."""

    def __init__(
        self,
        config: EvoConfig,
        evaluator: Evaluator,
        output_dir: Path,
        on_generation: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> None:
        if config.track_id not in TRACK_SPECS:
            raise ValueError(f"Unknown track_id: {config.track_id!r}")
        self.config = config
        self.evaluator = evaluator
        self.output_dir = Path(output_dir)
        self.on_generation = on_generation
        self.rng = random.Random(config.seed)
        self.baseline = baseline_genome(config.track_id, config.row_id, config.point)
        self.baseline_metrics: EvalMetrics | None = None
        self.all_candidates: list[EvaluatedCandidate] = []
        self.seen_fingerprints: set[str] = set()
        self.generation_history: list[dict[str, Any]] = []
        self.selections: list[dict[str, Any]] = []

    def _eval_and_record(self, genome: HaloGenome) -> EvaluatedCandidate:
        metrics = self.evaluator.evaluate(genome, self.baseline_metrics)
        cand = EvaluatedCandidate(
            genome=genome,
            metrics=metrics,
            timestamp=time.time(),
            compare_cmd=genome_to_compare_command(genome, mode="measure", root_dir=self.config.compare_root),
            config_overrides=genome_to_config_overrides(genome),
            env_overrides=genome_to_env(genome),
            diff_from_baseline=diff_genomes(self.baseline, genome),
        )
        self.all_candidates.append(cand)
        self.seen_fingerprints.add(genome.fingerprint())
        return cand

    def _tournament_select(self, pool: Sequence[EvaluatedCandidate]) -> EvaluatedCandidate:
        k = min(self.config.tournament_size, len(pool))
        contenders = self.rng.sample(list(pool), k=k)
        return max(contenders, key=lambda c: c.metrics.fitness)

    def _next_unique_child(
        self,
        pool: Sequence[EvaluatedCandidate],
        generation: int,
        slot: int,
    ) -> HaloGenome:
        genome_id = f"{self.config.track_id}-g{generation:02d}-c{slot:02d}"
        for _ in range(16):
            if len(pool) >= 2 and self.rng.random() < self.config.crossover_prob:
                pa = self._tournament_select(pool).genome
                pb = self._tournament_select(pool).genome
                if pa.genome_id != pb.genome_id:
                    child = crossover_genomes(pa, pb, self.rng, genome_id=genome_id, generation=generation)
                    if self.rng.random() < 0.5:
                        child = mutate_genome(
                            child,
                            self.rng,
                            genome_id=genome_id,
                            generation=generation,
                            mutation_rate=self.config.mutation_rate * 0.75,
                            min_mutations=1,
                            max_mutations=2,
                        )
                        child.parent_ids = [pa.genome_id, pb.genome_id]
                        child.mutation_op = "crossover+mutate"
                else:
                    child = mutate_genome(
                        pa, self.rng, genome_id=genome_id, generation=generation, mutation_rate=self.config.mutation_rate
                    )
            else:
                parent = self._tournament_select(pool).genome
                child = mutate_genome(
                    parent,
                    self.rng,
                    genome_id=genome_id,
                    generation=generation,
                    mutation_rate=self.config.mutation_rate,
                )
            if child.fingerprint() not in self.seen_fingerprints:
                return child
        # Fallback to fresh random exploration if local neighborhood is exhausted
        return random_genome(
            self.config.track_id,
            self.rng,
            genome_id=genome_id,
            generation=generation,
            row_id=self.baseline.row_id,
            point=self.baseline.point,
        )

    def run(self) -> dict[str, Any]:
        """Execute the full genetic optimization loop and persist artifacts."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        gen_log_path = self.output_dir / "generations.jsonl"
        gen_log_path.write_text("")

        # Generation 0: exact baseline + initial exploration population
        base_cand = self._eval_and_record(self.baseline)
        self.baseline_metrics = base_cand.metrics
        population: list[EvaluatedCandidate] = [base_cand]

        for slot in range(1, self.config.population_size):
            if slot <= 2:
                # Seed 2 single-mutation probes off baseline for clean early lineage
                g = mutate_genome(
                    self.baseline,
                    self.rng,
                    genome_id=f"{self.config.track_id}-g00-c{slot:02d}",
                    generation=0,
                    mutation_rate=0.15,
                    min_mutations=1,
                    max_mutations=2,
                )
            else:
                g = random_genome(
                    self.config.track_id,
                    self.rng,
                    genome_id=f"{self.config.track_id}-g00-c{slot:02d}",
                    generation=0,
                    row_id=self.baseline.row_id,
                    point=self.baseline.point,
                )
            population.append(self._eval_and_record(g))

        self._record_generation(0, population, gen_log_path)

        # Generations 1..N
        for gen in range(1, self.config.generations + 1):
            ranked = sorted(population, key=lambda c: c.metrics.fitness, reverse=True)
            elites = ranked[: max(1, min(self.config.elitism, len(ranked)))]
            next_pop = list(elites)
            valid_pool = [c for c in ranked if c.metrics.valid] or ranked

            for slot in range(1, self.config.population_size - len(elites) + 1):
                child = self._next_unique_child(valid_pool, generation=gen, slot=slot)
                next_pop.append(self._eval_and_record(child))

            population = next_pop
            self._record_generation(gen, population, gen_log_path)

        payload = self.build_track_payload()
        self._persist_artifacts(payload)
        return payload

    def _record_generation(
        self,
        gen: int,
        population: Sequence[EvaluatedCandidate],
        gen_log_path: Path,
    ) -> None:
        valid = [c for c in population if c.metrics.valid]
        all_valid = [c for c in self.all_candidates if c.metrics.valid]
        incumbent = max(all_valid, key=lambda c: c.metrics.fitness) if all_valid else self.all_candidates[0]
        gen_best = max(valid, key=lambda c: c.metrics.fitness) if valid else population[0]
        mean_fitness = round(sum(c.metrics.fitness for c in valid) / len(valid), 4) if valid else 0.0
        mean_speedup = round(sum(c.metrics.speedup_x for c in valid) / len(valid), 4) if valid else 0.0

        summary = {
            "generation": gen,
            "population_size": len(population),
            "valid_count": len(valid),
            "gen_best_id": gen_best.genome.genome_id,
            "gen_best_speedup_x": gen_best.metrics.speedup_x,
            "gen_best_fitness": gen_best.metrics.fitness,
            "incumbent_id": incumbent.genome.genome_id,
            "incumbent_speedup_x": incumbent.metrics.speedup_x,
            "incumbent_step_time_ms": incumbent.metrics.step_time_ms,
            "incumbent_tokens_per_sec": incumbent.metrics.tokens_per_sec,
            "incumbent_peak_vram_gb": incumbent.metrics.peak_vram_gb,
            "incumbent_fitness": incumbent.metrics.fitness,
            "mean_fitness": mean_fitness,
            "mean_speedup_x": mean_speedup,
        }
        self.generation_history.append(summary)
        self.selections.append(
            {
                "generation": gen,
                "selected": incumbent.genome.genome_id,
                "speedup_x": incumbent.metrics.speedup_x,
                "fitness": incumbent.metrics.fitness,
                "candidate_ids": [c.genome.genome_id for c in population],
            }
        )
        with gen_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary) + "\n")
        if self.on_generation is not None:
            self.on_generation(gen, summary)

    def build_track_payload(self) -> dict[str, Any]:
        spec = TRACK_SPECS[self.config.track_id]
        pareto_ids = compute_pareto_frontier(self.all_candidates)
        valid = [c for c in self.all_candidates if c.metrics.valid]
        leader = max(valid, key=lambda c: c.metrics.fitness) if valid else self.all_candidates[0]
        baseline_cand = self.all_candidates[0]
        lineage = build_lineage_dag(self.all_candidates, leader.genome.genome_id)

        return {
            "track_id": self.config.track_id,
            "display_name": spec.display_name,
            "model_family": spec.model_family,
            "model_id": spec.model_id,
            "row_id": self.baseline.row_id,
            "point": self.baseline.point,
            "default_gpus": spec.default_gpus,
            "vram_budget_gb": spec.vram_budget_gb,
            "categories": list(spec.categories),
            "notes": spec.notes,
            "evaluator": self.evaluator.name,
            "config": asdict(self.config),
            "baseline": baseline_cand.to_dict(),
            "leader": leader.to_dict(),
            "pareto_ids": pareto_ids,
            "generations": list(self.generation_history),
            "selections": list(self.selections),
            "lineage": lineage,
            "candidates": [c.to_dict() for c in self.all_candidates],
        }

    def _persist_artifacts(self, payload: dict[str, Any]) -> None:
        (self.output_dir / "TRACK_RESULT.json").write_text(json.dumps(payload, indent=2) + "\n")
        (self.output_dir / "LEADER.json").write_text(json.dumps(payload["leader"], indent=2) + "\n")
        (self.output_dir / "SELECTIONS.json").write_text(json.dumps(payload["selections"], indent=2) + "\n")
        result_meta = {
            "status": "COMPLETED",
            "track_id": self.config.track_id,
            "evaluator": self.evaluator.name,
            "evaluations": len(self.all_candidates),
            "leader_id": payload["leader"]["genome"]["genome_id"],
            "best_speedup_x": payload["leader"]["metrics"]["speedup_x"],
            "best_step_time_ms": payload["leader"]["metrics"]["step_time_ms"],
            "best_tokens_per_sec": payload["leader"]["metrics"]["tokens_per_sec"],
            "best_peak_vram_gb": payload["leader"]["metrics"]["peak_vram_gb"],
            "pareto_count": len(payload["pareto_ids"]),
        }
        (self.output_dir / "RESULT.json").write_text(json.dumps(result_meta, indent=2) + "\n")


def run_multi_track_campaign(
    tracks: Sequence[str],
    output_dir: Path,
    generations: int = 5,
    population_size: int = 8,
    seed: int = 42,
    evaluator_kind: str = "offline",
    modal_dry_run: bool = False,
) -> dict[str, Any]:
    """Run genetic optimization across one or more Halo tracks and write unified DASHBOARD.json."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    row_matrix = load_reference_row_matrix()

    evaluator: Evaluator = (
        ModalH200Evaluator(dry_run=modal_dry_run)
        if evaluator_kind == "modal"
        else OfflineSimulatedEvaluator()
    )

    track_payloads: dict[str, Any] = {}
    for idx, track_id in enumerate(tracks):
        cfg = EvoConfig(
            track_id=track_id,
            population_size=population_size,
            generations=generations,
            seed=seed + idx * 101,
        )
        engine = HaloEvoEngine(cfg, evaluator=evaluator, output_dir=output_dir / track_id)
        track_payloads[track_id] = engine.run()

    dashboard_state = {
        "schema_version": "halo-opt-evo/v1",
        "generated_at": time.time(),
        "evaluator": evaluator.name,
        "track_order": list(tracks),
        "reference_matrix": {
            "total_rows": row_matrix["total_rows"],
            "by_track_counts": {k: len(v) for k, v in row_matrix["by_track"].items()},
            "by_category_counts": {k: len(v) for k, v in row_matrix["by_category"].items()},
        },
        "tracks": track_payloads,
    }
    (output_dir / "DASHBOARD.json").write_text(json.dumps(dashboard_state, indent=2) + "\n")
    return dashboard_state


def _self_test() -> int:
    print("[opt_evo] Running evo_engine.py --self-test across all 7 Halo tracks...")
    with tempfile.TemporaryDirectory(prefix="halo_opt_evo_test_") as tmp:
        out = Path(tmp)
        state = run_multi_track_campaign(
            tracks=ALL_TRACKS,
            output_dir=out,
            generations=4,
            population_size=6,
            seed=42,
            evaluator_kind="offline",
        )
        assert (out / "DASHBOARD.json").is_file(), "Missing DASHBOARD.json"
        assert len(state["tracks"]) == len(ALL_TRACKS), f"Expected {len(ALL_TRACKS)} tracks"
        for tid in ALL_TRACKS:
            tp = state["tracks"][tid]
            leader = tp["leader"]
            base = tp["baseline"]
            assert leader["metrics"]["valid"], f"{tid}: leader invalid"
            assert leader["metrics"]["speedup_x"] >= 1.0, f"{tid}: expected speedup >= 1.0x"
            assert len(tp["pareto_ids"]) >= 1, f"{tid}: empty Pareto frontier"
            assert len(tp["lineage"]["nodes"]) == len(tp["candidates"]), f"{tid}: lineage mismatch"
            assert leader["genome"]["genome_id"] in tp["lineage"]["winning_path"], f"{tid}: leader not in winning_path"
            assert (out / tid / "LEADER.json").is_file(), f"{tid}: missing LEADER.json"
            assert (out / tid / "RESULT.json").is_file(), f"{tid}: missing RESULT.json"
            print(
                f"  [PASS] {tid:13s} | row={tp['row_id']:32s} | "
                f"base={base['metrics']['step_time_ms']:7.1f}ms -> best={leader['metrics']['step_time_ms']:7.1f}ms "
                f"({leader['metrics']['speedup_x']:.2f}x) | vram={leader['metrics']['peak_vram_gb']:5.1f}GB | "
                f"pareto={len(tp['pareto_ids'])}"
            )
        # Verify determinism: re-run opt-gemma with same seed and check exact fingerprint & speedup
        out2 = Path(tmp) / "det_check"
        state2 = run_multi_track_campaign(
            tracks=("opt-gemma",),
            output_dir=out2,
            generations=4,
            population_size=6,
            seed=42,
            evaluator_kind="offline",
        )
        assert (
            state["tracks"]["opt-gemma"]["leader"]["metrics"]["speedup_x"]
            == state2["tracks"]["opt-gemma"]["leader"]["metrics"]["speedup_x"]
        ), "Non-deterministic offline simulation!"
        print(f"[opt_evo] Reference matrix loaded: {state['reference_matrix']['total_rows']} Halo rows.")
        print("[opt_evo] evo_engine.py --self-test PASSED.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Portable Halo Genetic Optimizer Engine")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic offline self-test across all tracks")
    parser.add_argument(
        "--tracks",
        default=",".join(ALL_TRACKS),
        help="Comma-separated tracks to optimize (default: all 7 tracks)",
    )
    parser.add_argument("--generations", type=int, default=5, help="Number of evolutionary generations")
    parser.add_argument("--population", type=int, default=8, help="Population size per generation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--evaluator", choices=("offline", "modal"), default="offline", help="Evaluator backend")
    parser.add_argument("--modal-dry-run", action="store_true", help="Validate Modal command without GPU execution")
    parser.add_argument(
        "--out",
        default=str(_REPO_ROOT / "opt_evo_runs" / "latest"),
        help="Output directory for DASHBOARD.json and per-track artifacts",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()

    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    state = run_multi_track_campaign(
        tracks=tracks,
        output_dir=Path(args.out),
        generations=args.generations,
        population_size=args.population,
        seed=args.seed,
        evaluator_kind=args.evaluator,
        modal_dry_run=args.modal_dry_run,
    )
    print(f"[opt_evo] Wrote {Path(args.out) / 'DASHBOARD.json'} ({len(state['tracks'])} tracks).")
    for tid, tp in state["tracks"].items():
        m = tp["leader"]["metrics"]
        print(
            f"  {tid:13s}: best={tp['leader']['genome']['genome_id']} "
            f"speedup={m['speedup_x']:.2f}x step={m['step_time_ms']:.1f}ms "
            f"tps={m['tokens_per_sec']:.0f} vram={m['peak_vram_gb']:.1f}GB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
