"""Portable Halo Genetic Optimizer & Multi-Model Optimization Dashboard.

Modeled after Auto-research-agent's portable evolutionary optimization loop and
desktop-style dashboard, tailored to Halo's official reference benchmark harness
(`scripts/benchmarks/reference/compare.py`).
"""

from __future__ import annotations

from .genome import (
    ALL_TRACKS,
    CATEGORIES,
    TRACK_SPECS,
    GeneSpec,
    HaloGenome,
    TrackSpec,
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

__all__ = [
    "ALL_TRACKS",
    "CATEGORIES",
    "TRACK_SPECS",
    "GeneSpec",
    "HaloGenome",
    "TrackSpec",
    "baseline_genome",
    "crossover_genomes",
    "diff_genomes",
    "genome_to_compare_command",
    "genome_to_config_overrides",
    "genome_to_env",
    "load_reference_row_matrix",
    "mutate_genome",
    "random_genome",
]
