# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: `modal`
- Team lead: @rohanarun
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

Replaces per-row Python tokenization and default Arrow packing in Halo's text preparation pipeline (`halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/text_rows.py`, `halo/data/pipeline/coordinated_map.py`) with Arrow-native batched Rust `encode_batch` tokenization (4,096-row batches, direct Arrow column extraction, zero-copy list output), cached worker callable pickling with pinned worker threads (`HALO_DATASET_NUM_PROC=16`), and a fast O(n log n) best-fit-decreasing sequence packer (`_pack_bfd_fast`). This eliminates per-row Python/HuggingFace wrapper overhead and redundant serialization while preserving bit-exact `input_ids` and `seq_lengths` across every output block.

## Result

- Headline (`nemotron-3.5-lightning-data-processing-cpu16`): **3,147.7 -> 5,613.9 rows/s (1.784x)** (3 repeats per side, base `e4048dd7cbbf`).
- Parity: Bit-exact `batch_digests` SHA-256 on both `nemotron-3.5-lightning-data-processing-cpu16` and `nemotron-3.5-lightning-tokenization-cpu16`.

| Reference row | Base | Patched | Speedup | Parity |
|---|---:|---:|---:|---|
| `nemotron-3.5-lightning-data-processing-cpu16` | 3,147.7 rows/s | 5,613.9 rows/s | **1.784x** | Bit-exact SHA-256 |
| `nemotron-3.5-lightning-tokenization-cpu16` | 1.000x | 1.719x | **1.719x** | Bit-exact `batch_digests` |

## Platforms used

| Platform | What ran there | Usage | Why |
|---|---|---|---|
| Modal | Evolutionary optimization harness (`scripts/opt_evo/modal_opt_evo.py`) and isolated CPU-16 / 1x H200 reference-row benchmarks | CPU-16 preparation containers and 1x H200 GPU runs across Round 1 and Round 2 evaluation sweeps | Reproducible, isolated hardware for interleaved base-vs-patched reference measurements |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Hardware: 0 GPUs (`CPU-16`, 16 pinned CPUs), ~1 minute per launch.

## What it builds on

Nothing beyond Halo (`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).

## Limits

Batched Arrow tokenization and fast BFD packing apply to text-mode preparation (`config.mode == "text"`) with fast Rust-backed tokenizers; chat-template and VLM pipelines use the existing row processor. Multi-GPU EP8 training rows were not measured on this branch.

## Acknowledgment

- Rules read and accepted by: @rohanarun, 2026-12-04
