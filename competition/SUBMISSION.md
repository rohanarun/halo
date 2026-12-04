# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `gemma4-26b-a4b-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @rohanarun
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

Replaces per-row Python tokenization and default Arrow packing in Halo's text preparation pipeline (`halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/text_rows.py`, `halo/data/pipeline/coordinated_map.py`) with Arrow-native batched Rust `encode_batch` tokenization (4,096-row batches, direct Arrow column extraction, zero-copy list output), cached worker callable pickling with pinned worker threads (`HALO_DATASET_NUM_PROC=16`), and a fast O(n log n) best-fit-decreasing sequence packer (`_pack_bfd_fast`). This eliminates per-row Python/HuggingFace wrapper overhead and redundant serialization while preserving bit-exact `input_ids` and `seq_lengths` across every output block.

## Result

- Headline (`gemma4-26b-a4b-tokenization-cpu16`): **2.733M -> 6.800M tok/s (2.488x)** (3 repeats per side, base `e4048dd7cbbf`).
- Parity: Bit-exact `batch_digests` SHA-256 (`9613f0d6...`) on both `gemma4-26b-a4b-tokenization-cpu16` and `gemma4-26b-a4b-data-processing-cpu16`.

| Reference row | Base | Patched | Speedup | Parity |
|---|---:|---:|---:|---|
| `gemma4-26b-a4b-tokenization-cpu16` | 2,733,000 text-tokens/s | 6,800,000 text-tokens/s | **2.488x** | Bit-exact SHA-256 (`9613f0d6...`) |
| `gemma4-26b-a4b-data-processing-cpu16` | 2,318.3 rows/s | 5,036.0 rows/s | **2.172x** | Bit-exact `batch_digests` |

## Platforms used

| Platform | What ran there | Usage | Why |
|---|---|---|---|
| Modal | Evolutionary optimization harness (`scripts/opt_evo/modal_opt_evo.py`) and isolated CPU-16 / 1x H200 reference-row benchmarks | CPU-16 preparation containers and 1x H200 GPU runs across Round 1 and Round 2 evaluation sweeps | Reproducible, isolated hardware for interleaved base-vs-patched reference measurements |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Hardware: 0 GPUs (`CPU-16`, 16 pinned CPUs), ~1 minute per launch.

## What it builds on

Nothing beyond Halo (`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).

## Limits

Batched Arrow tokenization applies to text-mode preparation (`config.mode == "text"`) with fast Rust-backed tokenizers; slow Python tokenizers and chat-template / VLM pipelines fall back to the existing row processor unchanged. Multi-GPU EP8 SFT step-time rows were not measured on this branch.

## Acknowledgment

- Rules read and accepted by: @rohanarun, 2026-12-04
