# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `qwen3-4b-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @rohanarun
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

Replaces per-row Python tokenization and default Arrow packing in Halo's text preparation pipeline (`halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/text_rows.py`, `halo/data/pipeline/coordinated_map.py`) with Arrow-native batched Rust `encode_batch` tokenization (4,096-row batches, direct Arrow extraction), cached worker callable pickling with pinned worker threads, and a fast best-fit-decreasing packer (`_pack_bfd_fast`), producing bit-exact `input_ids` and `seq_lengths`. Also removes per-step host-GPU synchronization stalls in `halo/callbacks/efficiency.py`, `halo/trainers/loop/step_guard.py`, `halo/trainers/metrics/token_metrics.py`, and `halo/trainers/sft.py`, improving Qwen3-4B 1x H200 SFT and LoRA SFT step time.

## Result

- Headline (`qwen3-4b-tokenization-cpu16`): **3.022M -> 5.923M tok/s (1.960x)** (3 repeats per side, base `e4048dd7cbbf`).
- Parity: Bit-exact `batch_digests` SHA-256 on `qwen3-4b-tokenization-cpu16` and `qwen3-4b-data-processing-cpu16`; loss parity verified on `qwen3-4b-sft-1gpu` and `qwen3-4b-sft-lora-1gpu` (1x H200).

| Reference row | Base | Patched | Speedup | Parity |
|---|---:|---:|---:|---|
| `qwen3-4b-tokenization-cpu16` | 3,022,000 text-tokens/s | 5,923,000 text-tokens/s | **1.960x** | Bit-exact SHA-256 |
| `qwen3-4b-data-processing-cpu16` | 1.000x | 1.618x | **1.618x** | Bit-exact `batch_digests` |
| `qwen3-4b-sft-1gpu` (1x H200) | 446.99 ms/step | 438.10 ms/step | **1.020x** | Loss parity |
| `qwen3-4b-sft-lora-1gpu` (1x H200) | 613.17 ms/step | 603.67 ms/step | **1.016x** | Loss parity |

## Platforms used

| Platform | What ran there | Usage | Why |
|---|---|---|---|
| Modal | Evolutionary optimization harness (`scripts/opt_evo/modal_opt_evo.py`) and isolated CPU-16 / 1x H200 reference-row benchmarks | CPU-16 preparation containers and 1x H200 GPU runs across Round 1 and Round 2 evaluation sweeps | Reproducible, isolated hardware for interleaved base-vs-patched reference measurements |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Hardware: 0 GPUs (`CPU-16`, 16 pinned CPUs), ~1 minute per launch.

## What it builds on

Nothing beyond Halo (`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).

## Limits

Batched Arrow tokenization applies to text-mode preparation (`config.mode == "text"`) with fast Rust-backed tokenizers; chat-template and VLM pipelines use the existing row processor. On 1x H200 dense Qwen3-4B SFT, removing host-GPU syncs yields a modest 1.016x-1.020x step-time gain because the workload is already compute-bound.

## Acknowledgment

- Rules read and accepted by: @rohanarun, 2026-12-04
