# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: @rohanarun
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

Optimizes Inkling-2-Mini 1x H200 LoRA SFT (`halo/models/families/inkling2.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/kernels/fused_glu.py`, `halo/trainers/sft.py`, `halo/callbacks/efficiency.py`, `halo/trainers/loop/step_guard.py`, `halo/trainers/metrics/token_metrics.py`) by fusing Inkling-2 softcapped SwiGLU into a single Triton kernel (`GluCombine.softcapped_swiglu`), compiling the router sigmoid, attention residual core, and message gate tail with `torch.compile`, optimizing Inkling-2 relative FlexAttention block mask construction, and removing per-step host-GPU sync stalls in `EfficiencyCallback`, `step_guard`, and token metrics. Also includes the CPU-16 Arrow-batched tokenization and fast BFD packing optimizations (`halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/text_rows.py`, `halo/data/pipeline/coordinated_map.py`).

## Result

- Headline (`inkling2-mini-sft-lora-1gpu`): **1531.99 -> 1219.34 ms/step (1.256x)** (3 repeats per side, base `e4048dd7cbbf`).
- Parity: `step1_loss` delta `+0.09%`, `last_loss` delta `-0.06%` on `inkling2-mini-sft-lora-1gpu` (1x H200); bit-exact `batch_digests` on both Inkling-2 CPU-16 rows.

| Reference row | Base | Patched | Speedup | Parity |
|---|---:|---:|---:|---|
| `inkling2-mini-sft-lora-1gpu` (1x H200) | 1531.99 ms/step | 1219.34 ms/step | **1.256x** | `step1_loss +0.09%`, `last_loss -0.06%` |
| `inkling2-small-tokenization-cpu16` | 1.000x | 1.990x | **1.990x** | Bit-exact `batch_digests` |
| `inkling2-small-data-processing-cpu16` | 1.000x | 1.579x | **1.579x** | Bit-exact `batch_digests` |

## Platforms used

| Platform | What ran there | Usage | Why |
|---|---|---|---|
| Modal | Evolutionary optimization harness (`scripts/opt_evo/modal_opt_evo.py`) and isolated CPU-16 / 1x H200 reference-row benchmarks | CPU-16 preparation containers and 1x H200 GPU runs across Round 1 and Round 2 evaluation sweeps | Reproducible, isolated hardware for interleaved base-vs-patched reference measurements |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

Hardware: 1x H200, ~3 minutes per launch.

## What it builds on

Nothing beyond Halo (`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).

## Limits

Measured on 1x H200 at the reference row point (`1024x1`); full 1k-32k multi-batch sweep and 4x GPU `inkling2-small-sft-lora-ep4` were not run on this hardware. First launch in a fresh container incurs one-time `torch.compile` and Triton JIT compilation overhead.

## Acknowledgment

- Rules read and accepted by: @rohanarun, 2026-12-04
