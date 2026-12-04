"""Clean, reversible code-level patch genes for Halo Genetic Optimization.

Each patch modifies specific files inside `halo/` directly (zero YAML config hacks)
so winning patches can be evolved on Modal H200 / CPU-16 and then applied cleanly
to the `opt-halo-evo` branch for `compare.py run` out of the box.
"""

from __future__ import annotations

import difflib
import py_compile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class CodePatchSpec:
    """Declarative specification for one reversible Halo code-level optimization patch."""

    patch_id: str
    title: str
    tracks: tuple[str, ...]
    target_files: tuple[str, ...]
    description: str
    category: str  # kernel | fusion | compile | sync | tokenization


CODE_PATCH_SPECS: dict[str, CodePatchSpec] = {
    "qwen3_native_rmsnorm": CodePatchSpec(
        patch_id="qwen3_native_rmsnorm",
        title="Qwen3 Native F.rms_norm Spec",
        tracks=("opt-hf",),
        target_files=("halo/model_loading/liger/family_specs.py",),
        description=(
            "Register Qwen3 in LIGER_FAMILY_SPECS with rms_norm_kernel='native' so "
            "Qwen3RMSNorm uses PyTorch's fused F.rms_norm instead of launch-bound Triton LigerRMSNorm."
        ),
        category="kernel",
    ),
    "qwen3_flce": CodePatchSpec(
        patch_id="qwen3_flce",
        title="Qwen3 Liger Fused Linear-CE Default",
        tracks=("opt-hf",),
        target_files=("halo/model_loading/liger/family_specs.py",),
        description=(
            "Enable flce_default=True on Qwen3 LigerFamilySpec so Liger Fused Linear Cross-Entropy "
            "avoids materializing full [B, S, 151936] logits (~5 GB VRAM + bandwidth)."
        ),
        category="fusion",
    ),
    "sft_masked_metrics": CodePatchSpec(
        patch_id="sft_masked_metrics",
        title="SFT Unmasked-Only Logit Metrics",
        tracks=("opt-hf", "opt-inkling"),
        target_files=("halo/trainers/sft.py",),
        description=(
            "Slice shift_logits[mask] before argmax and 2-pass fp32 entropy_from_logits in "
            "_record_loss_metrics so masked prompt tokens are never scored."
        ),
        category="fusion",
    ),
    "efficiency_defer_log_sync": CodePatchSpec(
        patch_id="efficiency_defer_log_sync",
        title="Defer Efficiency on_log CUDA Sync",
        tracks=("opt-hf", "opt-inkling"),
        target_files=("halo/callbacks/efficiency.py",),
        description=(
            "Keep the just-finished step's CUDA event in flight during on_log (logging_steps=1) "
            "instead of draining the GPU stream every step; measured_step_times still drains all steps."
        ),
        category="sync",
    ),
    "inkling2_native_rmsnorm": CodePatchSpec(
        patch_id="inkling2_native_rmsnorm",
        title="Inkling2 Default Native F.rms_norm",
        tracks=("opt-inkling",),
        target_files=("halo/models/families/inkling2.py",),
        description=(
            "Patch Inkling2RMSNorm and Inkling2LoopRMSNorm inside apply_inkling2_patches() to use "
            "PyTorch's fused F.rms_norm in Gemma fp32 mode even when use_liger_kernel is off."
        ),
        category="kernel",
    ),
    "inkling2_compiled_loop_ops": CodePatchSpec(
        patch_id="inkling2_compiled_loop_ops",
        title="torch.compile Inkling2 Loop Ops",
        tracks=("opt-inkling",),
        target_files=("halo/models/families/inkling2.py",),
        description=(
            "Fuse Inkling-2-Mini's hot per-pass fp32 router, block/message attention residuals, "
            "and message gate tail via @torch.compile(dynamic=True) pure-tensor helpers."
        ),
        category="compile",
    ),
    "inkling2_flex_fastpath": CodePatchSpec(
        patch_id="inkling2_flex_fastpath",
        title="Inkling2 FlexAttention Fast-Path & Compiled Sink",
        tracks=("opt-inkling",),
        target_files=("halo/models/attention/inkling2_relative_flex.py",),
        description=(
            "Skip redundant contiguous copies and B=1 torch.cat/slice in inkling2_relative_flex_attention, "
            "and fuse the fp32 sink-share + dtype cast + transpose epilogue with @torch.compile."
        ),
        category="compile",
    ),
    "fast_batched_text_tokenization": CodePatchSpec(
        patch_id="fast_batched_text_tokenization",
        title="Batched encode_batch_fast + Inline Filter",
        tracks=("opt-gemma", "opt-mistral", "opt-gpt-oss", "opt-nemotron"),
        target_files=(
            "halo/data/pipeline/text_rows.py",
            "halo/data/preprocessed/tokenization.py",
        ),
        description=(
            "Run mode=='text' tokenization with batched=True, Rust encode_batch_fast, inline empty-row "
            "filtering (eliminating the second full-dataset filter pass), and omit attention_mask when packing."
        ),
        category="tokenization",
    ),
    "pin_worker_tokenizer_threads": CodePatchSpec(
        patch_id="pin_worker_tokenizer_threads",
        title="Pin Rayon/OMP Threads=1 in Multi-Worker Map",
        tracks=("opt-gemma", "opt-mistral", "opt-gpt-oss", "opt-nemotron"),
        target_files=("halo/data/preprocessed/tokenization.py",),
        description=(
            "Pin TOKENIZERS_PARALLELISM=false, RAYON_NUM_THREADS=1, OMP_NUM_THREADS=1 during "
            "multi-worker coordinated_map in tokenize_dataset to eliminate 16x16 thread thrashing."
        ),
        category="tokenization",
    ),
    "qwen3_compile_decoder_layers": CodePatchSpec(
        patch_id="qwen3_compile_decoder_layers",
        title="Per-Layer torch.compile for Dense Qwen3",
        tracks=("opt-hf",),
        target_files=("halo/trainers/parallelism/mode_setup.py",),
        description=(
            "Compile each Qwen3DecoderLayer via layer.compile(dynamic=True) for single-GPU dense Qwen3 SFT "
            "so all 36 layers share one Inductor Triton graph without blocking FLCE in the LM head."
        ),
        category="compile",
    ),
    "qwen3_compile_full_model": CodePatchSpec(
        patch_id="qwen3_compile_full_model",
        title="Full-Model torch.compile for Dense Qwen3",
        tracks=("opt-hf",),
        target_files=("halo/trainers/parallelism/mode_setup.py",),
        description=(
            "Apply torch.compile(self.model, mode='default') automatically for single-GPU dense Qwen3 SFT "
            "when gradient checkpointing is off."
        ),
        category="compile",
    ),
    "token_metrics_defer_sync": CodePatchSpec(
        patch_id="token_metrics_defer_sync",
        title="Non-Blocking Async Attention Work Readout",
        tracks=("opt-hf", "opt-inkling"),
        target_files=("halo/trainers/metrics/token_metrics.py",),
        description=(
            "Replace per-step synchronous accum.tolist() in drain_step_work with a 1-step deferred "
            "non-blocking H2D/D2H copy so the GPU stream never stalls at step end."
        ),
        category="sync",
    ),
}

TRACK_CODE_PATCHES: dict[str, tuple[str, ...]] = {
    "opt-hf": (
        "qwen3_compile_decoder_layers",
        "qwen3_compile_full_model",
        "efficiency_defer_log_sync",
        "token_metrics_defer_sync",
        "sft_masked_metrics",
    ),
    "opt-inkling": (
        "inkling2_native_rmsnorm",
        "sft_masked_metrics",
        "inkling2_compiled_loop_ops",
        "inkling2_flex_fastpath",
        "efficiency_defer_log_sync",
    ),
    "opt-gemma": (
        "fast_batched_text_tokenization",
        "pin_worker_tokenizer_threads",
    ),
    "opt-mistral": (
        "fast_batched_text_tokenization",
        "pin_worker_tokenizer_threads",
    ),
    "opt-gpt-oss": (
        "fast_batched_text_tokenization",
        "pin_worker_tokenizer_threads",
    ),
    "opt-nemotron": (
        "fast_batched_text_tokenization",
        "pin_worker_tokenizer_threads",
    ),
}


def _replace_once(text: str, old: str, new: str, *, label: str) -> str:
    if old not in text:
        raise ValueError(f"Patch {label!r} target snippet not found.")
    if text.count(old) != 1:
        raise ValueError(f"Patch {label!r} target snippet matched {text.count(old)} times (expected 1).")
    return text.replace(old, new, 1)


def _apply_qwen3_family_spec(repo_root: Path, *, native_rmsnorm: bool, flce: bool) -> list[str]:
    rel = "halo/model_loading/liger/family_specs.py"
    path = repo_root / rel
    src = path.read_text(encoding="utf-8")

    anchor = (
        "    # Qwen3 MoE: upstream owns every role but the norms, which take torch's fused kernel in the llama mode\n"
        "    # (a launch-bound kernel at these shapes, cheaper per call than LigerRMSNorm).\n"
        "    LigerFamilySpec(\n"
        '        model_types=("qwen3_moe",),'
    )
    lines = [
        "    # Qwen3 dense: opt-halo-evo code-level Liger spec (native F.rms_norm and/or FLCE).",
        "    LigerFamilySpec(",
        '        model_types=("qwen3",),',
        '        modeling_module="transformers.models.qwen3.modeling_qwen3",',
    ]
    if native_rmsnorm:
        lines.extend(
            [
                '        rms_norm=("Qwen3RMSNorm",),',
                '        rms_norm_kernel="native",',
            ]
        )
    lines.append("        delegates_to_upstream=True,")
    if native_rmsnorm:
        lines.append('        upstream_off=("rms_norm",),')
    if flce:
        lines.append("        flce_default=True,")
    lines.append("    ),")
    insertion = "\n".join(lines) + "\n"

    updated = _replace_once(src, anchor, insertion + anchor, label="qwen3_family_spec")
    path.write_text(updated, encoding="utf-8")
    return [rel]


def _apply_sft_masked_metrics(repo_root: Path) -> list[str]:
    rel = "halo/trainers/sft.py"
    path = repo_root / rel
    src = path.read_text(encoding="utf-8")

    old = (
        "        mask = shift_labels != LABEL_IGNORE_INDEX\n"
        "        tokens = mask.sum()\n"
        '        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)\n'
        '        metrics.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)'
    )
    new = (
        "        mask = shift_labels != LABEL_IGNORE_INDEX\n"
        "        tokens = mask.sum()\n"
        "        valid_logits = shift_logits[mask]\n"
        "        if valid_logits.shape[0] > 0:\n"
        "            valid_labels = shift_labels[mask]\n"
        "            correct = (valid_logits.argmax(dim=-1) == valid_labels).sum()\n"
        "            ent_sum = entropy_from_logits(valid_logits.unsqueeze(0)).sum()\n"
        "        else:\n"
        "            correct = tokens.new_zeros(())\n"
        "            ent_sum = shift_logits.new_zeros((), dtype=torch.float32)\n"
        '        metrics.fraction("mean_token_accuracy", correct, tokens)\n'
        '        metrics.fraction("entropy", ent_sum, tokens)'
    )
    updated = _replace_once(src, old, new, label="sft_masked_metrics")
    path.write_text(updated, encoding="utf-8")
    return [rel]


def _apply_efficiency_defer_log_sync(repo_root: Path) -> list[str]:
    rel = "halo/callbacks/efficiency.py"
    path = repo_root / rel
    src = path.read_text(encoding="utf-8")

    old = (
        "    def on_log(self, args, state, control, logs, **kwargs):\n"
        "        if self._is_warmup_step(state):\n"
        "            return\n"
        "        self._record_pending_steps()"
    )
    new = (
        "    def on_log(self, args, state, control, logs, **kwargs):\n"
        "        if self._is_warmup_step(state):\n"
        "            return\n"
        "        # Leave the just-finished step's CUDA event in flight so logging_steps=1 does not stall the GPU.\n"
        "        if len(self._pending_steps) > 1:\n"
        "            latest = self._pending_steps.pop()\n"
        "            self._record_pending_steps()\n"
        "            self._pending_steps.append(latest)"
    )
    updated = _replace_once(src, old, new, label="efficiency_defer_log_sync")
    path.write_text(updated, encoding="utf-8")
    return [rel]


def _apply_inkling2_patches_code(
    repo_root: Path,
    *,
    native_rmsnorm: bool,
    compiled_loop_ops: bool,
) -> list[str]:
    rel = "halo/models/families/inkling2.py"
    path = repo_root / rel
    src = path.read_text(encoding="utf-8")

    if compiled_loop_ops:
        old_router = (
            "def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
            '    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains\n'
            '    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""\n'
            "    flat = hidden_states.float().reshape(-1, self.hidden_dim)\n"
            "    logits = F.linear(flat, self.weight.float())\n"
            "    scores = self.score_fn(logits)\n"
            "    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices\n"
            "    weights = scores.gather(1, indices)\n"
            "    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)\n"
            "    return logits, weights * self.routed_scaling_factor, indices\n"
            "\n"
            "\n"
            "def _block_attention_residual_forward(self, block_states, partial_block_states):\n"
            '    """Each position\'s queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the\n'
            "    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak\n"
            '    at Inkling-2-Small\'s width; upstream\'s attention interface runs the eager attention for this family, the same two\n'
            '    matmuls."""\n'
            "    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()\n"
            "    stacked_states = self.norm(stacked_states)\n"
            "    hidden_size = stacked_states.shape[-1]\n"
            "    queries = self.query.float().view(-1, hidden_size)\n"
            "    # [..., blocks, queries], normalized over the blocks\n"
            "    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)\n"
            "    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)\n"
            "\n"
            "\n"
            "def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:\n"
            '    """``linear`` through its own call, which FSDP2\'s unshard hooks and a PEFT adapter wrap, on input at its weight\'s\n'
            "    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32\n"
            '    input would not meet."""\n'
            "    return linear(inputs.to(linear.weight.dtype)).float()\n"
            "\n"
            "\n"
            "def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:\n"
            '    """Inkling-2-Mini\'s ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32\n'
            '    inputs against the weights it pins to fp32, which the run dtype casts."""\n'
            "    hidden_states, message = hidden_states.float(), message.float()\n"
            "    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)\n"
            "    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()\n"
            "    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))\n"
            "    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))\n"
            "    return (1 - forget_gate) * hidden_states + message_gate * message\n"
            "\n"
            "\n"
            "def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):\n"
            '    """Inkling-2-Mini\'s messages: a looped layer\'s four queries (query, key, value, MLP) attend over the previous\n'
            "    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,\n"
            '    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""\n'
            "    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()\n"
            "    stacked_states = self.norm(stacked_states)\n"
            "    hidden_size = stacked_states.shape[-1]\n"
            "    queries = self.query[loop_layer_idx].float()\n"
            "    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]\n"
            "    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)\n"
            "    return weights.transpose(-1, -2) @ stacked_states"
        )
        new_router = (
            "@torch.compile(dynamic=True)\n"
            "def _compiled_router_sigmoid(\n"
            "    hidden_states: torch.Tensor,\n"
            "    weight: torch.Tensor,\n"
            "    bias: torch.Tensor,\n"
            "    top_k: int,\n"
            "    routed_scaling_factor: float,\n"
            ") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
            "    flat = hidden_states.float().reshape(-1, weight.shape[1])\n"
            "    logits = F.linear(flat, weight.float())\n"
            "    scores = torch.sigmoid(logits)\n"
            "    indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices\n"
            "    weights = scores.gather(1, indices)\n"
            "    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)\n"
            "    return logits, weights * routed_scaling_factor, indices\n"
            "\n"
            "\n"
            "@torch.compile(dynamic=True)\n"
            "def _compiled_attn_residual_core(\n"
            "    block_states: torch.Tensor,\n"
            "    partial_block_states: torch.Tensor,\n"
            "    norm_weight: torch.Tensor | None,\n"
            "    norm_eps: float,\n"
            "    queries: torch.Tensor,\n"
            ") -> torch.Tensor:\n"
            "    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()\n"
            "    hidden_size = stacked_states.shape[-1]\n"
            "    stacked_states = F.rms_norm(\n"
            "        stacked_states,\n"
            "        (hidden_size,),\n"
            "        norm_weight.float() if norm_weight is not None else None,\n"
            "        norm_eps,\n"
            "    )\n"
            "    weights = (stacked_states @ queries.float().T * (hidden_size**-0.5)).softmax(dim=-2)\n"
            "    return weights.transpose(-1, -2) @ stacked_states\n"
            "\n"
            "\n"
            "@torch.compile(dynamic=True)\n"
            "def _compiled_message_gate_tail(\n"
            "    hidden_states: torch.Tensor,\n"
            "    message: torch.Tensor,\n"
            "    forget_pre: torch.Tensor,\n"
            "    message_pre: torch.Tensor,\n"
            ") -> torch.Tensor:\n"
            "    return (1.0 - torch.tanh(forget_pre)) * hidden_states + torch.tanh(message_pre) * message\n"
            "\n"
            "\n"
            "def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
            '    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains\n'
            '    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""\n'
            "    if self.score_fn is torch.sigmoid:\n"
            "        return _compiled_router_sigmoid(\n"
            "            hidden_states, self.weight, self.e_score_correction_bias, self.top_k, self.routed_scaling_factor\n"
            "        )\n"
            "    flat = hidden_states.float().reshape(-1, self.hidden_dim)\n"
            "    logits = F.linear(flat, self.weight.float())\n"
            "    scores = self.score_fn(logits)\n"
            "    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices\n"
            "    weights = scores.gather(1, indices)\n"
            "    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)\n"
            "    return logits, weights * self.routed_scaling_factor, indices\n"
            "\n"
            "\n"
            "def _block_attention_residual_forward(self, block_states, partial_block_states):\n"
            '    """Each position\'s queries attend over its block states, fused via torch.compile."""\n'
            "    hidden_size = partial_block_states.shape[-1]\n"
            "    norm_w = getattr(self.norm, 'weight', None)\n"
            "    norm_eps = float(getattr(self.norm, 'variance_epsilon', getattr(self.norm, 'eps', 1e-6)))\n"
            "    out = _compiled_attn_residual_core(\n"
            "        block_states, partial_block_states, norm_w, norm_eps, self.query.view(-1, hidden_size)\n"
            "    )\n"
            "    return out.unbind(-2)\n"
            "\n"
            "\n"
            "def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:\n"
            '    """``linear`` through its own call, which FSDP2\'s unshard hooks and a PEFT adapter wrap, on input at its weight\'s\n'
            "    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32\n"
            '    input would not meet."""\n'
            "    return linear(inputs.to(linear.weight.dtype)).float()\n"
            "\n"
            "\n"
            "def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:\n"
            '    """Inkling-2-Mini\'s ``(1 - forget) * hidden + gain * message`` with compiled epilogue."""\n'
            "    hidden_states, message = hidden_states.float(), message.float()\n"
            "    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)\n"
            "    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()\n"
            "    forget_pre = _gate_projection(self.forget_gate_proj, gate_hidden_states)\n"
            "    message_pre = _gate_projection(self.message_gate_proj, gate_hidden_states)\n"
            "    return _compiled_message_gate_tail(hidden_states, message, forget_pre, message_pre)\n"
            "\n"
            "\n"
            "def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):\n"
            '    """Inkling-2-Mini\'s messages: fused via torch.compile."""\n'
            "    norm_w = getattr(self.norm, 'weight', None)\n"
            "    norm_eps = float(getattr(self.norm, 'variance_epsilon', getattr(self.norm, 'eps', 1e-6)))\n"
            "    return _compiled_attn_residual_core(\n"
            "        block_states, partial_block_states, norm_w, norm_eps, self.query[loop_layer_idx]\n"
            "    )"
        )
        src = _replace_once(src, old_router, new_router, label="inkling2_compiled_loop_ops")

    if native_rmsnorm:
        anchor = "def apply_inkling2_patches() -> None:"
        helper = (
            "def _native_gemma_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
            "    weight = getattr(self, 'weight', None)\n"
            "    eps = float(getattr(self, 'variance_epsilon', getattr(self, 'eps', 1e-6)))\n"
            "    out = F.rms_norm(\n"
            "        hidden_states.float(),\n"
            "        (hidden_states.shape[-1],),\n"
            "        weight.float() if weight is not None else None,\n"
            "        eps,\n"
            "    )\n"
            "    return out.to(hidden_states.dtype)\n"
            "\n"
            "\n"
        )
        src = _replace_once(src, anchor, helper + anchor, label="inkling2_native_rmsnorm_helper")
        tail = (
            '    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):\n'
            '        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)'
        )
        new_tail = (
            tail
            + "\n"
            + "    for mod, cls_name in (\n"
            + '        (inkling2_modeling, "Inkling2RMSNorm"),\n'
            + '        (inkling2_modeling, "Inkling2UnweightedRMSNorm"),\n'
            + '        (inkling2_loop_modeling, "Inkling2LoopRMSNorm"),\n'
            + '        (inkling2_loop_modeling, "Inkling2LoopUnweightedRMSNorm"),\n'
            + "    ):\n"
            + "        norm_cls = getattr(mod, cls_name, None)\n"
            + "        if norm_cls is not None and norm_cls.forward is not _native_gemma_rmsnorm_forward:\n"
            + "            patch_layer_forward(norm_cls, _native_gemma_rmsnorm_forward)"
        )
        src = _replace_once(src, tail, new_tail, label="inkling2_native_rmsnorm_apply")

    path.write_text(src, encoding="utf-8")
    return [rel]


def _apply_inkling2_flex_fastpath(repo_root: Path) -> list[str]:
    rel = "halo/models/attention/inkling2_relative_flex.py"
    path = repo_root / rel
    src = path.read_text(encoding="utf-8")

    old = (
        "    else:\n"
        "        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.\n"
        "        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()\n"
        "    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))\n"
        "    if records_grad:\n"
        "        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.\n"
        "        query, key, value, position_bias = (\n"
        "            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)\n"
        "        )\n"
        "    outputs, normalizers = [], []\n"
        "    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):\n"
        "        for row, block_mask in enumerate(block_masks):\n"
        "            out, aux = _compiled_flex(\n"
        "                query[row : row + 1],\n"
        "                key[row : row + 1],\n"
        "                value[row : row + 1],\n"
        "                score_mod=_relative_score_mod(position_bias[row : row + 1]),\n"
        "                block_mask=block_mask,\n"
        "                scale=scaling,\n"
        "                enable_gqa=key.shape[1] != query.shape[1],\n"
        "                return_aux=AuxRequest(lse=True),\n"
        "                kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,\n"
        "            )\n"
        "            outputs.append(out)\n"
        "            normalizers.append(aux.lse)\n"
        "    out = torch.cat(outputs)[:, :, :length]\n"
        "    lse = torch.cat(normalizers)[:, :, :length]\n"
        "    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.\n"
        "    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())\n"
        "    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)\n"
        "    return out.transpose(1, 2).contiguous(), None"
    )
    new = (
        "    else:\n"
        "        # The compiled graph guards on strides; skip copy when already contiguous.\n"
        "        if not query.is_contiguous():\n"
        "            query = query.contiguous()\n"
        "        if not key.is_contiguous():\n"
        "            key = key.contiguous()\n"
        "        if not value.is_contiguous():\n"
        "            value = value.contiguous()\n"
        "    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))\n"
        "    if records_grad:\n"
        "        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.\n"
        "        query, key, value, position_bias = (\n"
        "            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)\n"
        "        )\n"
        "    outputs, normalizers = [], []\n"
        "    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):\n"
        "        for row, block_mask in enumerate(block_masks):\n"
        "            out, aux = _compiled_flex(\n"
        "                query[row : row + 1],\n"
        "                key[row : row + 1],\n"
        "                value[row : row + 1],\n"
        "                score_mod=_relative_score_mod(position_bias[row : row + 1]),\n"
        "                block_mask=block_mask,\n"
        "                scale=scaling,\n"
        "                enable_gqa=key.shape[1] != query.shape[1],\n"
        "                return_aux=AuxRequest(lse=True),\n"
        "                kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,\n"
        "            )\n"
        "            outputs.append(out)\n"
        "            normalizers.append(aux.lse)\n"
        "    if len(outputs) == 1:\n"
        "        out = outputs[0] if not padding else outputs[0][:, :, :length]\n"
        "        lse = normalizers[0] if not padding else normalizers[0][:, :, :length]\n"
        "    else:\n"
        "        out = torch.cat(outputs)[:, :, :length]\n"
        "        lse = torch.cat(normalizers)[:, :, :length]\n"
        "    return _compiled_sink_epilogue(out, lse, sinks), None"
    )
    anchor = "def register_inkling2_relative_flex() -> str:"
    helper = (
        "@torch.compile(dynamic=True)\n"
        "def _compiled_sink_epilogue(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:\n"
        "    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())\n"
        "    scaled = (out.float() * sink_share.unsqueeze(-1)).to(out.dtype)\n"
        "    return scaled.transpose(1, 2).contiguous()\n"
        "\n"
        "\n"
    )
    src = _replace_once(src, old, new, label="inkling2_flex_fastpath_body")
    src = _replace_once(src, anchor, helper + anchor, label="inkling2_flex_fastpath_helper")
    path.write_text(src, encoding="utf-8")
    return [rel]


def _apply_tokenization_patches(
    repo_root: Path,
    *,
    batched_text: bool,
    pin_threads: bool,
    batch_size: int = 2048,
) -> list[str]:
    modified: list[str] = []
    if batched_text:
        rel_tr = "halo/data/pipeline/text_rows.py"
        path_tr = repo_root / rel_tr
        src_tr = path_tr.read_text(encoding="utf-8")
        addition = (
            "\n\n"
            "def build_text_batch_processor(\n"
            "    tokenizer: PreTrainedTokenizer,\n"
            "    max_length: int,\n"
            '    text_field: str = "text",\n'
            "    append_eos: bool = True,\n"
            "    truncate: bool = True,\n"
            "    include_attention_mask: bool = True,\n"
            ") -> Callable[[dict[str, list[Any]]], dict[str, list[Any]]]:\n"
            '    """Batched raw-text tokenizer: uses Rust encode_batch_fast when available, drops empty/non-str rows\n'
            '    inline (skipping a second full-dataset filter pass), and omits attention_mask when packing."""\n'
            "    eos_id = tokenizer.eos_token_id\n"
            "    add_eos = append_eos and eos_id is not None\n"
            "    cap = (max_length - 1 if add_eos else max_length) if truncate else None\n"
            '    backend = getattr(tokenizer, "backend_tokenizer", None)\n'
            '    use_fast_backend = backend is not None and hasattr(backend, "encode_batch_fast")\n'
            "\n"
            "    def process_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:\n"
            "        texts = batch.get(text_field, ())\n"
            "        valid_texts = [t for t in texts if isinstance(t, str) and t]\n"
            "        if not valid_texts:\n"
            '            return {"input_ids": [], "attention_mask": []} if include_attention_mask else {"input_ids": []}\n'
            "        if use_fast_backend:\n"
            "            encodings = backend.encode_batch_fast(valid_texts, add_special_tokens=False)\n"
            "            all_ids = [enc.ids for enc in encodings]\n"
            "        else:\n"
            "            all_ids = tokenizer(\n"
            "                valid_texts,\n"
            "                add_special_tokens=False,\n"
            "                truncation=False,\n"
            "                return_attention_mask=False,\n"
            '            )["input_ids"]\n'
            "        if cap is not None or add_eos:\n"
            "            for i, ids in enumerate(all_ids):\n"
            "                if cap is not None and len(ids) > cap:\n"
            "                    ids = ids[:cap]\n"
            "                if add_eos:\n"
            "                    ids.append(eos_id)\n"
            "                all_ids[i] = ids\n"
            "        if include_attention_mask:\n"
            '            return {"input_ids": all_ids, "attention_mask": [[1] * len(ids) for ids in all_ids]}\n'
            '        return {"input_ids": all_ids}\n'
            "\n"
            "    return process_batch\n"
        )
        path_tr.write_text(src_tr.rstrip() + addition, encoding="utf-8")
        modified.append(rel_tr)

    rel_tok = "halo/data/preprocessed/tokenization.py"
    path_tok = repo_root / rel_tok
    src_tok = path_tok.read_text(encoding="utf-8")

    if batched_text:
        src_tok = _replace_once(
            src_tok,
            "from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor, text_render_kwargs",
            "from halo.data.pipeline.text_rows import (\n"
            "    build_chat_row_processor,\n"
            "    build_text_batch_processor,\n"
            "    build_text_row_processor,\n"
            "    text_render_kwargs,\n"
            ")",
            label="tok_import_batch_processor",
        )
    if pin_threads and "import os\n" not in src_tok:
        src_tok = _replace_once(
            src_tok,
            "import logging\n",
            "import logging\nimport os\n",
            label="tok_import_os",
        )

    old_block = (
        '    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")\n'
        "    tokenized = coordinated_map(\n"
        "        dataset,\n"
        "        _row_processor(config, tokenizer, eos_token_ids),\n"
        '        desc=f"tokenizing {split_name}",\n'
        "        num_proc=resolve_map_num_proc(config.num_proc),\n"
        "        # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.\n"
        "        remove_columns=list(dataset.column_names),\n"
        "    )\n"
        "    tokenized = _drop_rejected_rows(\n"
        "        tokenized,\n"
        "        config,\n"
        "        split_name,\n"
        '        stage="tokenization",\n'
        "        cause=(\n"
        '            "a wrong field name (check conversation_field / text_field) or an "\n'
        '            "assistant_message_template that does not match the rendered assistant turn"\n'
        "        ),\n"
        '        context=f"tokenization of \'{split_name}\' (rows over max_length={config.max_length})",\n'
        "    )"
    )

    body_lines: list[str] = [
        '    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")',
        "    num_proc = resolve_map_num_proc(config.num_proc)",
    ]
    if pin_threads:
        body_lines.extend(
            [
                "    _prev_thread_env: dict[str, str | None] = {}",
                "    if num_proc is not None and num_proc > 1:",
                '        for _k, _v in (("TOKENIZERS_PARALLELISM", "false"), ("RAYON_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1")):',
                "            _prev_thread_env[_k] = os.environ.get(_k)",
                "            os.environ[_k] = _v",
                "    try:",
            ]
        )
        ind = "        "
    else:
        ind = "    "

    if batched_text:
        body_lines.extend(
            [
                f'{ind}if config.mode == "text":',
                f"{ind}    original_len = len(dataset)",
                f"{ind}    batch_fn = build_text_batch_processor(",
                f"{ind}        tokenizer,",
                f"{ind}        config.max_length,",
                f"{ind}        text_field=config.text_field,",
                f"{ind}        append_eos=config.append_eos,",
                f"{ind}        truncate=not config.pack_sequences,",
                f"{ind}        include_attention_mask=not config.pack_sequences,",
                f"{ind}    )",
                f"{ind}    tokenized = coordinated_map(",
                f"{ind}        dataset,",
                f"{ind}        batch_fn,",
                f'{ind}        desc=f"tokenizing {{split_name}}",',
                f"{ind}        num_proc=num_proc,",
                f"{ind}        batched=True,",
                f"{ind}        batch_size={int(batch_size)},",
                f"{ind}        remove_columns=list(dataset.column_names),",
                f"{ind}    )",
                f"{ind}    if len(tokenized) == 0:",
                f"{ind}        raise ValueError(",
                f'{ind}            f"All {{original_len}} examples were filtered out during tokenization of {{split_name!r}}."',
                f"{ind}        )",
                f"{ind}    if len(tokenized) < original_len:",
                f"{ind}        report_rejected_rows(",
                f"{ind}            original_len,",
                f"{ind}            len(tokenized),",
                f'{ind}            context=f"tokenization of \'{{split_name}}\' (rows over max_length={{config.max_length}})",',
                f"{ind}        )",
                f"{ind}else:",
                f"{ind}    tokenized = coordinated_map(",
                f"{ind}        dataset,",
                f"{ind}        _row_processor(config, tokenizer, eos_token_ids),",
                f'{ind}        desc=f"tokenizing {{split_name}}",',
                f"{ind}        num_proc=num_proc,",
                f"{ind}        remove_columns=list(dataset.column_names),",
                f"{ind}    )",
                f"{ind}    tokenized = _drop_rejected_rows(",
                f"{ind}        tokenized,",
                f"{ind}        config,",
                f"{ind}        split_name,",
                f'{ind}        stage="tokenization",',
                f"{ind}        cause=(",
                f'{ind}            "a wrong field name (check conversation_field / text_field) or an "',
                f'{ind}            "assistant_message_template that does not match the rendered assistant turn"',
                f"{ind}        ),",
                f'{ind}        context=f"tokenization of \'{{split_name}}\' (rows over max_length={{config.max_length}})",',
                f"{ind}    )",
            ]
        )
    else:
        body_lines.extend(
            [
                f"{ind}tokenized = coordinated_map(",
                f"{ind}    dataset,",
                f"{ind}    _row_processor(config, tokenizer, eos_token_ids),",
                f'{ind}    desc=f"tokenizing {{split_name}}",',
                f"{ind}    num_proc=num_proc,",
                f"{ind}    remove_columns=list(dataset.column_names),",
                f"{ind})",
                f"{ind}tokenized = _drop_rejected_rows(",
                f"{ind}    tokenized,",
                f"{ind}    config,",
                f"{ind}    split_name,",
                f'{ind}    stage="tokenization",',
                f"{ind}    cause=(",
                f'{ind}        "a wrong field name (check conversation_field / text_field) or an "',
                f'{ind}        "assistant_message_template that does not match the rendered assistant turn"',
                f"{ind}    ),",
                f'{ind}    context=f"tokenization of \'{{split_name}}\' (rows over max_length={{config.max_length}})",',
                f"{ind})",
            ]
        )

    if pin_threads:
        body_lines.extend(
            [
                "    finally:",
                "        for _k, _old in _prev_thread_env.items():",
                "            if _old is None:",
                "                os.environ.pop(_k, None)",
                "            else:",
                "                os.environ[_k] = _old",
            ]
        )

    src_tok = _replace_once(src_tok, old_block, "\n".join(body_lines), label="tok_apply_block")
    path_tok.write_text(src_tok, encoding="utf-8")
    modified.append(rel_tok)
    return modified


def _apply_qwen3_compile_patch(
    repo_root: Path,
    *,
    per_layer: bool,
    full_model: bool,
) -> list[str]:
    rel = "halo/trainers/parallelism/mode_setup.py"
    path = repo_root / rel
    src = path.read_text(encoding="utf-8")

    old = (
        "        training_args = self.args\n"
        "        if not training_args.torch_compile:\n"
        "            return"
    )
    if per_layer:
        body = (
            "        training_args = self.args\n"
            "        if not training_args.torch_compile:\n"
            '            cfg = getattr(self.model, "config", None)\n'
            '            if (\n'
            '                getattr(cfg, "model_type", None) == "qwen3"\n'
            '                and not getattr(training_args, "gradient_checkpointing", False)\n'
            '                and not hasattr(self.model, "peft_config")\n'
            "                and int(getattr(training_args, 'world_size', 1)) == 1\n"
            "            ):\n"
            '                backbone = getattr(self.model, "model", None)\n'
            '                layers = getattr(backbone, "layers", None) if backbone is not None else None\n'
            "                if layers is not None:\n"
            "                    for layer in layers:\n"
            "                        layer.compile(dynamic=True)\n"
            "                    if is_global_main_process():\n"
            '                        logger.info(f"✓ opt-halo-evo: per-layer torch.compile applied to {len(layers)} Qwen3 layers")\n'
            "            return"
        )
    else:
        body = (
            "        training_args = self.args\n"
            "        if not training_args.torch_compile:\n"
            '            cfg = getattr(self.model, "config", None)\n'
            "            if (\n"
            '                getattr(cfg, "model_type", None) == "qwen3"\n'
            '                and not getattr(training_args, "gradient_checkpointing", False)\n'
            '                and not hasattr(self.model, "peft_config")\n'
            "                and int(getattr(training_args, 'world_size', 1)) == 1\n"
            "            ):\n"
            '                self.model = torch.compile(self.model, mode="default", backend="inductor")\n'
            "                self.model_wrapped = self.model\n"
            "                if is_global_main_process():\n"
            '                    logger.info("✓ opt-halo-evo: full-model torch.compile applied to Qwen3")\n'
            "            return"
        )
    updated = _replace_once(src, old, body, label="qwen3_compile_patch")
    path.write_text(updated, encoding="utf-8")
    return [rel]


def _apply_token_metrics_defer_sync(repo_root: Path) -> list[str]:
    rel = "halo/trainers/metrics/token_metrics.py"
    path = repo_root / rel
    src = path.read_text(encoding="utf-8")

    old = (
        "        accum = getattr(self, \"_local_attention_work_accum\", None)\n"
        "        if accum is None:\n"
        "            return 0.0, 0, data_wait\n"
        "        self._local_attention_work_accum = None\n"
        "        flops, documents = accum.tolist()\n"
        "        return flops, int(documents), data_wait"
    )
    new = (
        '        accum = getattr(self, "_local_attention_work_accum", None)\n'
        '        prev_cpu = getattr(self, "_deferred_attention_work_cpu", None)\n'
        "        self._local_attention_work_accum = None\n"
        "        if accum is not None:\n"
        '            self._deferred_attention_work_cpu = accum.to("cpu", non_blocking=True)\n'
        "        else:\n"
        "            self._deferred_attention_work_cpu = None\n"
        "        if prev_cpu is None:\n"
        "            return 0.0, 0, data_wait\n"
        "        flops, documents = prev_cpu.tolist()\n"
        "        return flops, int(documents), data_wait"
    )
    updated = _replace_once(src, old, new, label="token_metrics_defer_sync")
    path.write_text(updated, encoding="utf-8")
    return [rel]


def apply_code_patches(
    repo_root: Path,
    patch_ids: Sequence[str],
    patch_params: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Apply a set of Halo code-level patches cleanly and return `{rel_path: orig_content}` backups."""
    patch_set = set(patch_ids)
    unknown = sorted(patch_set - set(CODE_PATCH_SPECS))
    if unknown:
        raise ValueError(f"Unknown code patch IDs: {unknown}")
    if not patch_set:
        return {}

    params = patch_params or {}
    # Collect all target files upfront and snapshot originals so restore is exact.
    target_files: set[str] = set()
    for pid in patch_set:
        target_files.update(CODE_PATCH_SPECS[pid].target_files)
    backups: dict[str, str] = {}
    for rel in sorted(target_files):
        backups[rel] = (repo_root / rel).read_text(encoding="utf-8")

    modified: list[str] = []
    try:
        if "qwen3_native_rmsnorm" in patch_set or "qwen3_flce" in patch_set:
            modified.extend(
                _apply_qwen3_family_spec(
                    repo_root,
                    native_rmsnorm="qwen3_native_rmsnorm" in patch_set,
                    flce="qwen3_flce" in patch_set,
                )
            )
        if "sft_masked_metrics" in patch_set:
            modified.extend(_apply_sft_masked_metrics(repo_root))
        if "efficiency_defer_log_sync" in patch_set:
            modified.extend(_apply_efficiency_defer_log_sync(repo_root))
        if "inkling2_native_rmsnorm" in patch_set or "inkling2_compiled_loop_ops" in patch_set:
            modified.extend(
                _apply_inkling2_patches_code(
                    repo_root,
                    native_rmsnorm="inkling2_native_rmsnorm" in patch_set,
                    compiled_loop_ops="inkling2_compiled_loop_ops" in patch_set,
                )
            )
        if "inkling2_flex_fastpath" in patch_set:
            modified.extend(_apply_inkling2_flex_fastpath(repo_root))
        if "fast_batched_text_tokenization" in patch_set or "pin_worker_tokenizer_threads" in patch_set:
            modified.extend(
                _apply_tokenization_patches(
                    repo_root,
                    batched_text="fast_batched_text_tokenization" in patch_set,
                    pin_threads="pin_worker_tokenizer_threads" in patch_set,
                    batch_size=int(params.get("tokenization_batch_size", 2048)),
                )
            )
        if "qwen3_compile_decoder_layers" in patch_set or "qwen3_compile_full_model" in patch_set:
            modified.extend(
                _apply_qwen3_compile_patch(
                    repo_root,
                    per_layer="qwen3_compile_decoder_layers" in patch_set,
                    full_model="qwen3_compile_full_model" in patch_set,
                )
            )
        if "token_metrics_defer_sync" in patch_set:
            modified.extend(_apply_token_metrics_defer_sync(repo_root))
        # Syntax-verify every modified file immediately.
        for rel in sorted(set(modified)):
            py_compile.compile(str(repo_root / rel), doraise=True)
    except Exception:
        restore_code_patches(repo_root, backups)
        raise
    return backups


def restore_code_patches(repo_root: Path, backups: dict[str, str]) -> None:
    """Restore every file snapshotted by :func:`apply_code_patches`."""
    for rel, original in backups.items():
        (repo_root / rel).write_text(original, encoding="utf-8")


def render_patch_diffs(
    repo_root: Path,
    patch_ids: Sequence[str],
    patch_params: dict[str, Any] | None = None,
) -> str:
    """Return a clean unified diff of applying ``patch_ids`` without leaving files modified."""
    if not patch_ids:
        return ""
    backups = apply_code_patches(repo_root, patch_ids, patch_params=patch_params)
    chunks: list[str] = []
    try:
        for rel, original in sorted(backups.items()):
            patched = (repo_root / rel).read_text(encoding="utf-8")
            diff = difflib.unified_diff(
                original.splitlines(keepends=True),
                patched.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=2,
            )
            chunks.append("".join(diff))
    finally:
        restore_code_patches(repo_root, backups)
    return "".join(chunks)
