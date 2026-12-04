"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row

def _extract_valid_texts(batch: pa.Table | dict[str, list[Any]], text_field: str) -> tuple[list[str], bool]:
    """Extract non-empty strings from an Arrow table or Python batch dict; returns ``(valid_texts, is_arrow)``."""
    if isinstance(batch, pa.Table):
        if text_field not in batch.column_names:
            return [], True
        col = batch.column(text_field)
        if col.null_count == 0 and (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
            if len(col) == 0:
                return [], True
            if pc.all(pc.greater(pc.utf8_length(col), 0)).as_py():
                return col.to_pylist(), True
            return [t for t in col.to_pylist() if t], True
        return [t for t in col.to_pylist() if isinstance(t, str) and t], True
    texts = batch.get(text_field, ())
    return [t for t in texts if isinstance(t, str) and t], False


def _ids_to_output(
    all_ids: list[list[int]],
    *,
    is_arrow: bool,
    include_attention_mask: bool,
    id_type: pa.DataType,
) -> pa.Table | dict[str, list[Any]]:
    if is_arrow:
        list_type = pa.list_(id_type)
        ids_arr = pa.array(all_ids, type=list_type)
        if include_attention_mask:
            mask_values = pa.array(np.ones(len(ids_arr.values), dtype=np.int32), type=pa.int32())
            mask_arr = pa.ListArray.from_arrays(ids_arr.offsets, mask_values)
            return pa.Table.from_arrays([ids_arr, mask_arr], names=["input_ids", "attention_mask"])
        return pa.Table.from_arrays([ids_arr], names=["input_ids"])
    if include_attention_mask:
        return {"input_ids": all_ids, "attention_mask": [[1] * len(ids) for ids in all_ids]}
    return {"input_ids": all_ids}


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    include_attention_mask: bool = True,
) -> Callable[[Any], Any]:
    """Batched raw-text tokenizer: uses Rust ``encode_batch_fast`` when available (capturing only the Rust backend,
    not the full Python tokenizer wrapper), drops empty/non-str rows inline (skipping a second full-dataset filter
    pass), omits ``attention_mask`` when packing, and emits Arrow ``int32`` tables directly when fed Arrow batches."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    use_fast_backend = backend is not None and hasattr(backend, "encode_batch_fast")
    vocab_size = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
    max_id = max(vocab_size, (eos_id or 0) + 1)
    id_type = pa.int32() if max_id < (1 << 31) else pa.int64()

    if use_fast_backend:

        def process_fast_batch(batch: pa.Table | dict[str, list[Any]]) -> pa.Table | dict[str, list[Any]]:
            valid_texts, is_arrow = _extract_valid_texts(batch, text_field)
            if not valid_texts:
                return _ids_to_output([], is_arrow=is_arrow, include_attention_mask=include_attention_mask, id_type=id_type)
            encodings = backend.encode_batch_fast(valid_texts, add_special_tokens=False)
            all_ids = [enc.ids for enc in encodings]
            if cap is not None:
                if add_eos:
                    for i, ids in enumerate(all_ids):
                        if len(ids) > cap:
                            ids = ids[:cap]
                        ids.append(eos_id)
                        all_ids[i] = ids
                else:
                    for i, ids in enumerate(all_ids):
                        if len(ids) > cap:
                            all_ids[i] = ids[:cap]
            elif add_eos:
                for ids in all_ids:
                    ids.append(eos_id)
            return _ids_to_output(
                all_ids, is_arrow=is_arrow, include_attention_mask=include_attention_mask, id_type=id_type
            )

        return process_fast_batch

    def process_slow_batch(batch: pa.Table | dict[str, list[Any]]) -> pa.Table | dict[str, list[Any]]:
        valid_texts, is_arrow = _extract_valid_texts(batch, text_field)
        if not valid_texts:
            return _ids_to_output([], is_arrow=is_arrow, include_attention_mask=include_attention_mask, id_type=id_type)
        all_ids = tokenizer(
            valid_texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        if cap is not None or add_eos:
            for i, ids in enumerate(all_ids):
                if cap is not None and len(ids) > cap:
                    ids = ids[:cap]
                if add_eos:
                    ids.append(eos_id)
                all_ids[i] = ids
        return _ids_to_output(all_ids, is_arrow=is_arrow, include_attention_mask=include_attention_mask, id_type=id_type)

    return process_slow_batch
