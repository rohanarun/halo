"""Super-Vision v2: 5 "impossible" reasoning-CV tasks emitting Gemma 4 token-native [0, 1000] JSON.

Tasks: counterfactual_physics, meaningful_absence, sql_over_pixels (r-tasks-a),
       gaze_intent, causal_hazard (r-tasks-b).
Every task module exposes TASK_NAME, SYSTEM_PROMPT, generate_split(...), score_completion(prediction, ground_truth).
"""

from __future__ import annotations

import importlib
from types import ModuleType

REASONING_TASKS: tuple[str, ...] = (
    "counterfactual_physics",
    "meaningful_absence",
    "sql_over_pixels",
    "gaze_intent",
    "causal_hazard",
)


def load_task_module(name: str) -> ModuleType:
    """Import `scripts.vision.reasoning.<name>` (raises ImportError if the module is not present)."""
    if name not in REASONING_TASKS:
        raise KeyError(f"Unknown reasoning task {name!r}; expected one of {REASONING_TASKS}")
    return importlib.import_module(f"{__name__}.{name}")


def load_task_modules(strict: bool = True) -> dict[str, ModuleType]:
    """Return {task_name: module}. With strict=False, tasks whose module is missing are skipped."""
    out: dict[str, ModuleType] = {}
    for name in REASONING_TASKS:
        try:
            out[name] = load_task_module(name)
        except ImportError:
            if strict:
                raise
    return out


def score_reasoning_completion(task: str, prediction, ground_truth) -> dict:
    """Dispatch to the task verifier; `open_vocab_seg` replay rows use the unified multitask scorer."""
    if task == "open_vocab_seg":
        from scripts.vision import unified_multitask

        return unified_multitask.score_completion(task, prediction, ground_truth)
    return load_task_module(task).score_completion(prediction, ground_truth)


__all__ = ["REASONING_TASKS", "load_task_module", "load_task_modules", "score_reasoning_completion"]
