"""SFT warmup, multi-turn GRPO training, and dataset preparation."""

from typing import Any

__all__ = [
    "PreparedTrainingData",
    "SFTExample",
    "export_training_artifacts",
    "load_compiled_corpus",
    "prepare_training_data",
    "replay_to_sft_example",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from trace_rlvr.training import dataset as _dataset

        return getattr(_dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
