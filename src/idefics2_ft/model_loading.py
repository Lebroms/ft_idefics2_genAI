"""Model-loading helpers shared by the IDEFICS2 notebooks."""

from __future__ import annotations

import gc

import torch
from transformers import BitsAndBytesConfig


def clear_gpu_memory() -> None:
    """Release Python and CUDA memory before loading a large model."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_4bit_quantization_config() -> BitsAndBytesConfig:
    """Create the NF4 4-bit quantization configuration used in the notebooks."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )


def preferred_device() -> str:
    """Return the preferred execution device."""
    return "cuda" if torch.cuda.is_available() else "cpu"
