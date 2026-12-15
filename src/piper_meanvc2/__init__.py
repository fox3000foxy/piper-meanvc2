"""Piper TTS → MeanVC2 speaker embedding."""

from .embedder import (
    EmbeddingResult,
    generate_batch,
    generate_embedding,
    read_wav_16k,
    resample_linear,
    write_embedding,
)
from .text import DEFAULT_TEXT

__all__ = [
    "DEFAULT_TEXT",
    "EmbeddingResult",
    "generate_batch",
    "generate_embedding",
    "read_wav_16k",
    "resample_linear",
    "write_embedding",
]
__version__ = "0.1.0"
