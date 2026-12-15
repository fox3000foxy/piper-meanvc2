from pathlib import Path

import numpy as np
import pytest

from piper_meanvc2.embedder import (
    EMBEDDING_BYTES,
    write_embedding,
    resample_linear,
)


def test_resample_preserves_duration():
    source = np.zeros(48_000, dtype=np.float32)
    result = resample_linear(source, 48_000, 16_000)
    assert result.shape == (16_000,)
    assert result.dtype == np.float32


def test_write_embedding_is_1024_bytes(tmp_path: Path):
    vector = np.linspace(-1.0, 1.0, 256, dtype="<f4")
    path, digest, size = write_embedding(tmp_path / "voice.f32", vector)
    assert size == EMBEDDING_BYTES
    assert path.stat().st_size == EMBEDDING_BYTES
    assert len(digest) == 64
    assert np.array_equal(
        np.frombuffer(path.read_bytes(), dtype="<f4"),
        vector,
    )


def test_rejects_wrong_size(tmp_path: Path):
    with pytest.raises(ValueError):
        write_embedding(tmp_path / "bad.f32", np.zeros(255, dtype="<f4"))
