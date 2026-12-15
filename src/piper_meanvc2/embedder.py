"""Core: synthesize with Piper, then encode with the MeanVC2 speaker encoder."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import onnxruntime as ort

from .text import DEFAULT_TEXT

TARGET_RATE = 16_000
MAX_REFERENCE_SECONDS = 12
EMBEDDING_FLOATS = 256
EMBEDDING_BYTES = EMBEDDING_FLOATS * 4


@dataclass(frozen=True)
class EmbeddingResult:
    voice_id: str
    path: Path
    vector: np.ndarray
    sha256: str
    size: int

    def catalog_entry(
        self,
        *,
        name: str,
        gender: str | None = None,
        piper_model: str | None = None,
        license: str = "MIT",
        asset: str | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": self.voice_id,
            "name": name,
            "engine": "meanvc2",
            "embedding": {
                "asset": asset or f"voices/{self.voice_id}.f32",
                "size": self.size,
                "sha256": self.sha256,
            },
            "vocoder": {
                "type": "vocos",
                "asset": "models_int8/vocos.onnx",
                "sample_rate": 16000,
            },
        }
        if gender:
            entry["gender"] = gender
        if piper_model:
            entry["source"] = {
                "kind": "piper_tts",
                "model": piper_model,
                "license": license,
            }
        return entry


def resample_linear(samples: np.ndarray, source_rate: int, target_rate: int = TARGET_RATE) -> np.ndarray:
    """Small linear resampler. Adequate for speaker embeddings, not for audio release."""
    samples = np.asarray(samples, dtype=np.float32)
    if source_rate == target_rate or samples.size == 0:
        return samples
    ratio = float(source_rate) / float(target_rate)
    count = max(1, int(round(samples.size / ratio)))
    positions = np.arange(count, dtype=np.float64) * ratio
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, samples.size - 1)
    fraction = (positions - left).astype(np.float32)
    return (samples[left] * (1.0 - fraction) + samples[right] * fraction).astype(np.float32)


def read_wav_16k(path: str | Path) -> np.ndarray:
    """Read a PCM WAV, mix to mono, resample to 16 kHz, cap to 12 s."""
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        width = source.getsampwidth()
        rate = source.getframerate()
        raw = source.readframes(source.getnframes())
    if width == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        values = (
            data[:, 0].astype(np.int32)
            | (data[:, 1].astype(np.int32) << 8)
            | (data[:, 2].astype(np.int32) << 16)
        )
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        pcm = values.astype(np.float32) / 8388608.0
    elif width == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width}")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    pcm = resample_linear(pcm, rate)
    return pcm[: TARGET_RATE * MAX_REFERENCE_SECONDS]


def synthesize(
    *,
    piper_bin: str,
    piper_model: str | Path,
    piper_config: str | Path,
    text: str,
    speaker: int = 0,
    length_scale: float | None = None,
    noise_scale: float | None = None,
    noise_w_scale: float | None = None,
    out_wav: str | Path,
) -> Path:
    """Run the Piper CLI to produce a reference WAV."""
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as handle:
        handle.write(text)
        text_file = Path(handle.name)
    try:
        command = [
            piper_bin,
            "-m", str(piper_model),
            "-c", str(piper_config),
            "-i", str(text_file),
            "-f", str(out),
            "-s", str(speaker),
        ]
        if length_scale is not None:
            command += ["--length-scale", str(length_scale)]
        if noise_scale is not None:
            command += ["--noise-scale", str(noise_scale)]
        if noise_w_scale is not None:
            command += ["--noise-w-scale", str(noise_w_scale)]
        subprocess.run(command, check=True)
    finally:
        text_file.unlink(missing_ok=True)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("Piper did not produce a WAV file")
    return out


def load_speaker_encoder(path: str | Path) -> ort.InferenceSession:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("speaker encoder must have a single waveform input")
    return session


def embed(session: ort.InferenceSession, samples: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size < TARGET_RATE // 2:
        raise ValueError("reference audio is too short (need at least 0.5 s)")
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: samples.reshape(1, -1)})[0]
    vector = np.asarray(output, dtype="<f4").reshape(-1)
    if vector.size != EMBEDDING_FLOATS:
        raise ValueError(f"expected {EMBEDDING_FLOATS} floats, got {vector.size}")
    if not np.isfinite(vector).all():
        raise ValueError("speaker encoder produced NaN/Inf values")
    return vector


def write_embedding(path: str | Path, vector: np.ndarray) -> tuple[Path, str, int]:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = np.asarray(vector, dtype="<f4").tobytes()
    if len(raw) != EMBEDDING_BYTES:
        raise ValueError(f"expected {EMBEDDING_BYTES} bytes, got {len(raw)}")
    output.write_bytes(raw)
    return output, hashlib.sha256(raw).hexdigest(), len(raw)


def check_gtm(gtm_path: str | Path, vector: np.ndarray) -> None:
    """Feed the embedding to gtm.onnx and reject non-finite outputs."""
    session = ort.InferenceSession(str(gtm_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: np.asarray(vector, dtype=np.float32).reshape(1, 256)})
    for output in outputs:
        if not np.isfinite(output).all():
            raise ValueError("gtm.onnx produced non-finite values")


def generate_embedding(
    *,
    piper_model: str | Path,
    piper_config: str | Path,
    speaker_encoder: str | Path,
    out_path: str | Path,
    text: str = DEFAULT_TEXT,
    speaker: int = 0,
    piper_bin: str = "piper",
    length_scale: float | None = None,
    noise_scale: float | None = None,
    noise_w_scale: float | None = None,
    check_gtm_path: str | Path | None = None,
    voice_id: str | None = None,
) -> EmbeddingResult:
    voice = voice_id or Path(out_path).stem
    with tempfile.TemporaryDirectory(prefix="piper-meanvc2-") as temp:
        wav = synthesize(
            piper_bin=piper_bin,
            piper_model=piper_model,
            piper_config=piper_config,
            text=text,
            speaker=speaker,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w_scale=noise_w_scale,
            out_wav=Path(temp) / "reference.wav",
        )
        samples = read_wav_16k(wav)
    session = load_speaker_encoder(speaker_encoder)
    vector = embed(session, samples)
    output, digest, size = write_embedding(out_path, vector)
    if check_gtm_path is not None:
        check_gtm(check_gtm_path, vector)
    return EmbeddingResult(
        voice_id=voice,
        path=output,
        vector=vector,
        sha256=digest,
        size=size,
    )


def _read_batch(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    voices = data.get("voices") if isinstance(data, dict) else data
    if not isinstance(voices, list) or not voices:
        raise ValueError("batch file must contain a non-empty 'voices' list")
    return voices


def generate_batch(
    *,
    batch_file: str | Path,
    speaker_encoder: str | Path,
    out_dir: str | Path,
    piper_bin: str = "piper",
    check_gtm_path: str | Path | None = None,
) -> list[EmbeddingResult]:
    """Generate every voice described in a small JSON batch file."""
    results: list[EmbeddingResult] = []
    out_root = Path(out_dir)
    for item in _read_batch(batch_file):
        voice_id = str(item.get("id") or item.get("voice_id") or "").strip()
        if not voice_id:
            raise ValueError("each batch entry needs an 'id'")
        result = generate_embedding(
            piper_model=item["model"],
            piper_config=item["config"],
            speaker_encoder=speaker_encoder,
            out_path=out_root / f"{voice_id}.f32",
            text=str(item.get("text") or DEFAULT_TEXT),
            speaker=int(item.get("speaker", 0)),
            piper_bin=str(item.get("piper_bin") or piper_bin),
            length_scale=item.get("length_scale"),
            noise_scale=item.get("noise_scale"),
            noise_w_scale=item.get("noise_w_scale"),
            check_gtm_path=check_gtm_path,
            voice_id=voice_id,
        )
        results.append(result)
    return results
