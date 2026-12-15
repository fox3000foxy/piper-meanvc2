# piper-meanvc2

**Piper TTS → MeanVC2 speaker embedding.** A small, reproducible Python module
and CLI that turns a Piper voice into a 256-float MeanVC2 speaker embedding
(`.f32`, 1 024 bytes), ready for `gtm.onnx` and MeanVC2 voice conversion.

It is the extraction brick used by [VoiceMaude](https://github.com/joynix28/VoiceMaude)
to create new target voices. It is deliberately standalone: no Android, no
UI, no VoiceMaude dependency.

```
Piper ONNX voice + text
        │
        ▼
   reference WAV (22.05 kHz mono)
        │
        ▼
   resample to 16 kHz mono
        │
        ▼
MeanVC2 speaker encoder ONNX
(WavLM-Large + ECAPA-TDNN)
        │
        ▼
 256 × float32 = 1 024 bytes
        │
        ▼
      .f32 + SHA-256
```

## Why this exists

MeanVC2 consumes a **global speaker embedding** of exactly 256 float32. The
official MeanVC2 speaker encoder is a WavLM-Large + ECAPA-TDNN checkpoint. If
you already have a Piper voice (a VITS TTS model), you can synthesize a clean
reference utterance, encode it with that speaker encoder, and obtain a valid
MeanVC2 target voice.

This is **not** a linear interpolation of existing embeddings. Averaging two
speaker vectors can create a point that corresponds to no real speaker and
degrade realism. Each embedding produced by this tool comes from its own
reference audio.

## What it is not

- Not a voice cloner: it does not train on a person, and it does not reproduce
  an identity. It encodes the timbre of a reference signal.
- Not a Piper training pipeline. The Piper voices are already trained. For
  fine-tuning a new Piper voice, use the upstream Piper training tools.
- Not a guarantee of voice quality. The result depends on the Piper voice,
  the reference text, the recording conditions, and the speaker encoder.
- Not a redistribution of model weights: you download the third-party models
  yourself (see [NOTICE.md](NOTICE.md)).

## Requirements

- Python 3.10+
- `numpy`
- `onnxruntime`
- optional: `piper-tts` for the `piper` CLI (or point `--piper-bin` to an
  existing Piper binary)

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[piper]"
```

## Models

You need two kinds of ONNX files:

1. **Piper voice**: `*.onnx` + `*.onnx.json`. Public French examples:
   - `fr_FR-siwis-medium` (female)
   - `fr_FR-tom-medium` (male)
   - `fr_FR-upmc-medium` (female `jessica` = speaker 0, male `pierre` = speaker 1)
   Source: <https://huggingface.co/rhasspy/piper-voices>
2. **MeanVC2 speaker encoder**: `speaker.int8.onnx` or `speaker.onnx`.
   Source: <https://huggingface.co/kiarina/MeanVC2-ONNX/tree/main/speaker>
   The int8 file is about 387 MB.

Optional: `gtm.onnx` to verify compatibility immediately.

## CLI

### Single voice

```bash
piper-meanvc2 \
  --piper-model /models/fr_FR-siwis-medium.onnx \
  --piper-config /models/fr_FR-siwis-medium.onnx.json \
  --speaker-encoder /models/speaker.int8.onnx \
  --check-gtm /models/gtm.onnx \
  --out siwis.f32
```

Or, without installing the package:

```bash
python -m piper_meanvc2 ...
```

Default reference text is in `piper_meanvc2/text.py`. Override it with
`--text "..."` or `--text-file path.txt`.

Piper is stochastic by default, so two runs can produce slightly different
audio and therefore different embeddings. For a reproducible build, pass:

```bash
--noise-scale 0 --noise-w-scale 0
```

That is useful for catalogs and tests. For a more natural reference, leave
the Piper defaults and store the resulting `.f32` once.

### Multi-speaker Piper voice

```bash
piper-meanvc2 \
  --piper-model /models/fr_FR-upmc-medium.onnx \
  --piper-config /models/fr_FR-upmc-medium.onnx.json \
  --speaker 1 \
  --speaker-encoder /models/speaker.int8.onnx \
  --out pierre.f32
```

### Batch

`examples/voices.example.json`:

```json
{
  "voices": [
    {
      "id": "siwis",
      "model": "/models/fr_FR-siwis-medium.onnx",
      "config": "/models/fr_FR-siwis-medium.onnx.json",
      "speaker": 0,
      "text": "Bonjour, je teste une voix française claire et naturelle."
    }
  ]
}
```

```bash
piper-meanvc2 \
  --batch examples/voices.example.json \
  --speaker-encoder /models/speaker.int8.onnx \
  --out-dir embeddings/ \
  --check-gtm /models/gtm.onnx
```

The command prints a JSON catalog entry for each voice, including size and
SHA-256. Embeddings are 1 024 bytes, little-endian float32.

## Python API

```python
from piper_meanvc2 import generate_embedding

result = generate_embedding(
    piper_model="fr_FR-siwis-medium.onnx",
    piper_config="fr_FR-siwis-medium.onnx.json",
    speaker_encoder="speaker.int8.onnx",
    out_path="siwis.f32",
    text="Bonjour, je teste une voix française claire et naturelle.",
    speaker=0,
)
print(result.sha256)
```

## Output format

- 256 float32, little-endian: exactly 1 024 bytes.
- SHA-256 printed by the CLI.
- Use it as an `embedding.asset` entry in a MeanVC2/Voracle/VoiceMaude catalog.
- `gtm.onnx` takes `spks: [1, 256]` and returns the timbre memory pair.

Example catalog entry:

```json
{
  "id": "siwis",
  "name": "Siwis",
  "engine": "meanvc2",
  "gender": "female",
  "source": {
    "kind": "piper_tts",
    "model": "fr_FR-siwis-medium",
    "license": "MIT"
  },
  "embedding": {
    "asset": "voices/siwis.f32",
    "size": 1024,
    "sha256": "…"
  },
  "vocoder": {
    "type": "vocos",
    "asset": "models_int8/vocos.onnx",
    "sample_rate": 16000
  }
}
```

## Quality notes

- Use 3–20 seconds of clean speech. Silence, music, heavy compression, and
  clipping degrade the embedding.
- A TTS reference is synthetic. It can sound cleaner than a noisy human
  recording, but it carries the TTS voice's own artifacts.
- The speaker encoder is sensitive to sample rate and channel layout. This
  tool resamples to 16 kHz mono with a linear resampler; that is adequate for
  embeddings, not for releasing high-fidelity audio.
- Do not average embeddings as a shortcut. Generate another reference instead.

## Licenses

Our code: MIT. Third-party models and their licenses are listed in
[NOTICE.md](NOTICE.md). You are responsible for the rights to the reference
voices you encode.

## Related projects

- [MeanVC2](https://github.com/ASLP-lab/MeanVC2) — the conversion engine.
- [kiarina/MeanVC2-ONNX](https://huggingface.co/kiarina/MeanVC2-ONNX) — ONNX
  exports, including the speaker encoder used here.
- [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) — Piper
  voice models.
- [VoiceMaude](https://github.com/joynix28/VoiceMaude) — Android integration.
- [Voracle](https://github.com/fox3000foxy/Voracle) — original Android engine.
