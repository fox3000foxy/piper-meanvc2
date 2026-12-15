# Third-party notices

This project does not redistribute model weights. It downloads or consumes
files that you provide. The main third-party components are:

## Piper voices

- `rhasspy/piper-voices`
  <https://huggingface.co/rhasspy/piper-voices>
- Piper is MIT licensed. The individual voice models may carry their own
  dataset/license metadata. Check `*.onnx.json` and PiperHub before
  redistributing a voice or an embedding derived from it.
- French examples:
  - `fr_FR-siwis-medium` (Siwis), MIT
  - `fr_FR-tom-medium` (Tom), MIT
  - `fr_FR-upmc-medium` (Jessica/Pierre), MIT

## MeanVC2 speaker encoder

- `kiarina/MeanVC2-ONNX`, `speaker/speaker.int8.onnx`
  <https://huggingface.co/kiarina/MeanVC2-ONNX>
- Microsoft UniSpeech WavLM-Large + ECAPA-TDNN speaker verification
  checkpoint, exported to ONNX.
- License: **CC BY-SA 3.0** (the ONNX files are a modified version and keep
  that license). WavLM itself is MIT.
- Upstream: <https://github.com/microsoft/UniSpeech>

## MeanVC2

- <https://github.com/ASLP-lab/MeanVC2>
- Conversion graphs and weights: Apache-2.0.
- Vocos architecture: MIT. WeNet: Apache-2.0.

## VoiceMaude / Voracle

- <https://github.com/joynix28/VoiceMaude>
- <https://github.com/fox3000foxy/Voracle>
- The embeddings produced here are compatible with the MeanVC2 `gtm.onnx`
  used by those projects.

Keep this notice and the upstream notices with any redistribution.
