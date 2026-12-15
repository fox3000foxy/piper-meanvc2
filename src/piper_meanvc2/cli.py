"""Command line interface for piper-meanvc2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .embedder import generate_batch, generate_embedding
from .text import DEFAULT_TEXT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piper-meanvc2",
        description=(
            "Synthétise une voix Piper puis extrait un embedding locuteur MeanVC2 "
            "(256 float32, 1 024 octets)."
        ),
    )
    parser.add_argument("--speaker-encoder", required=True, type=Path,
                        help="speaker.int8.onnx ou speaker.onnx")
    parser.add_argument("--check-gtm", type=Path, default=None,
                        help="gtm.onnx optionnel pour vérifier la compatibilité")
    parser.add_argument("--piper-bin", default="piper",
                        help="binaire piper (défaut: piper)")

    single = parser.add_argument_group("une voix")
    single.add_argument("--piper-model", type=Path)
    single.add_argument("--piper-config", type=Path)
    single.add_argument("--speaker", type=int, default=0)
    single.add_argument("--length-scale", type=float, default=None)
    single.add_argument("--noise-scale", type=float, default=None,
                        help="bruit du générateur Piper (0 = plus déterministe)")
    single.add_argument("--noise-w-scale", type=float, default=None,
                        help="bruit de durée Piper (0 = plus déterministe)")
    single.add_argument("--out", type=Path)
    single.add_argument("--voice-id", default=None)
    single.add_argument("--text", default=DEFAULT_TEXT)
    single.add_argument("--text-file", type=Path)

    batch = parser.add_argument_group("lot")
    batch.add_argument("--batch", type=Path,
                       help="fichier JSON {voices: [...]}")
    batch.add_argument("--out-dir", type=Path)

    parser.add_argument("--json", action="store_true",
                        help="affiche un objet JSON (catalogue) sur stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.batch:
        if not args.out_dir:
            print("--out-dir est requis avec --batch", file=sys.stderr)
            return 2
        try:
            results = generate_batch(
                batch_file=args.batch,
                speaker_encoder=args.speaker_encoder,
                out_dir=args.out_dir,
                piper_bin=args.piper_bin,
                check_gtm_path=args.check_gtm,
            )
        except Exception as error:
            print(f"ERREUR : {error}", file=sys.stderr)
            return 2
        entries = []
        for result in results:
            entry = result.catalog_entry(
                name=result.voice_id.capitalize(),
                asset=f"voices/{result.voice_id}.f32",
            )
            entries.append(entry)
            print(f"OK {result.path} ({result.size} octets) sha256={result.sha256}")
        if args.json:
            print(json.dumps({"voices": entries}, ensure_ascii=False, indent=2))
        return 0

    required = [args.piper_model, args.piper_config, args.out]
    if any(value is None for value in required):
        print("Il faut --piper-model, --piper-config et --out (ou --batch).", file=sys.stderr)
        return 2

    text = args.text
    if args.text_file:
        try:
            text = args.text_file.read_text(encoding="utf-8").strip()
        except OSError as error:
            print(f"ERREUR : {error}", file=sys.stderr)
            return 2
    if not text:
        print("Texte de référence vide.", file=sys.stderr)
        return 2

    try:
        result = generate_embedding(
            piper_model=args.piper_model,
            piper_config=args.piper_config,
            speaker_encoder=args.speaker_encoder,
            out_path=args.out,
            text=text,
            speaker=args.speaker,
            piper_bin=args.piper_bin,
            length_scale=args.length_scale,
            noise_scale=args.noise_scale,
            noise_w_scale=args.noise_w_scale,
            check_gtm_path=args.check_gtm,
            voice_id=args.voice_id,
        )
    except Exception as error:
        print(f"ERREUR : {error}", file=sys.stderr)
        return 2

    print(f"OK {result.path} ({result.size} octets)")
    print(f"sha256 {result.sha256}")
    if args.json:
        print(json.dumps(
            result.catalog_entry(
                name=result.voice_id.capitalize(),
                asset=f"voices/{result.voice_id}.f32",
            ),
            ensure_ascii=False,
            indent=2,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
