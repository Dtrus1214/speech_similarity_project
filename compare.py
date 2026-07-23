from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from speech_similarity.backends import MFCCBackend, WavLMBackend
from speech_similarity.engine import SpeechSimilarityEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a candidate speech recording with one reference file "
            "or a directory of reference recordings without producing a transcript."
        )
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Reference audio file or directory containing reference audio files.",
    )
    parser.add_argument(
        "--candidate",
        required=True,
        type=Path,
        help="Candidate audio file to evaluate.",
    )
    parser.add_argument(
        "--backend",
        choices=("wavlm", "mfcc"),
        default="wavlm",
        help="Feature extraction method. Default: wavlm.",
    )
    parser.add_argument(
        "--model",
        default="microsoft/wavlm-base-plus",
        help="Hugging Face WavLM checkpoint.",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=6,
        help="WavLM hidden-state layer. Default: 6.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="WavLM execution device. Default: auto.",
    )
    parser.add_argument(
        "--aggregation",
        choices=("median", "mean", "best"),
        default="median",
        help="How to combine multiple reference results. Default: median.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=3.0,
        help="Distance-to-percentage display scaling. Default: 3.0.",
    )
    parser.add_argument(
        "--duration-weight",
        type=float,
        default=0.15,
        help="Penalty weight for duration mismatch. Default: 0.15.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".feature_cache"),
        help="Directory for extracted-feature cache. Default: .feature_cache.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable extracted-feature caching.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON.",
    )
    return parser


def make_backend(args: argparse.Namespace):
    if args.backend == "mfcc":
        return MFCCBackend()
    return WavLMBackend(
        model_name=args.model,
        layer=args.layer,
        device=args.device,
    )


def print_human(result: dict) -> None:
    print()
    print("Speech similarity result")
    print("=" * 56)
    print(f"Backend:             {result['backend']}")
    print(f"Candidate:           {result['candidate']}")
    print(f"References:          {len(result['references'])}")
    print(f"Aggregation:         {result['aggregation']}")
    print(f"Similarity:          {result['similarity']:.2f} / 100")
    print(f"Combined distance:   {result['combined_distance']:.6f}")
    print()
    print("Per-reference results")
    print("-" * 56)

    for item in result["references"]:
        name = Path(item["reference"]).name
        print(
            f"{name}: score={item['similarity']:.2f}, "
            f"distance={item['combined_distance']:.6f}, "
            f"acoustic={item['acoustic_distance']:.6f}, "
            f"duration_penalty={item['duration_penalty']:.6f}"
        )

    print()
    print(
        "Note: the percentage is heuristic. Calibrate a threshold using "
        "correct and incorrect recordings from your real environment."
    )


def main() -> int:
    args = build_parser().parse_args()

    if args.alpha <= 0:
        print("Error: --alpha must be greater than zero.", file=sys.stderr)
        return 2
    if args.duration_weight < 0:
        print("Error: --duration-weight cannot be negative.", file=sys.stderr)
        return 2

    try:
        backend = make_backend(args)
        engine = SpeechSimilarityEngine(
            backend=backend,
            alpha=args.alpha,
            duration_weight=args.duration_weight,
            cache_dir=None if args.no_cache else args.cache_dir,
        )
        result = engine.compare(
            reference=args.reference,
            candidate=args.candidate,
            aggregation=args.aggregation,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_human(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
