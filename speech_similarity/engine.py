from __future__ import annotations

from pathlib import Path

from .audio import load_audio
from .backends import FeatureBackend
from .cache import FeatureCache
from .dtw_compare import compare_feature_sequences
from .scoring import (
    aggregate,
    distance_to_similarity,
    duration_mismatch_penalty,
)


AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".ogg",
    ".mp3",
    ".m4a",
    ".aac",
}


class SpeechSimilarityEngine:
    def __init__(
        self,
        backend: FeatureBackend,
        alpha: float = 3.0,
        duration_weight: float = 0.15,
        cache_dir: str | Path | None = ".feature_cache",
    ) -> None:
        if alpha <= 0:
            raise ValueError("Alpha must be greater than zero.")
        if duration_weight < 0:
            raise ValueError("Duration weight cannot be negative.")

        self.backend = backend
        self.alpha = alpha
        self.duration_weight = duration_weight
        self.cache = FeatureCache(cache_dir)

    def _reference_files(self, reference: Path) -> list[Path]:
        if reference.is_file():
            return [reference]
        if not reference.exists():
            raise FileNotFoundError(f"Reference path not found: {reference}")
        if not reference.is_dir():
            raise ValueError(f"Reference path is not a file or directory: {reference}")

        files = sorted(
            path
            for path in reference.rglob("*")
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        )
        if not files:
            extensions = ", ".join(sorted(AUDIO_EXTENSIONS))
            raise ValueError(
                f"No supported audio files found in {reference}. "
                f"Supported extensions: {extensions}"
            )
        return files

    def _features(self, path: Path, loaded_audio):
        return self.cache.get_or_compute(
            audio_path=path,
            backend_key=self.backend.cache_key,
            compute=lambda: self.backend.extract(loaded_audio),
        )

    def compare(
        self,
        reference: str | Path,
        candidate: str | Path,
        aggregation: str = "median",
    ) -> dict:
        reference_path = Path(reference)
        candidate_path = Path(candidate)
        if not candidate_path.is_file():
            raise FileNotFoundError(f"Candidate audio file not found: {candidate_path}")

        references = self._reference_files(reference_path)
        candidate_audio = load_audio(candidate_path)
        candidate_features = self._features(candidate_path, candidate_audio)

        per_reference: list[dict] = []
        for current_reference in references:
            reference_audio = load_audio(current_reference)
            reference_features = self._features(
                current_reference,
                reference_audio,
            )

            alignment = compare_feature_sequences(
                reference_features=reference_features,
                candidate_features=candidate_features,
            )
            penalty = duration_mismatch_penalty(
                reference_duration=reference_audio.duration_seconds,
                candidate_duration=candidate_audio.duration_seconds,
                weight=self.duration_weight,
            )
            combined_distance = alignment.acoustic_distance + penalty
            similarity = distance_to_similarity(
                distance=combined_distance,
                alpha=self.alpha,
            )

            per_reference.append(
                {
                    "reference": str(current_reference),
                    "similarity": round(similarity, 4),
                    "acoustic_distance": round(
                        alignment.acoustic_distance,
                        8,
                    ),
                    "duration_penalty": round(penalty, 8),
                    "combined_distance": round(combined_distance, 8),
                    "path_length": alignment.path_length,
                    "reference_duration_seconds": round(
                        reference_audio.duration_seconds,
                        4,
                    ),
                    "candidate_duration_seconds": round(
                        candidate_audio.duration_seconds,
                        4,
                    ),
                }
            )

        combined = aggregate(
            [item["combined_distance"] for item in per_reference],
            aggregation,
        )
        overall_similarity = distance_to_similarity(combined, self.alpha)

        return {
            "backend": self.backend.name,
            "candidate": str(candidate_path),
            "aggregation": aggregation,
            "similarity": round(overall_similarity, 4),
            "combined_distance": round(combined, 8),
            "alpha": self.alpha,
            "duration_weight": self.duration_weight,
            "references": per_reference,
        }
