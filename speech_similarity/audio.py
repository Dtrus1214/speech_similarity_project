from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


TARGET_SAMPLE_RATE = 16_000
MIN_AUDIO_SECONDS = 0.25
MAX_AUDIO_SECONDS = 120.0


@dataclass(frozen=True)
class LoadedAudio:
    waveform: np.ndarray
    sample_rate: int
    duration_seconds: float


def load_audio(
    path: str | Path,
    sample_rate: int = TARGET_SAMPLE_RATE,
    trim_db: float = 30.0,
) -> LoadedAudio:
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        waveform, _ = librosa.load(
            audio_path,
            sr=sample_rate,
            mono=True,
            dtype=np.float32,
        )
    except Exception as exc:
        raise ValueError(f"Could not load audio file {audio_path}: {exc}") from exc

    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    if not np.isfinite(waveform).all():
        raise ValueError(f"Audio contains NaN or infinite values: {audio_path}")

    trimmed, _ = librosa.effects.trim(waveform, top_db=trim_db)
    if trimmed.size == 0:
        raise ValueError(f"No usable speech/audio remains after trimming: {audio_path}")

    peak = float(np.max(np.abs(trimmed)))
    if peak > 1e-8:
        trimmed = trimmed / peak

    trimmed = np.ascontiguousarray(trimmed, dtype=np.float32)
    duration = float(trimmed.size / sample_rate)

    if duration < MIN_AUDIO_SECONDS:
        raise ValueError(
            f"Audio is too short after trimming ({duration:.3f}s): {audio_path}"
        )
    if duration > MAX_AUDIO_SECONDS:
        raise ValueError(
            f"Audio exceeds the {MAX_AUDIO_SECONDS:.0f}s safety limit: {audio_path}"
        )

    return LoadedAudio(
        waveform=trimmed,
        sample_rate=sample_rate,
        duration_seconds=duration,
    )
