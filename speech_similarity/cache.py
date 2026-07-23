from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np


class FeatureCache:
    def __init__(self, cache_dir: str | Path | None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, audio_path: Path, backend_key: str) -> str:
        stat = audio_path.stat()
        payload = {
            "path": str(audio_path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "backend": backend_key,
            "cache_version": 1,
        }
        serialized = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    def get_or_compute(
        self,
        audio_path: Path,
        backend_key: str,
        compute: Callable[[], np.ndarray],
    ) -> np.ndarray:
        if self.cache_dir is None:
            return compute()

        cache_file = self.cache_dir / f"{self._key(audio_path, backend_key)}.npz"
        if cache_file.is_file():
            try:
                with np.load(cache_file, allow_pickle=False) as data:
                    features = data["features"]
                if features.ndim == 2 and features.size > 0:
                    return np.ascontiguousarray(features, dtype=np.float32)
            except Exception:
                cache_file.unlink(missing_ok=True)

        features = compute()
        temporary = cache_file.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, features=features)
        temporary.replace(cache_file)
        return features
