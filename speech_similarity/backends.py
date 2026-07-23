from __future__ import annotations

from abc import ABC, abstractmethod

import librosa
import numpy as np

from .audio import LoadedAudio


class FeatureBackend(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    def cache_key(self) -> str:
        return self.name

    @abstractmethod
    def extract(self, audio: LoadedAudio) -> np.ndarray:
        """Return a float32 matrix shaped [frames, feature_dimensions]."""
        raise NotImplementedError


def _row_l2_normalize(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-8)


class MFCCBackend(FeatureBackend):
    def __init__(
        self,
        n_mfcc: int = 20,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
    ) -> None:
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

    @property
    def name(self) -> str:
        return (
            f"mfcc:n_mfcc={self.n_mfcc}:hop={self.hop_length}:"
            f"win={self.win_length}"
        )

    def extract(self, audio: LoadedAudio) -> np.ndarray:
        mfcc = librosa.feature.mfcc(
            y=audio.waveform,
            sr=audio.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
        )

        delta = librosa.feature.delta(mfcc, order=1, mode="nearest")
        delta2 = librosa.feature.delta(mfcc, order=2, mode="nearest")
        features = np.vstack([mfcc, delta, delta2]).T.astype(np.float32)

        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True)
        features = (features - mean) / np.maximum(std, 1e-5)

        return np.ascontiguousarray(_row_l2_normalize(features), dtype=np.float32)


class WavLMBackend(FeatureBackend):
    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus",
        layer: int = 6,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.layer = layer
        self.requested_device = device

        try:
            import torch
            from transformers import AutoFeatureExtractor, WavLMModel
        except ImportError as exc:
            raise RuntimeError(
                "WavLM requires torch and transformers. "
                "Install them with: pip install -r requirements.txt"
            ) from exc

        self._torch = torch
        self.device = self._resolve_device(device)

        try:
            self.processor = AutoFeatureExtractor.from_pretrained(model_name)
            self.model = WavLMModel.from_pretrained(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load WavLM model '{model_name}'. "
                "The first run requires internet access, unless the model is cached. "
                f"Original error: {exc}"
            ) from exc

        self.model.to(self.device)
        self.model.eval()

        available_layers = int(self.model.config.num_hidden_layers)
        if not 0 <= layer <= available_layers:
            raise ValueError(
                f"--layer must be between 0 and {available_layers} "
                f"for model {model_name}; received {layer}."
            )

    def _resolve_device(self, requested: str) -> str:
        torch = self._torch
        if requested == "auto":
            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
            return "cpu"

        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if requested == "mps":
            mps = getattr(torch.backends, "mps", None)
            if mps is None or not mps.is_available():
                raise RuntimeError("MPS was requested but is not available.")
        return requested

    @property
    def name(self) -> str:
        return f"wavlm:{self.model_name}:layer={self.layer}"

    @property
    def cache_key(self) -> str:
        return self.name

    def extract(self, audio: LoadedAudio) -> np.ndarray:
        torch = self._torch

        inputs = self.processor(
            audio.waveform,
            sampling_rate=audio.sample_rate,
            return_tensors="pt",
        )
        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            output = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
            )
            features = output.hidden_states[self.layer][0]

        features = features.detach().float().cpu().numpy().astype(np.float32)

        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True)
        features = (features - mean) / np.maximum(std, 1e-5)
        features = _row_l2_normalize(features)

        return np.ascontiguousarray(features, dtype=np.float32)
