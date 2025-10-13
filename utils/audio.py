import base64
import io
from typing import Optional

import librosa
import numpy as np
import requests


TARGET_SR = 24000


def ensure_24khz_mono_float32(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio is None:
        return None  # type: ignore[return-value]
    if audio.ndim > 1:
        # mixdown to mono
        audio = np.mean(audio, axis=0)
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    return audio


def load_audio_from_url(url: str) -> Optional[np.ndarray]:
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = io.BytesIO(resp.content)
        audio, sr = librosa.load(data, sr=None, mono=False)
        return ensure_24khz_mono_float32(audio, sr)
    except Exception:
        return None


def load_audio_from_base64(b64: str) -> Optional[np.ndarray]:
    try:
        raw = base64.b64decode(b64)
        data = io.BytesIO(raw)
        audio, sr = librosa.load(data, sr=None, mono=False)
        return ensure_24khz_mono_float32(audio, sr)
    except Exception:
        return None


