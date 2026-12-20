from pathlib import Path
import librosa
import numpy as np


def load_audio_mono_16k(file_path: str | Path):
    audio, sr = librosa.load(str(file_path), sr=16000, mono=True)
    return audio, sr


def peak_normalize(audio: np.ndarray, peak: float = 0.99) -> np.ndarray:
    max_val = np.max(np.abs(audio))
    if max_val == 0:
        return audio
    return (audio / max_val) * peak


def get_metadata(audio: np.ndarray, sr: int) -> dict:
    return {
        "sample_rate": sr,
        "duration_sec": round(len(audio) / sr, 3),
        "samples": len(audio),
    }
