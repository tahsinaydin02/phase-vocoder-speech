"""Audio loading, saving, and normalization utilities."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal


def load_audio(path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """
    Load a ``.flac`` or ``.wav`` file and return a mono float32 waveform.

    Parameters
    ----------
    path : str or Path
        Path to the audio file.
    target_sr : int
        Target sample rate. The signal is resampled if the file rate differs.

    Returns
    -------
    x : np.ndarray
        Mono waveform in float32.
    sr : int
        Sample rate (``target_sr`` after resampling).
    """
    path = Path(path)
    x, sr = sf.read(str(path), always_2d=False)

    if x.ndim > 1:
        x = np.mean(x, axis=1)

    x = x.astype(np.float32)

    if sr != target_sr:
        num_samples = int(round(len(x) * target_sr / sr))
        x = signal.resample(x, num_samples).astype(np.float32)
        sr = target_sr

    return x, sr


def save_audio(path, x: np.ndarray, sr: int) -> None:
    """
    Save a waveform as a ``.wav`` file.

    Parameters
    ----------
    path : str or Path
        Output path (``.wav`` recommended).
    x : np.ndarray
        Waveform to save.
    sr : int
        Sample rate.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), sr)


def normalize_audio(x: np.ndarray, peak: float = 0.99) -> np.ndarray:
    """
    Peak-normalize *x* so that ``max(abs(x)) == peak``.

    Returns a copy; silent signals are returned unchanged.
    """
    x = np.asarray(x, dtype=np.float32)
    max_val = np.max(np.abs(x))
    if max_val < 1e-12:
        return x.copy()
    return (x / max_val * peak).astype(np.float32)


def normalize_audio_for_listening(
    y: np.ndarray,
    target_rms: float = 0.08,
    peak_limit: float = 0.99,
) -> np.ndarray:
    """
    Normalize algorithm output for saved listening examples (WAV files).

    Unlike :func:`normalize_audio`, this scales by RMS first so the main signal
    body stays audible when occasional large spikes are present (e.g. simplified
    PLPV). If the peak still exceeds ``peak_limit``, a mild ``tanh`` soft clip
    limits only outliers instead of dividing the whole waveform (which would
    silence the speech body when one spike is huge).

    Does not change sample count — safe for duration-ratio tables computed on
    the raw waveform before calling this function.

    Parameters
    ----------
    y : np.ndarray
        Raw processor output.
    target_rms : float
        Desired RMS level after normalization.
    peak_limit : float
        Maximum absolute sample value.

    Returns
    -------
    np.ndarray
        float32 copy suitable for :func:`save_audio`.
    """
    y = np.asarray(y, dtype=np.float64)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    rms = float(np.sqrt(np.mean(y**2)))
    if rms < 1e-12:
        return y.astype(np.float32)

    # RMS scaling brings the speech body to a comfortable listening level.
    y = y * (target_rms / rms)

    # Soft-limit outliers so a few PLPV spikes are not amplified by global
    # peak scaling (which would silence the rest of the waveform).
    peak = float(np.max(np.abs(y)))
    if peak > peak_limit:
        y = np.tanh(y / peak_limit) * peak_limit

    return y.astype(np.float32)
