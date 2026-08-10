"""Evaluation metrics for speech modification experiments."""

import numpy as np


def duration_ratio(original: np.ndarray, processed: np.ndarray, sr: int) -> float:
    """
    Return the ratio of processed duration to original duration.

    Both arrays are assumed to share the same sample rate *sr*.
    """
    del sr
    if len(original) == 0:
        return float("nan")
    return len(processed) / len(original)


def _align_signals(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Truncate two signals to equal length for comparison."""
    n = min(len(x), len(y))
    return np.asarray(x[:n], dtype=np.float64), np.asarray(y[:n], dtype=np.float64)


def mse_aligned(x: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error between equal-length (truncated) signals."""
    x, y = _align_signals(x, y)
    if len(x) == 0:
        return float("nan")
    return float(np.mean((x - y) ** 2))


def snr_aligned(x: np.ndarray, y: np.ndarray) -> float:
    """
    Signal-to-noise ratio in dB treating ``y - x`` as noise.

    Returns ``inf`` for identical signals.
    """
    x, y = _align_signals(x, y)
    if len(x) == 0:
        return float("nan")

    err = x - y
    mse = np.mean(err ** 2)
    signal_power = np.mean(x ** 2)

    if mse < 1e-20:
        return float("inf")
    if signal_power < 1e-20:
        return float("-inf")
    return float(10.0 * np.log10(signal_power / mse))


def simple_energy_envelope(
    x: np.ndarray,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """
    Compute a simple RMS energy envelope using overlapping frames.

    Returns one energy value per frame.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) < frame_length:
        return np.array([np.sqrt(np.mean(x ** 2))], dtype=np.float64)

    n_frames = 1 + (len(x) - frame_length) // hop_length
    envelope = np.zeros(n_frames, dtype=np.float64)
    for m in range(n_frames):
        start = m * hop_length
        frame = x[start : start + frame_length]
        envelope[m] = np.sqrt(np.mean(frame ** 2))
    return envelope


def compute_stoi(x: np.ndarray, y: np.ndarray, sr: int) -> float | None:
    """
    Compute STOI if ``pystoi`` is installed and signals have equal length.

    Returns ``None`` if the package is unavailable or lengths differ.
    """
    if len(x) != len(y):
        return None
    try:
        from pystoi import stoi
    except ImportError:
        return None
    return float(stoi(x, y, sr, extended=False))


def compute_pesq(x: np.ndarray, y: np.ndarray, sr: int) -> float | None:
    """
    Compute wideband PESQ if ``pesq`` is installed.

    Requires 16 kHz signals of equal length. Returns ``None`` otherwise.
    """
    if len(x) != len(y) or sr != 16000:
        return None
    try:
        from pesq import pesq
    except ImportError:
        return None
    return float(pesq(sr, x, y, "wb"))
