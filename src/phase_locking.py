"""Simplified identity phase-locking phase vocoder for time-scale modification."""

import numpy as np

from .phase_vocoder import princarg
from .stft import istft_synthesis, stft_analysis


def _find_spectral_peaks(magnitude_frame: np.ndarray, min_distance: int = 3) -> np.ndarray:
    """
    Detect local spectral peaks in a single magnitude frame.

    A bin is a peak if its magnitude exceeds both neighbors and a small
    relative threshold. Peaks closer than ``min_distance`` bins are suppressed
    by keeping the stronger one.
    """
    mag = np.asarray(magnitude_frame, dtype=np.float64)
    n_bins = len(mag)
    threshold = 0.05 * np.max(mag) if np.max(mag) > 0 else 0.0

    candidates = []
    for k in range(1, n_bins - 1):
        if mag[k] >= threshold and mag[k] >= mag[k - 1] and mag[k] >= mag[k + 1]:
            candidates.append(k)

    if not candidates:
        return np.array([int(np.argmax(mag))], dtype=int)

    candidates = sorted(candidates, key=lambda k: mag[k], reverse=True)
    selected = []
    for k in candidates:
        if all(abs(k - s) >= min_distance for s in selected):
            selected.append(k)
    return np.array(sorted(selected), dtype=int)


def _assign_bins_to_peaks(n_bins: int, peaks: np.ndarray) -> np.ndarray:
    """Assign each frequency bin to the index of its nearest spectral peak."""
    peak_indices = np.zeros(n_bins, dtype=int)
    for k in range(n_bins):
        peak_indices[k] = int(np.argmin(np.abs(peaks - k)))
    return peak_indices


def phase_locked_vocoder_tsm(
    x: np.ndarray,
    sr: int,
    alpha: float,
    n_fft: int = 1024,
    hop_a: int = 256,
) -> np.ndarray:
    """
    Time-scale modification with simplified identity phase locking.

    A baseline phase-vocoder propagation is computed for all bins. At each
    frame, spectral peaks are detected and every bin inherits the baseline
    synthesis phase of its assigned peak plus the *current-frame* analysis
    phase offset relative to that peak. This preserves partial structure within
    each peak region and avoids the destructive cancellation caused by copying
    a single flat phase to all locked bins.

    Parameters
    ----------
    x : np.ndarray
        Input waveform.
    sr : int
        Sample rate (unused, kept for API consistency).
    alpha : float
        Time-stretch factor.
    n_fft : int
        FFT size.
    hop_a : int
        Analysis hop length.

    Returns
    -------
    y : np.ndarray
        Time-scaled waveform.
    """
    del sr

    hop_s = max(1, int(round(alpha * hop_a)))
    X = stft_analysis(x, n_fft=n_fft, hop_length=hop_a)
    mag = np.abs(X)
    phase_a = np.angle(X)

    n_frames, n_bins = mag.shape
    omega = 2.0 * np.pi * np.arange(n_bins) / n_fft
    expected = omega * hop_a

    # Baseline phase vocoder propagation (used at peaks and as fallback).
    phase_pv = np.zeros((n_frames, n_bins), dtype=np.float64)
    phase_pv[0] = phase_a[0]
    for m in range(1, n_frames):
        delta_phi = phase_a[m] - phase_a[m - 1]
        true_freq = omega + princarg(delta_phi - expected) / hop_a
        phase_pv[m] = phase_pv[m - 1] + true_freq * hop_s

    # Identity phase locking: keep analysis-frame offset relative to assigned peak.
    phase_s = np.zeros((n_frames, n_bins), dtype=np.float64)
    phase_s[0] = phase_a[0]

    for m in range(1, n_frames):
        peaks = _find_spectral_peaks(mag[m])
        if len(peaks) == 0:
            phase_s[m] = phase_pv[m]
            continue

        pmap = _assign_bins_to_peaks(n_bins, peaks)
        for k in range(n_bins):
            peak_bin = int(peaks[pmap[k]])
            offset = princarg(phase_a[m, k] - phase_a[m, peak_bin])
            phase_s[m, k] = phase_pv[m, peak_bin] + offset

    if not np.isfinite(phase_s).all():
        raise ValueError("Non-finite synthesis phase in phase-locked vocoder.")

    Y = mag * np.exp(1j * phase_s)
    y = istft_synthesis(Y, hop_length=hop_s, length=None)
    return y.astype(np.float32)
