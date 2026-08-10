"""Classic phase vocoder for time-scale modification."""

import numpy as np

from .stft import istft_synthesis, stft_analysis


def princarg(phase: np.ndarray) -> np.ndarray:
    """
    Wrap phase values to the principal interval ``[-pi, pi]``.

    Equivalent to ``np.angle(np.exp(1j * phase))`` but works on raw phase arrays.
    """
    return (phase + np.pi) % (2.0 * np.pi) - np.pi


def phase_vocoder_tsm(
    x: np.ndarray,
    sr: int,
    alpha: float,
    n_fft: int = 1024,
    hop_a: int = 256,
) -> np.ndarray:
    """
    Time-scale modification using the phase vocoder.

    Stretches or compresses the signal by factor *alpha* without changing pitch.
    ``alpha > 1`` slows the signal; ``alpha < 1`` speeds it up.

    Phase propagation follows the standard instantaneous-frequency method:
    1. Compute phase difference between consecutive analysis frames.
    2. Subtract the expected linear phase advance for bin *k*: ``2*pi*k*hop_a/n_fft``.
    3. Wrap the residual to ``[-pi, pi]`` and convert to true instantaneous frequency.
    4. Accumulate synthesis phase using the synthesis hop ``hop_s = alpha * hop_a``.

    The number of synthesis frames equals the number of analysis frames; only the
    synthesis hop changes, so output duration scales linearly with *alpha*.

    Parameters
    ----------
    x : np.ndarray
        Input waveform.
    sr : int
        Sample rate (unused in core algorithm, kept for API consistency).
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

    phase_s = np.zeros((n_frames, n_bins), dtype=np.float64)
    phase_s[0] = phase_a[0]

    # Propagate phase using instantaneous frequency estimated from analysis frames.
    for m in range(1, n_frames):
        delta_phi = phase_a[m] - phase_a[m - 1]
        true_freq = omega + princarg(delta_phi - expected) / hop_a
        phase_s[m] = phase_s[m - 1] + true_freq * hop_s

    Y = mag * np.exp(1j * phase_s)
    y = istft_synthesis(Y, hop_length=hop_s, length=None)

    return y.astype(np.float32)
