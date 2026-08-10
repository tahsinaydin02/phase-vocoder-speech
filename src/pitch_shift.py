"""Pitch shifting via phase vocoder time-scale modification and resampling."""

import numpy as np
from scipy import signal

from .phase_locking import phase_locked_vocoder_tsm
from .phase_vocoder import phase_vocoder_tsm


def pitch_shift_pv(
    x: np.ndarray,
    sr: int,
    semitones: float,
    method: str = "pv",
    n_fft: int = 1024,
    hop_a: int = 256,
) -> np.ndarray:
    """
    Shift pitch by *semitones* without changing duration.

    Pitch shifting is implemented as:
    1. Time-scale modify by ``alpha = factor`` where ``factor = 2 ** (semitones / 12)``.
    2. Resample the result back to the original length.

    Positive semitones raise pitch (stretch then resample down).
    Negative semitones lower pitch (compress then resample up).

    Parameters
    ----------
    x : np.ndarray
        Input waveform.
    sr : int
        Sample rate.
    semitones : float
        Pitch shift in semitones.
    method : str
        ``"pv"`` for baseline phase vocoder, ``"plpv"`` for phase-locked vocoder.
    n_fft : int
        FFT size passed to the vocoder.
    hop_a : int
        Analysis hop length passed to the vocoder.

    Returns
    -------
    y : np.ndarray
        Pitch-shifted waveform with the same length as *x*.
    """
    factor = 2.0 ** (semitones / 12.0)
    # Use the pitch factor directly as the time-scale factor: an upward shift
    # (factor > 1) first stretches the signal, then resampling back to the
    # original length compresses it, which raises the pitch. (Using 1/factor
    # here would invert the shift direction.)
    alpha = factor

    if method == "pv":
        y_stretched = phase_vocoder_tsm(x, sr, alpha, n_fft=n_fft, hop_a=hop_a)
    elif method == "plpv":
        y_stretched = phase_locked_vocoder_tsm(x, sr, alpha, n_fft=n_fft, hop_a=hop_a)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'pv' or 'plpv'.")

    # Resample back to original length to restore duration.
    y = signal.resample(y_stretched, len(x)).astype(np.float32)
    return y
