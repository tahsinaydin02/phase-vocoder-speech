"""Formant-preserving pitch shifting via cepstral spectral-envelope correction."""
import numpy as np
from scipy import signal
from .stft import stft_analysis, istft_synthesis
from .pitch_shift import pitch_shift_pv


def cepstral_envelope(mag: np.ndarray, n_fft: int, lifter: int = 30) -> np.ndarray:
    """Smooth spectral envelope of a magnitude spectrum via low-quefrency liftering.

    mag : magnitude spectrum, length n_fft//2 + 1.
    lifter : number of low-quefrency cepstral coefficients kept (≈ envelope detail).
    """
    log_mag = np.log(np.maximum(mag, 1e-8))
    cep = np.fft.irfft(log_mag, n=n_fft)          # real cepstrum (length n_fft)
    win = np.zeros(n_fft)
    win[:lifter] = 1.0                            # keep low quefrency ...
    win[-(lifter - 1):] = 1.0                     # ... and its symmetric tail
    env_log = np.fft.rfft(cep * win, n=n_fft).real
    return np.exp(env_log)


def correct_formants(x: np.ndarray, y: np.ndarray, n_fft: int = 1024,
                     hop_length: int = 256, lifter: int = 30) -> np.ndarray:
    """Re-impose x's spectral envelope onto the pitch-shifted signal y.

    x : original signal.  y : pitch-shifted signal (same length, duration restored).
    Returns y with formants moved back to x's positions; harmonics untouched.
    """
    X = stft_analysis(x, n_fft, hop_length)
    Y = stft_analysis(y, n_fft, hop_length)
    M = min(len(X), len(Y))
    Yc = Y[:M].copy()
    for m in range(M):
        env_x = cepstral_envelope(np.abs(X[m]), n_fft, lifter)   # target envelope
        env_y = cepstral_envelope(np.abs(Y[m]), n_fft, lifter)   # shifted envelope
        gain = np.clip(env_x / (env_y + 1e-8), 0.1, 10.0)        # safety clip
        Yc[m] = Y[m] * gain
    return istft_synthesis(Yc, hop_length, length=len(y))


def pitch_shift_formant_preserving(x, sr, semitones, method="pv",
                                   n_fft=1024, hop_a=256, lifter=30):
    """Pitch shift that keeps the formants (timbre) fixed.

    Standard resample-based pitch shift, then a cepstral envelope correction.
    """
    y = pitch_shift_pv(x, sr, semitones, method=method, n_fft=n_fft, hop_a=hop_a)
    return correct_formants(x, y, n_fft=n_fft, hop_length=hop_a, lifter=lifter)
