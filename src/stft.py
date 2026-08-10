"""Short-time Fourier transform analysis and overlap-add synthesis."""

import numpy as np


def _get_window(window: str, n_fft: int) -> np.ndarray:
    """Return a 1-D analysis/synthesis window."""
    if window == "hann":
        return np.hanning(n_fft).astype(np.float64)
    raise ValueError(f"Unsupported window: {window}")


def stft_analysis(
    x: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 256,
    window: str = "hann",
) -> np.ndarray:
    """
    Compute the complex STFT of *x* using a Hann window.

    Parameters
    ----------
    x : np.ndarray
        Input waveform.
    n_fft : int
        FFT size and frame length.
    hop_length : int
        Hop size between consecutive frames.
    window : str
        Window name (only ``"hann"`` is supported).

    Returns
    -------
    X : np.ndarray, shape (n_frames, n_fft // 2 + 1)
        Complex STFT coefficients.
    """
    x = np.asarray(x, dtype=np.float64)
    win = _get_window(window, n_fft)

    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))

    n_frames = 1 + (len(x) - n_fft) // hop_length
    n_freq = n_fft // 2 + 1
    X = np.zeros((n_frames, n_freq), dtype=np.complex128)

    for m in range(n_frames):
        start = m * hop_length
        frame = x[start : start + n_fft] * win
        X[m] = np.fft.rfft(frame, n=n_fft)

    return X


def istft_synthesis(
    X: np.ndarray,
    hop_length: int = 256,
    window: str = "hann",
    length: int | None = None,
) -> np.ndarray:
    """
    Reconstruct a waveform from STFT coefficients via overlap-add.

    Uses window-squared normalization so that overlapping Hann windows
    sum to unity in the steady-state region.

    Parameters
    ----------
    X : np.ndarray
        Complex STFT, shape ``(n_frames, n_fft // 2 + 1)``.
    hop_length : int
        Synthesis hop size.
    window : str
        Window name (only ``"hann"`` is supported).
    length : int, optional
        Trim or zero-pad output to this length.

    Returns
    -------
    x_hat : np.ndarray
        Reconstructed waveform.
    """
    n_frames, n_freq = X.shape
    n_fft = 2 * (n_freq - 1)
    win = _get_window(window, n_fft)

    out_length = hop_length * (n_frames - 1) + n_fft
    y = np.zeros(out_length, dtype=np.float64)
    win_sum = np.zeros(out_length, dtype=np.float64)

    for m in range(n_frames):
        start = m * hop_length
        frame = np.fft.irfft(X[m], n=n_fft) * win
        y[start : start + n_fft] += frame
        win_sum[start : start + n_fft] += win ** 2

    # Normalize by the accumulated squared window. A *relative* floor is used
    # instead of a tiny absolute one: the Hann window is zero at its endpoints,
    # so ``win_sum`` becomes vanishingly small in the ramp regions at the very
    # start and end of the signal. With only an absolute threshold, dividing the
    # (non-zero, phase-modified) edge frames by a near-zero window sum produces
    # large amplitude spikes at the boundaries when alpha != 1. Flooring at a
    # small fraction of the peak window sum avoids this.
    floor = 1e-2 * np.max(win_sum) if win_sum.size else 0.0
    nonzero = win_sum > floor
    y[nonzero] /= win_sum[nonzero]

    if length is not None:
        if len(y) >= length:
            y = y[:length]
        else:
            y = np.pad(y, (0, length - len(y)))

    return y.astype(np.float32)


def reconstruction_error(x: np.ndarray, x_hat: np.ndarray) -> tuple[float, float]:
    """
    Compute MSE and SNR between *x* and *x_hat* on the overlapping region.

    Returns
    -------
    mse : float
    snr_db : float
    """
    n = min(len(x), len(x_hat))
    x = np.asarray(x[:n], dtype=np.float64)
    x_hat = np.asarray(x_hat[:n], dtype=np.float64)

    err = x - x_hat
    mse = float(np.mean(err ** 2))
    signal_power = float(np.mean(x ** 2))

    if mse < 1e-20:
        snr_db = float("inf")
    elif signal_power < 1e-20:
        snr_db = float("-inf")
    else:
        snr_db = 10.0 * np.log10(signal_power / mse)

    return mse, snr_db
