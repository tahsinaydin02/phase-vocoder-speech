"""Matplotlib plotting utilities for waveforms and spectrograms."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .stft import stft_analysis


def plot_waveform(
    x: np.ndarray,
    sr: int,
    title: str,
    save_path: str | Path,
) -> None:
    """
    Plot and save a waveform as a PNG figure.

    Parameters
    ----------
    x : np.ndarray
        Waveform samples.
    sr : int
        Sample rate.
    title : str
        Plot title.
    save_path : str or Path
        Output PNG path.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    t = np.arange(len(x)) / sr
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, x, linewidth=0.5, color="steelblue")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.set_xlim(0, t[-1] if len(t) > 0 else 1)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_spectrogram(
    x: np.ndarray,
    sr: int,
    title: str,
    save_path: str | Path,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> None:
    """
    Plot and save a dB-scale spectrogram as a PNG figure.

    Uses the project's STFT implementation for consistency with processing.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    X = stft_analysis(x, n_fft=n_fft, hop_length=hop_length)
    mag_db = 20.0 * np.log10(np.abs(X.T) + 1e-10)

    n_frames = X.shape[0]
    times = np.arange(n_frames) * hop_length / sr
    freqs = np.arange(X.shape[1]) * sr / n_fft

    fig, ax = plt.subplots(figsize=(10, 4))
    extent = [times[0], times[-1] if len(times) > 1 else 1.0, freqs[0], freqs[-1]]
    im = ax.imshow(
        mag_db,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="magma",
        vmin=np.max(mag_db) - 80,
        vmax=np.max(mag_db),
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Magnitude (dB)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
