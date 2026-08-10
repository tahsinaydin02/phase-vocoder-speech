"""Generate comparison figures for the project report."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_io import load_audio, normalize_audio, normalize_audio_for_listening
from src.phase_locking import phase_locked_vocoder_tsm
from src.phase_vocoder import phase_vocoder_tsm
from src.pitch_shift import pitch_shift_pv
from src.plotting import plot_spectrogram
from src.stft import stft_analysis
from src.utils import ensure_dir, get_project_root, list_audio_files
from src.wsola import wsola_tsm


def _spec_db(x, sr, n_fft=1024, hop_length=256):
    X = stft_analysis(x, n_fft=n_fft, hop_length=hop_length)
    mag_db = 20.0 * np.log10(np.abs(X.T) + 1e-10)
    n_frames = X.shape[0]
    times = np.arange(n_frames) * hop_length / sr
    freqs = np.arange(X.shape[1]) * sr / n_fft
    return mag_db, times, freqs


def _plot_panel(ax, mag_db, times, freqs, title):
    extent = [times[0], times[-1] if len(times) > 1 else 1.0, freqs[0], freqs[-1]]
    vmax = np.max(mag_db)
    im = ax.imshow(
        mag_db,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="magma",
        vmin=vmax - 80,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("Hz")
    return im


def main() -> None:
    root = get_project_root()
    original_dir = root / "data" / "original"
    audio_files = list_audio_files(original_dir)

    input_path = audio_files[0]
    x, sr = load_audio(input_path)
    x = normalize_audio(x)
    stem = input_path.stem

    alpha = 1.5
    # Listening normalization for report spectrograms only (algorithms stay raw).
    y_pv = normalize_audio_for_listening(phase_vocoder_tsm(x, sr, alpha))
    y_plpv = normalize_audio_for_listening(phase_locked_vocoder_tsm(x, sr, alpha))
    y_wsola = normalize_audio_for_listening(wsola_tsm(x, sr, alpha))
    y_pitch_up = normalize_audio_for_listening(pitch_shift_pv(x, sr, 4, method="pv"))
    y_pitch_down = normalize_audio_for_listening(pitch_shift_pv(x, sr, -4, method="pv"))

    panels = [
        (x, "Original"),
        (y_pv, f"PV α={alpha}"),
        (y_plpv, f"PLPV α={alpha}"),
        (y_wsola, f"WSOLA α={alpha}"),
        (y_pitch_up, "Pitch +4 st (PV)"),
        (y_pitch_down, "Pitch −4 st (PV)"),
    ]

    out_dir = ensure_dir(root / "results" / "spectrograms")
    out_path = out_dir / f"{stem}_report_comparison.png"

    # constrained_layout docks the figure-level colorbar on the right. It is
    # mutually exclusive with tight_layout(), so tight_layout() must not be
    # called anywhere in this figure — mixing the two misplaces the colorbar.
    fig, axes = plt.subplots(
        3, 2, figsize=(14, 10), sharex=True, constrained_layout=True
    )
    axes = axes.ravel()

    last_im = None
    for ax, (signal, title) in zip(axes, panels):
        mag_db, times, freqs = _spec_db(signal, sr)
        last_im = _plot_panel(ax, mag_db, times, freqs, title)

    for ax in axes[4:]:
        ax.set_xlabel("Time (s)")

    fig.suptitle(f"Phase Vocoder Comparison — {stem}", fontsize=13)
    if last_im is not None:
        # Steal space from all panels; constrained_layout docks it on the right.
        fig.colorbar(
            last_im,
            ax=axes.tolist(),
            label="Magnitude (dB)",
            shrink=0.8,
        )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Also save individual report spectrograms.
    report_specs = [
        (x, "original"),
        (y_pv, "pv_alpha1.5"),
        (y_plpv, "plpv_alpha1.5"),
        (y_wsola, "wsola_alpha1.5"),
        (y_pitch_up, "pitch_plus4"),
        (y_pitch_down, "pitch_minus4"),
    ]
    for signal, label in report_specs:
        plot_spectrogram(
            signal, sr,
            f"{label} — {stem}",
            out_dir / f"{stem}_report_{label}.png",
        )

    print(f"Saved comparison figure to {out_path}")


if __name__ == "__main__":
    main()
