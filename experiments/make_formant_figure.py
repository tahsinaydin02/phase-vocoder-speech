"""Generate the presentation figures for formant-preserving pitch shifting.

Run from the project root:

    python experiments/make_formant_figure.py

Outputs, written next to this script in ``experiments/``:

  - ``formant_envelope.png``     spectral-envelope overlay (original vs. plain
                                 shift vs. formant-preserved)
  - ``formant_spectrograms.png`` three-panel spectrogram comparison

These are styled for slides and are the two figures embedded in the README.
For the full experiment, including saved audio, use
``run_formant_preserving_experiment.py`` instead. Edit the CONFIG block below to
change the input file or the semitone shift.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- locate project root (folder containing src/) and make src importable ----
_here = Path(__file__).resolve()
_root = next((p for p in [_here.parent, *_here.parents] if (p / "src").is_dir()), _here.parent)
sys.path.insert(0, str(_root))

from src.audio_io import load_audio
from src.stft import stft_analysis
from src.pitch_shift import pitch_shift_pv
from src.formant_preserve import pitch_shift_formant_preserving, cepstral_envelope

# ============================ CONFIG ============================
AUDIO_FILE = None       # e.g. "data/original/3536-8226-0001.flac"; None = first file found
SEMITONES = 7           # pitch shift used for the figure (+ up, - down)
METHOD = "pv"           # backend: "pv" or "plpv"
N_FFT = 1024
HOP = 256
LIFTER = 30             # cepstral envelope detail (25-35 good for 16 kHz speech)
SR = 16000
TOP_FRAC = 0.20         # use the loudest 20% of frames (voiced/vowel) for the envelope
# ================================================================

# Presentation palette.
NAVY = "#1B3A5B"; ORANGE = "#B5732B"; GREEN = "#2E7D57"; GRAY = "#6E7B8A"


def pick_audio_file():
    if AUDIO_FILE is not None:
        return Path(AUDIO_FILE)
    data_dir = _root / "data" / "original"
    files = sorted(list(data_dir.glob("*.flac")) + list(data_dir.glob("*.wav")))
    if not files:
        raise FileNotFoundError(f"No audio in {data_dir}. Set AUDIO_FILE in CONFIG.")
    return files[0]


def speech_envelope(sig):
    """Cepstral envelope averaged over the loudest (voiced) frames -> clean formants."""
    S = np.abs(stft_analysis(sig, N_FFT, HOP))           # (frames, freq)
    energy = S.sum(axis=1)
    k = max(1, int(len(energy) * TOP_FRAC))
    idx = np.argsort(energy)[-k:]                        # loudest frames
    mag = S[idx].mean(axis=0)
    return cepstral_envelope(mag, N_FFT, LIFTER)


def to_db(env):
    env = env / env.max()
    return 20.0 * np.log10(np.maximum(env, 1e-3))


def plot_spectrogram(ax, sig, title):
    S = np.abs(stft_analysis(sig, N_FFT, HOP)).T          # (freq, frames)
    db = 20.0 * np.log10(np.maximum(S, 1e-5))
    db -= db.max()
    t = np.arange(S.shape[1]) * HOP / SR
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    ax.pcolormesh(t, f, db, cmap="magma", vmin=-60, vmax=0, shading="auto")
    ax.set_title(title, color=NAVY, fontsize=11)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylim(0, 8000)


def main():
    path = pick_audio_file()
    print(f"Loading: {path}")
    x, sr = load_audio(path, target_sr=SR)

    print(f"Pitch shifting by {SEMITONES:+d} st (method={METHOD}) ...")
    y_plain = pitch_shift_pv(x, sr, SEMITONES, method=METHOD, n_fft=N_FFT, hop_a=HOP)
    y_fp = pitch_shift_formant_preserving(x, sr, SEMITONES, method=METHOD,
                                          n_fft=N_FFT, hop_a=HOP, lifter=LIFTER)

    # ---------- FIGURE 1: spectral-envelope overlay ----------
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    ex, ey, ez = speech_envelope(x), speech_envelope(y_plain), speech_envelope(y_fp)
    band = freqs <= 4500

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.plot(freqs[band], to_db(ex)[band], color=NAVY, lw=2.4, label="Original envelope")
    ax.plot(freqs[band], to_db(ey)[band], color=ORANGE, lw=2.0, ls="--",
            label=f"Plain pitch shift ({SEMITONES:+d} st) \u2014 formants moved")
    ax.plot(freqs[band], to_db(ez)[band], color=GREEN, lw=2.0, ls=":",
            label=f"Formant-preserved ({SEMITONES:+d} st) \u2014 restored")
    ax.set_xlim(0, 4500); ax.set_ylim(-42, 3)
    ax.set_xlabel("Frequency (Hz)", color=NAVY)
    ax.set_ylabel("Spectral envelope (dB)", color=NAVY)
    ax.set_title(f"Formant preservation under a {SEMITONES:+d}-semitone shift",
                 color=NAVY, fontsize=13, pad=10)
    ax.legend(fontsize=10, framealpha=0.9, loc="upper right")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=GRAY)
    fig.tight_layout()
    out1 = _here.parent / "formant_envelope.png"
    fig.savefig(out1, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {out1}")

    # ---------- FIGURE 2: three spectrograms ----------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    plot_spectrogram(axes[0], x, "Original")
    plot_spectrogram(axes[1], y_plain, f"Plain shift ({SEMITONES:+d} st)")
    plot_spectrogram(axes[2], y_fp, f"Formant-preserved ({SEMITONES:+d} st)")
    axes[0].set_ylabel("Frequency (Hz)", fontsize=9)
    out2 = _here.parent / "formant_spectrograms.png"
    fig.savefig(out2, dpi=200)
    plt.close(fig)
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
