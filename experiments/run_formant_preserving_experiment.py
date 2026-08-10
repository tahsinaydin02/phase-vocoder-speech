#!/usr/bin/env python3
"""Formant-preserving pitch shift experiment.

Usage (from project root):
    python experiments/run_formant_preserving_experiment.py --input data/original/xxx.flac --semitones 7
"""

import argparse
import sys
from pathlib import Path

_current_file = Path(__file__).resolve()
_project_root = _current_file.parent.parent   # experiments/ -> project root
sys.path.insert(0, str(_project_root))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.audio_io import load_audio, save_audio, normalize_audio_for_listening
from src.pitch_shift import pitch_shift_pv
from src.formant_preserve import pitch_shift_formant_preserving, cepstral_envelope
from src.stft import stft_analysis
from src.utils import ensure_dir


def spectral_envelope(sig, n_fft=1024, hop=256, lifter=30, top_frac=0.20):
    """Average cepstral envelope over the loudest frames (voiced regions)."""
    S = np.abs(stft_analysis(sig, n_fft, hop))
    energy = S.sum(axis=1)
    k = max(1, int(len(energy) * top_frac))
    idx = np.argsort(energy)[-k:]
    mag = S[idx].mean(axis=0)
    return cepstral_envelope(mag, n_fft, lifter)


def plot_envelope_comparison(orig_env, plain_env, fp_env, freqs, semitones, save_path):
    """Overlay the three spectral envelopes."""
    def to_db(env):
        env = env / env.max()
        return 20.0 * np.log10(np.maximum(env, 1e-3))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(freqs, to_db(orig_env), color="#1B3A5B", lw=2.4, label="Original envelope")
    ax.plot(freqs, to_db(plain_env), color="#B5732B", lw=2.0, ls="--",
            label=f"Plain pitch shift ({semitones:+d} st)")
    ax.plot(freqs, to_db(fp_env), color="#2E7D57", lw=2.0, ls=":",
            label=f"Formant-preserved ({semitones:+d} st)")
    ax.set_xlim(0, 5000)
    ax.set_ylim(-45, 3)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Spectral envelope (dB)")
    ax.set_title(f"Formant preservation under a {semitones:+d}-semitone shift")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_spectrograms_side_by_side(orig, plain, fp, sr, semitones, save_path,
                                   n_fft=1024, hop=256):
    """Three-panel spectrogram comparison."""
    def compute_spec(x):
        X = np.abs(stft_analysis(x, n_fft, hop)).T
        db = 20.0 * np.log10(np.maximum(X, 1e-5))
        db -= db.max()
        return db

    spec_orig = compute_spec(orig)
    spec_plain = compute_spec(plain)
    spec_fp = compute_spec(fp)

    times = np.arange(spec_orig.shape[1]) * hop / sr
    freqs = np.fft.rfftfreq(n_fft, 1/sr)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    titles = ["Original", f"Plain shift ({semitones:+d} st)", f"Formant-preserved ({semitones:+d} st)"]
    for ax, spec, title in zip(axes, [spec_orig, spec_plain, spec_fp], titles):
        im = ax.imshow(spec, aspect="auto", origin="lower",
                       extent=[times[0], times[-1], freqs[0], freqs[-1]],
                       cmap="magma", vmin=-60, vmax=0)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        if ax == axes[0]:
            ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=axes, label="Magnitude (dB)", shrink=0.7)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", type=str, required=True,
                        help="Input audio file (.flac or .wav)")
    parser.add_argument("--semitones", "-s", type=float, default=7.0,
                        help="Pitch shift in semitones (positive = up). Default: +7")
    parser.add_argument("--method", "-m", type=str, default="pv",
                        choices=["pv", "plpv"], help="Vocoder backend")
    parser.add_argument("--n_fft", type=int, default=1024)
    parser.add_argument("--hop", type=int, default=256)
    parser.add_argument("--lifter", type=int, default=30,
                        help="Cepstral lifter order (envelope smoothness)")
    args = parser.parse_args()

    # Load
    print(f"Loading: {args.input}")
    x, sr = load_audio(args.input, target_sr=16000)
    stem = Path(args.input).stem

    # Output directories
    out_root = _project_root / "results" / "formant_experiment"
    ensure_dir(out_root)
    audio_dir = ensure_dir(out_root / "audio")
    spec_dir = ensure_dir(out_root / "spectrograms")
    fig_dir = ensure_dir(out_root / "figures")

    # Process
    print(f"Plain pitch shift ({args.semitones:+g} st, method={args.method})...")
    y_plain = pitch_shift_pv(x, sr, args.semitones, method=args.method,
                             n_fft=args.n_fft, hop_a=args.hop)
    print("Formant-preserving pitch shift...")
    y_fp = pitch_shift_formant_preserving(x, sr, args.semitones, method=args.method,
                                          n_fft=args.n_fft, hop_a=args.hop,
                                          lifter=args.lifter)

    # Save listening copies (loudness normalised)
    y_plain_listen = normalize_audio_for_listening(y_plain)
    y_fp_listen = normalize_audio_for_listening(y_fp)
    save_audio(audio_dir / f"{stem}_plain_{args.semitones:+.1f}st.wav", y_plain_listen, sr)
    save_audio(audio_dir / f"{stem}_formant_preserved_{args.semitones:+.1f}st.wav", y_fp_listen, sr)
    print(f"Saved audio to {audio_dir}")

    # Spectrograms
    plot_spectrograms_side_by_side(x, y_plain_listen, y_fp_listen, sr, args.semitones,
                                   spec_dir / f"{stem}_spec_comparison_{args.semitones:+.1f}st.png",
                                   n_fft=args.n_fft, hop=args.hop)
    print(f"Saved spectrogram comparison to {spec_dir}")

    # Spectral envelope comparison
    freqs = np.fft.rfftfreq(args.n_fft, 1/sr)
    env_orig = spectral_envelope(x, args.n_fft, args.hop, args.lifter)
    env_plain = spectral_envelope(y_plain, args.n_fft, args.hop, args.lifter)
    env_fp = spectral_envelope(y_fp, args.n_fft, args.hop, args.lifter)
    plot_envelope_comparison(env_orig, env_plain, env_fp, freqs, args.semitones,
                             fig_dir / f"{stem}_envelope_{args.semitones:+.1f}st.png")
    print(f"Saved envelope figure to {fig_dir}")

    print("Done.")


if __name__ == "__main__":
    main()