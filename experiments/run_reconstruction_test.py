"""STFT/ISTFT round-trip reconstruction test."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_io import (
    load_audio,
    normalize_audio,
    normalize_audio_for_listening,
    save_audio,
)
from src.plotting import plot_spectrogram, plot_waveform
from src.stft import istft_synthesis, reconstruction_error, stft_analysis
from src.utils import ensure_dir, get_project_root, list_audio_files


def main() -> None:
    root = get_project_root()
    original_dir = root / "data" / "original"
    audio_files = list_audio_files(original_dir)

    input_path = audio_files[0]
    print(f"Loading: {input_path.name}")

    x, sr = load_audio(input_path)
    x = normalize_audio(x)

    n_fft = 1024
    hop_length = 256

    X = stft_analysis(x, n_fft=n_fft, hop_length=hop_length)
    x_hat = istft_synthesis(X, hop_length=hop_length, length=len(x))

    mse, snr_db = reconstruction_error(x, x_hat)
    print(f"Reconstruction MSE: {mse:.6e}")
    print(f"Reconstruction SNR: {snr_db:.2f} dB")

    out_audio = ensure_dir(root / "results" / "audio_examples")
    out_spec = ensure_dir(root / "results" / "spectrograms")

    stem = input_path.stem
    x_hat_listen = normalize_audio_for_listening(x_hat)
    save_audio(out_audio / f"{stem}_reconstructed.wav", x_hat_listen, sr)

    plot_waveform(x, sr, f"Original — {stem}", out_spec / f"{stem}_original_waveform.png")
    plot_waveform(
        x_hat_listen, sr, f"Reconstructed — {stem}",
        out_spec / f"{stem}_reconstructed_waveform.png",
    )
    plot_spectrogram(x, sr, f"Original Spectrogram — {stem}", out_spec / f"{stem}_original_spec.png")
    plot_spectrogram(
        x_hat_listen, sr, f"Reconstructed Spectrogram — {stem}",
        out_spec / f"{stem}_reconstructed_spec.png",
    )

    print(f"Saved reconstructed audio to {out_audio}")
    print(f"Saved spectrograms to {out_spec}")


if __name__ == "__main__":
    main()
