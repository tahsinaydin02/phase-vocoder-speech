"""Pitch shifting experiments using baseline and phase-locked phase vocoders."""

import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_io import (
    load_audio,
    normalize_audio,
    normalize_audio_for_listening,
    save_audio,
)
from src.metrics import duration_ratio
from src.pitch_shift import pitch_shift_pv
from src.plotting import plot_spectrogram
from src.utils import ensure_dir, get_project_root, list_audio_files

SEMITONE_SHIFTS = [-7, -4, -2, 2, 4, 7]


def main() -> None:
    root = get_project_root()
    original_dir = root / "data" / "original"
    audio_files = list_audio_files(original_dir)

    out_audio = ensure_dir(root / "results" / "audio_examples")
    out_spec = ensure_dir(root / "results" / "spectrograms")
    out_tables = ensure_dir(root / "results" / "tables")

    rows = []

    for audio_path in tqdm(audio_files, desc="Pitch shift experiments"):
        x, sr = load_audio(audio_path)
        x = normalize_audio(x)
        stem = audio_path.stem

        for semitones in SEMITONE_SHIFTS:
            for method in ("pv", "plpv"):
                y_raw = pitch_shift_pv(x, sr, semitones, method=method)
                y_listen = normalize_audio_for_listening(y_raw)

                sign = "p" if semitones >= 0 else "m"
                out_name = f"{stem}_{method}_pitch_{sign}{abs(semitones)}st.wav"
                save_audio(out_audio / out_name, y_listen, sr)

                spec_name = f"{stem}_{method}_pitch_{sign}{abs(semitones)}st_spec.png"
                plot_spectrogram(
                    y_listen, sr,
                    f"{method.upper()} pitch {semitones:+d} st — {stem}",
                    out_spec / spec_name,
                )

                rows.append({
                    "file": audio_path.name,
                    "method": method,
                    "semitones": semitones,
                    "original_samples": len(x),
                    "processed_samples": len(y_raw),
                    "duration_ratio": duration_ratio(x, y_raw, sr),
                    "original_duration_s": len(x) / sr,
                    "processed_duration_s": len(y_raw) / sr,
                })

    df = pd.DataFrame(rows)
    csv_path = out_tables / "pitch_shift_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(rows)} results to {csv_path}")


if __name__ == "__main__":
    main()
