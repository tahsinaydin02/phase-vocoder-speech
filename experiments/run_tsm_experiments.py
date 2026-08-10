"""Time-scale modification experiments: PV, PLPV, and WSOLA."""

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
from src.phase_locking import phase_locked_vocoder_tsm
from src.phase_vocoder import phase_vocoder_tsm
from src.plotting import plot_spectrogram
from src.utils import ensure_dir, get_project_root, list_audio_files
from src.wsola import wsola_tsm

ALPHA_VALUES = [0.5, 0.75, 1.25, 1.5, 2.0]


def main() -> None:
    root = get_project_root()
    original_dir = root / "data" / "original"
    audio_files = list_audio_files(original_dir)

    out_audio = ensure_dir(root / "results" / "audio_examples")
    out_spec = ensure_dir(root / "results" / "spectrograms")
    out_tables = ensure_dir(root / "results" / "tables")

    rows = []

    for audio_path in tqdm(audio_files, desc="TSM experiments"):
        x, sr = load_audio(audio_path)
        x = normalize_audio(x)
        stem = audio_path.stem

        for alpha in ALPHA_VALUES:
            methods = {
                "pv": phase_vocoder_tsm,
                "plpv": phase_locked_vocoder_tsm,
                "wsola": wsola_tsm,
            }

            for method_name, func in methods.items():
                y_raw = func(x, sr, alpha)
                y_listen = normalize_audio_for_listening(y_raw)

                out_name = f"{stem}_{method_name}_alpha{alpha:.2f}.wav"
                save_audio(out_audio / out_name, y_listen, sr)

                spec_name = f"{stem}_{method_name}_alpha{alpha:.2f}_spec.png"
                plot_spectrogram(
                    y_listen, sr,
                    f"{method_name.upper()} α={alpha} — {stem}",
                    out_spec / spec_name,
                )

                # Duration metrics use raw processor output (length unchanged by listening norm).
                rows.append({
                    "file": audio_path.name,
                    "method": method_name,
                    "alpha": alpha,
                    "original_samples": len(x),
                    "processed_samples": len(y_raw),
                    "duration_ratio": duration_ratio(x, y_raw, sr),
                    "original_duration_s": len(x) / sr,
                    "processed_duration_s": len(y_raw) / sr,
                })

    df = pd.DataFrame(rows)
    csv_path = out_tables / "tsm_duration_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(rows)} results to {csv_path}")


if __name__ == "__main__":
    main()
