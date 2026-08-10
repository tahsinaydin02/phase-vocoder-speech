"""
Phase vocoder speech modification — interactive Streamlit demo.

Run from project root: streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Project root on path for src imports.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_io import (
    load_audio,
    normalize_audio,
    normalize_audio_for_listening,
    save_audio,
)
from src.phase_locking import phase_locked_vocoder_tsm
from src.phase_vocoder import phase_vocoder_tsm
from src.pitch_shift import pitch_shift_pv
from src.stft import stft_analysis
from src.wsola import wsola_tsm

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
ORIGINAL_DIR = PROJECT_ROOT / "data" / "original"
UPLOAD_DIR = PROJECT_ROOT / "results" / "app_outputs" / "uploads"
OUTPUT_DIR = PROJECT_ROOT / "results" / "app_outputs"

N_FFT = 1024
HOP_LENGTH = 256


def _list_project_audio() -> list[Path]:
    if not ORIGINAL_DIR.is_dir():
        return []
    files = [
        p
        for p in sorted(ORIGINAL_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def _sanitize_audio(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y.astype(np.float32)


def _amp_stats(y: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y, dtype=np.float64)
    if len(y) == 0:
        return 0.0, 0.0
    return float(np.max(np.abs(y))), float(np.sqrt(np.mean(y**2)))


def plot_spectrogram_figure(y: np.ndarray, sr: int, title: str) -> plt.Figure:
    """Return a matplotlib figure with a dB STFT spectrogram."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 1:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.set_title(title)
        ax.text(0.5, 0.5, "No audio", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        fig.tight_layout()
        return fig

    X = stft_analysis(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag_db = 20.0 * np.log10(np.abs(X.T) + 1e-10)
    n_frames = X.shape[0]
    times = np.arange(n_frames) * HOP_LENGTH / sr
    freqs = np.arange(X.shape[1]) * sr / N_FFT

    fig, ax = plt.subplots(figsize=(6, 3.5))
    t_end = times[-1] if len(times) > 1 else max(len(y) / sr, 1e-3)
    extent = [times[0], t_end, freqs[0], freqs[-1]]
    vmax = float(np.max(mag_db))
    im = ax.imshow(
        mag_db,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="magma",
        vmin=vmax - 80,
        vmax=vmax,
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Magnitude (dB)")
    fig.tight_layout()
    return fig


def _run_tsm(x: np.ndarray, sr: int, method_label: str, alpha: float) -> np.ndarray:
    if method_label == "Baseline Phase Vocoder":
        return phase_vocoder_tsm(x, sr, alpha)
    if method_label == "Phase-Locked Phase Vocoder":
        return phase_locked_vocoder_tsm(x, sr, alpha)
    if method_label == "WSOLA":
        return wsola_tsm(x, sr, alpha)
    raise ValueError(f"Unknown TSM method: {method_label}")


def _run_pitch(x: np.ndarray, sr: int, method_label: str, semitones: int) -> np.ndarray:
    method_key = "pv" if method_label == "Baseline Phase Vocoder" else "plpv"
    return pitch_shift_pv(x, sr, float(semitones), method=method_key)


def _output_filename(
    task: str,
    method_label: str,
    alpha: float | None,
    semitones: int | None,
) -> str:
    if task == "Time-Scale Modification":
        tag = {
            "Baseline Phase Vocoder": "pv",
            "Phase-Locked Phase Vocoder": "plpv",
            "WSOLA": "wsola",
        }[method_label]
        return f"app_tsm_{tag}_alpha_{alpha:.2f}.wav"
    tag = "pv" if method_label == "Baseline Phase Vocoder" else "plpv"
    sign = "plus" if semitones >= 0 else "minus"
    return f"app_pitch_{tag}_{sign}_{abs(semitones)}st.wav"


def _load_input_audio(
    input_mode: str,
    selected_name: str | None,
    uploaded_file,
    mic_recording=None,
) -> tuple[np.ndarray, int, str] | None:
    """Load and peak-normalize input. Returns (x, sr, display_name) or None."""
    try:
        if input_mode == "Existing project audio":
            if not selected_name:
                st.error("Select an audio file from the project folder.")
                return None
            path = ORIGINAL_DIR / selected_name
            if not path.is_file():
                st.error(f"File not found: {path}")
                return None
            x, sr = load_audio(path)
            return normalize_audio(x), sr, selected_name

        if input_mode == "Record from microphone":
            if mic_recording is None:
                st.info("Use the microphone widget in the sidebar to record a clip.")
                return None
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            mic_path = UPLOAD_DIR / "mic_recording.wav"
            mic_path.write_bytes(mic_recording.getvalue())
            x, sr = load_audio(mic_path)
            if len(x) == 0:
                st.error("Recording is empty. Try recording again.")
                return None
            return normalize_audio(x), sr, "Microphone recording"

        if uploaded_file is None:
            st.error("Upload an audio file or switch to project audio.")
            return None

        suffix = Path(uploaded_file.name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            st.error(
                f"Unsupported extension '{suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
            return None

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        upload_path = UPLOAD_DIR / uploaded_file.name
        upload_path.write_bytes(uploaded_file.getvalue())
        x, sr = load_audio(upload_path)
        return normalize_audio(x), sr, uploaded_file.name

    except Exception as exc:
        st.error(f"Failed to load audio: {exc}")
        return None


def main() -> None:
    st.set_page_config(
        page_title="Phase Vocoder Speech Demo",
        layout="wide",
    )

    st.title("Phase Vocoder Speech Demo")
    st.subheader("Time-Scale and Pitch Modification of Speech")
    st.markdown(
        "Baseline phase vocoder, phase-locked phase vocoder, WSOLA, and "
        "pitch shifting — all implemented from scratch in NumPy/SciPy."
    )

    # --- Sidebar ---
    st.sidebar.header("Settings")

    input_mode = st.sidebar.radio(
        "Input source",
        ["Existing project audio", "Upload new audio", "Record from microphone"],
        index=0,
    )

    selected_name: str | None = None
    uploaded_file = None
    mic_recording = None

    if input_mode == "Existing project audio":
        project_files = _list_project_audio()
        if not project_files:
            st.sidebar.warning(
                f"No audio files found in `{ORIGINAL_DIR.relative_to(PROJECT_ROOT)}`. "
                "Add .wav or .flac files to use project audio."
            )
        else:
            selected_name = st.sidebar.selectbox(
                "Project audio file",
                options=[p.name for p in project_files],
            )
    elif input_mode == "Upload new audio":
        uploaded_file = st.sidebar.file_uploader(
            "Upload audio",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        )
    else:
        if not hasattr(st, "audio_input"):
            st.sidebar.error(
                "Microphone recording needs Streamlit ≥ 1.40. "
                "Upgrade with: pip install --upgrade streamlit"
            )
        else:
            mic_recording = st.sidebar.audio_input("Record from your microphone")
            st.sidebar.caption(
                "Allow microphone access in your browser, press record, "
                "then stop. The clip is resampled to 16 kHz mono automatically."
            )

    task = st.sidebar.radio(
        "Task",
        ["Time-Scale Modification", "Pitch Shifting"],
    )

    alpha = 1.0
    semitones = 0

    if task == "Time-Scale Modification":
        method = st.sidebar.selectbox(
            "Method",
            [
                "Baseline Phase Vocoder",
                "Phase-Locked Phase Vocoder",
                "WSOLA",
            ],
        )
        alpha = st.sidebar.slider(
            "Alpha (time-scale factor)",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.05,
        )
        st.sidebar.markdown(
            "- **α < 1:** faster / shorter output  \n"
            "- **α = 1:** approximately unchanged duration  \n"
            "- **α > 1:** slower / longer output"
        )
    else:
        method = st.sidebar.selectbox(
            "Method",
            ["Baseline Phase Vocoder", "Phase-Locked Phase Vocoder"],
        )
        semitones = st.sidebar.slider(
            "Semitone shift",
            min_value=-12,
            max_value=12,
            value=0,
            step=1,
        )
        st.sidebar.markdown(
            "- **Negative:** lower pitch  \n"
            "- **Positive:** higher pitch  \n"
            "- Output duration stays close to the original"
        )

    process_clicked = st.sidebar.button("Process Audio", type="primary")

    # --- Load input for preview ---
    loaded = _load_input_audio(input_mode, selected_name, uploaded_file, mic_recording)

    if loaded is not None:
        x_in, sr, display_name = loaded
        if np.max(np.abs(x_in)) < 1e-8:
            st.warning("Input audio is near-silent. Results may be unreliable.")

        st.markdown("### Original audio")
        st.audio(x_in, sample_rate=sr)
        st.caption(f"**{display_name}** — {len(x_in) / sr:.2f} s @ {sr} Hz")

    # --- Process ---
    if process_clicked:
        if loaded is None:
            pass
        else:
            x_in, sr, display_name = loaded
            with st.spinner("Processing…"):
                try:
                    if task == "Time-Scale Modification":
                        y_raw = _run_tsm(x_in, sr, method, alpha)
                    else:
                        y_raw = _run_pitch(x_in, sr, method, semitones)

                    y_raw = _sanitize_audio(y_raw)

                    if len(y_raw) == 0:
                        st.error("Algorithm returned an empty signal.")
                    elif np.max(np.abs(y_raw)) < 1e-12:
                        st.error("Algorithm output is silent.")
                    else:
                        y_listen = normalize_audio_for_listening(y_raw)
                        out_name = _output_filename(
                            task, method, alpha if task == "Time-Scale Modification" else None,
                            semitones if task == "Pitch Shifting" else None,
                        )
                        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                        out_path = OUTPUT_DIR / out_name
                        save_audio(out_path, y_listen, sr)

                        st.session_state["result"] = {
                            "x_in": x_in,
                            "y_raw": y_raw,
                            "y_listen": y_listen,
                            "sr": sr,
                            "display_name": display_name,
                            "task": task,
                            "method": method,
                            "alpha": alpha,
                            "semitones": semitones,
                            "out_path": out_path,
                            "out_name": out_name,
                        }
                        st.success(f"Saved processed audio to `{out_path.relative_to(PROJECT_ROOT)}`")

                except Exception as exc:
                    st.error(f"Processing failed: {exc}")

    # --- Results ---
    if "result" in st.session_state:
        res = st.session_state["result"]
        x_in = res["x_in"]
        y_raw = res["y_raw"]
        y_listen = res["y_listen"]
        sr = res["sr"]

        raw_max, raw_rms = _amp_stats(y_raw)
        listen_max, listen_rms = _amp_stats(y_listen)
        in_dur = len(x_in) / sr
        out_dur = len(y_raw) / sr
        dur_ratio = out_dur / in_dur if in_dur > 0 else float("nan")

        st.markdown("### Processed audio")
        st.audio(y_listen, sample_rate=sr)

        with open(res["out_path"], "rb") as f:
            st.download_button(
                label="Download processed WAV",
                data=f,
                file_name=res["out_name"],
                mime="audio/wav",
            )

        st.markdown("### Metrics")
        expected_ratio = (
            res["alpha"] if res["task"] == "Time-Scale Modification" else 1.0
        )
        metrics = {
            "File": res["display_name"],
            "Task": res["task"],
            "Method": res["method"],
            "Sample rate (Hz)": sr,
            "Input duration (s)": f"{in_dur:.3f}",
            "Output duration (s)": f"{out_dur:.3f}",
            "Measured duration ratio": f"{dur_ratio:.3f}",
            "Expected duration ratio": f"≈ {expected_ratio:.2f}",
            "Raw max |y|": f"{raw_max:.6f}",
            "Raw RMS": f"{raw_rms:.6f}",
            "Listening max |y|": f"{listen_max:.6f}",
            "Listening RMS": f"{listen_rms:.6f}",
        }
        if res["task"] == "Time-Scale Modification":
            metrics["Alpha"] = res["alpha"]
        else:
            metrics["Semitones"] = res["semitones"]

        st.table(
            [{"Metric": k, "Value": v} for k, v in metrics.items()]
        )
        st.caption(
            "Listening normalization is applied only to the saved/played audio. "
            "Duration metrics are computed from the raw algorithm output."
        )

        st.markdown("### Spectrograms")
        col1, col2 = st.columns(2)
        with col1:
            fig_orig = plot_spectrogram_figure(x_in, sr, "Original")
            st.pyplot(fig_orig)
            plt.close(fig_orig)
        with col2:
            fig_proc = plot_spectrogram_figure(y_listen, sr, "Processed")
            st.pyplot(fig_proc)
            plt.close(fig_proc)


if __name__ == "__main__":
    main()
