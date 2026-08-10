# Results Guide

This folder contains notes on interpreting experiment outputs. Generated artifacts appear under `results/` after running the experiment scripts.

## Directory Layout

| Path | Contents |
|------|----------|
| `results/audio_examples/` | Processed `.wav` files (TSM, pitch shift, reconstruction) |
| `results/spectrograms/` | PNG spectrograms and the multi-panel report figure |
| `results/tables/` | CSV tables with duration and ratio metrics |

## Key Output Files

### Reconstruction test
- `{filename}_reconstructed.wav` — STFT/ISTFT round-trip output
- Console prints MSE and SNR (expect high SNR, low MSE for a correct implementation)

### Time-scale modification (`run_tsm_experiments.py`)
- `tsm_duration_results.csv` — columns: file, method, alpha, sample counts, duration_ratio
- Audio: `{stem}_{pv|plpv|wsola}_alpha{value}.wav`
- Expected `duration_ratio ≈ alpha` for PV/PLPV; WSOLA should be close

### Pitch shifting (`run_pitch_experiments.py`)
- `pitch_shift_results.csv` — columns: file, method, semitones, duration_ratio
- Expected `duration_ratio ≈ 1.0` (duration preserved after resampling)

### Report figures (`generate_figures.py`)
- `{stem}_report_comparison.png` — 6-panel spectrogram comparison
- Individual report spectrograms for original, TSM methods, and ±4 semitone shifts

## Interpreting Spectrograms

- **TSM (α > 1):** Horizontal formant structure should remain at similar frequencies while time axis stretches.
- **TSM (α < 1):** Signal compresses in time; phasiness may increase for baseline PV.
- **Phase locking:** Should reduce vertical smearing compared to baseline PV at extreme α.
- **WSOLA:** Often preserves waveform shape locally but may show discontinuities at large α.
- **Pitch shift:** Formant tracks shift up/down in frequency while duration stays constant.

## Optional Metrics

If `pystoi` and `pesq` are installed, you can compute STOI/PESQ in a notebook using functions from `src/metrics.py`. These are not required for the core experiments.
