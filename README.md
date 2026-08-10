# Phase Vocoder Time-Scale and Pitch Modification of Speech

Independent time-scale and pitch modification of speech, implemented from scratch in NumPy/SciPy — no `librosa`, no `pyrubberband`, no black boxes. Every algorithm below is written out directly from its defining equations: STFT/ISTFT with overlap-add, phase propagation from instantaneous frequency, identity phase locking, WSOLA, and formant-preserving pitch shifting via cepstral envelope correction. `soundfile` is used for file I/O only.

![TSM method comparison](docs/demo/figures/tsm_method_comparison.png)

---

## What's implemented

| Component | Module | Notes |
|---|---|---|
| STFT / ISTFT | `src/stft.py` | Hann window, window-squared OLA normalization with a relative floor |
| Baseline phase vocoder | `src/phase_vocoder.py` | Instantaneous-frequency phase propagation |
| Phase-locked vocoder (PLPV) | `src/phase_locking.py` | Identity phase locking at spectral peaks |
| WSOLA | `src/wsola.py` | Normalized cross-correlation alignment, output-driven |
| Pitch shifting | `src/pitch_shift.py` | TSM + resampling, duration preserved |
| Formant-preserving pitch shift | `src/formant_preserve.py` | Cepstral liftering to re-impose the source spectral envelope |
| Quality metrics | `src/metrics.py` | MSE/SNR; optional STOI/PESQ hooks |

An interactive **Streamlit** demo (`app.py`) exposes all of it in the browser.

---

## Results

**STFT/ISTFT round trip.** Analysis followed by synthesis recovers the input at high SNR, confirming the overlap-add normalization is correct. Run `experiments/run_reconstruction_test.py` to reproduce; SNR is printed to the console.

**Time-scale modification.** Output duration tracks the requested stretch factor α across all three methods:

| α | PV | PLPV | WSOLA |
|---|---|---|---|
| 0.50 | 0.503 | 0.503 | 0.500 |
| 0.75 | 0.752 | 0.752 | 0.750 |
| 1.25 | 1.248 | 1.248 | 1.250 |
| 1.50 | 1.496 | 1.496 | 1.500 |
| 2.00 | 1.992 | 1.992 | 2.000 |

<sub>Measured `duration_ratio` for `3536-8226-0001.flac`. PV/PLPV deviate slightly from α because the synthesis hop is rounded to an integer sample count; WSOLA is exact by construction since it synthesizes into a target-length buffer. Full table: [`docs/tables/tsm_duration_results.csv`](docs/tables/tsm_duration_results.csv).</sub>

**Pitch shifting.** `duration_ratio = 1.000` for every tested shift in {−7, −4, −2, +2, +4, +7} semitones, for both PV and PLPV backends — resampling restores the original length exactly. Full table: [`docs/tables/pitch_shift_results.csv`](docs/tables/pitch_shift_results.csv).

**Formant preservation.** A plain resample-based pitch shift drags the formants along with the pitch, which is why naive pitch shifting sounds like a chipmunk rather than a different speaker. The cepstral envelope correction moves the formants back:

![Spectral envelope comparison](docs/demo/figures/formant_envelope.png)

The original and formant-preserved envelopes track each other while the plain shift's envelope is visibly displaced upward in frequency.

![Formant spectrograms](docs/demo/figures/formant_spectrograms.png)

### Listen

Audio examples are in [`docs/demo/audio/`](docs/demo/audio/) — GitHub does not play audio inline, so download or clone to listen.

| File | What it is |
|---|---|
| `00_original.flac` | Unprocessed reference clip |
| `01_stft_roundtrip.wav` | STFT → ISTFT, no modification |
| `02_tsm_pv_alpha1.5.wav` | 1.5× slower, baseline phase vocoder |
| `03_tsm_plpv_alpha1.5.wav` | 1.5× slower, phase-locked — less phasy |
| `04_tsm_wsola_alpha1.5.wav` | 1.5× slower, WSOLA baseline |
| `05_pitch_plain_+7st.wav` | +7 semitones, plain shift |
| `06_pitch_formant_preserved_+7st.wav` | +7 semitones, formants preserved |

Compare 05 against 06 — the difference is the point of the project.

---

## Algorithms

### Phase vocoder TSM

For stretch factor α, the analysis hop `hop_a` is held fixed and the synthesis hop becomes `hop_s = round(α · hop_a)`. The number of frames is unchanged, so duration scales linearly with α. For each bin *k*, the phase advance in excess of the expected linear advance gives the true instantaneous frequency:

```
Δφ      = φ_a[m,k] − φ_a[m−1,k]
ω_true  = ω_k + princarg(Δφ − ω_k · hop_a) / hop_a
φ_s[m,k] = φ_s[m−1,k] + ω_true · hop_s
```

where `ω_k = 2πk / n_fft` and `princarg` wraps to (−π, π].

### Identity phase locking

The baseline vocoder propagates every bin independently, which destroys the phase coherence between a partial's peak and its surrounding bins — this is what produces the characteristic "phasiness." PLPV detects spectral peaks per frame, assigns each bin to its nearest peak, and reconstructs the bin's phase as the peak's propagated phase plus the bin's *current-frame* analysis offset from that peak:

```
φ_s[m,k] = φ_pv[m, peak(k)] + princarg(φ_a[m,k] − φ_a[m, peak(k)])
```

This keeps the within-region phase relationships intact rather than flattening them.

### Pitch shifting

```
factor = 2^(semitones / 12)
y      = resample( tsm(x, α = factor), len(x) )
```

An upward shift first *stretches* the signal (factor > 1), then resampling back to the original length compresses it, raising the pitch while restoring duration.

### Formant preservation

Pitch shifting by resampling scales the entire spectrum, formants included. To undo that, the spectral envelope is extracted per frame by low-quefrency liftering of the real cepstrum, and the shifted signal is multiplied by the ratio of the original envelope to its own:

```
env(S) = exp( IRFFT( lifter( log|S| ) ) )
Y_c[m] = Y[m] · clip( env(X[m]) / env(Y[m]), 0.1, 10 )
```

Harmonic spacing (perceived pitch) is untouched; only the envelope (perceived timbre) is restored.

---

## Installation

```bash
git clone https://github.com/tahsinaydin02/phase-vocoder-speech.git
cd phase-vocoder-speech
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Optional intelligibility/quality metrics:

```bash
pip install pystoi pesq
```

These are not required by any experiment script.

---

## Data & attribution

Audio is not redistributed in this repository. Place `.flac` or `.wav` files in `data/original/`:

```bash
cp /path/to/LibriSpeech/dev-clean/<speaker>/<chapter>/*.flac data/original/
```

All audio is resampled to **16 kHz mono** on load regardless of source format. You can also record your own speech into `data/self_recorded/` and copy it into `data/original/`.

The example clips under `docs/demo/audio/` are derived from the [LibriSpeech](https://www.openslr.org/12) corpus (Panayotov et al., 2015), distributed under **CC BY 4.0**.

---

## Interactive demo

```bash
streamlit run app.py
```

The app lets you:

- Pick a file from `data/original/`, upload `.wav` / `.flac` / `.ogg` / `.aiff`, or **record straight from your microphone** (needs Streamlit ≥ 1.40)
- Run TSM with α ∈ [0.5, 2.0] using PV, PLPV, or WSOLA
- Run pitch shifting over ±12 semitones with a PV or PLPV backend
- A/B the original and processed audio, view side-by-side spectrograms, download the result
- Inspect duration and amplitude metrics (raw vs. listening-normalized)

The app is a demonstration layer. The offline experiment scripts remain the source of the quantitative tables above.

---

## Running experiments

All commands run from the project root.

```bash
# 1. STFT/ISTFT round-trip verification (prints MSE and SNR)
python experiments/run_reconstruction_test.py

# 2. TSM across alpha in {0.5, 0.75, 1.25, 1.5, 2.0} for PV, PLPV, WSOLA
python experiments/run_tsm_experiments.py

# 3. Pitch shifting across {-7, -4, -2, +2, +4, +7} semitones
python experiments/run_pitch_experiments.py

# 4. Standalone WSOLA baseline
python experiments/run_wsola_experiments.py

# 5. Formant-preserving pitch shift + envelope/spectrogram figures
python experiments/run_formant_preserving_experiment.py \
    --input data/original/3536-8226-0001.flac --semitones 7

# 6. Multi-panel report comparison figure
python experiments/generate_figures.py

# 7. Presentation-styled formant figures (the two embedded in this README)
python experiments/make_formant_figure.py
```

Outputs land in `results/` (audio, spectrograms, CSV tables). That directory is git-ignored — everything in it is reproducible from the scripts above. `scripts/prepare_repo.py` copies the curated subset shown in this README into `docs/`.

Interpretation notes for each output: [`report/README_results.md`](report/README_results.md).

---

## Repository layout

```
.
├── src/                     # Core DSP implementation
│   ├── stft.py              #   STFT analysis / OLA synthesis
│   ├── phase_vocoder.py     #   Baseline PV time-scale modification
│   ├── phase_locking.py     #   Identity phase-locked PV
│   ├── wsola.py             #   WSOLA baseline
│   ├── pitch_shift.py       #   TSM + resampling pitch shift
│   ├── formant_preserve.py  #   Cepstral envelope correction
│   ├── metrics.py           #   MSE / SNR / optional STOI, PESQ
│   ├── audio_io.py          #   Loading, normalization, saving
│   ├── plotting.py          #   Waveform and spectrogram figures
│   └── utils.py
├── experiments/             # Runnable experiment scripts
├── scripts/prepare_repo.py  # Copies curated demo assets into docs/
├── app.py                   # Streamlit demo
├── docs/                    # Demo assets, result tables, report PDFs
├── report/                  # Results interpretation guide
├── data/                    # Input audio (git-ignored)
└── results/                 # Generated outputs (git-ignored)
```

---

## Known limitations

- **Phasiness.** The baseline phase vocoder produces reverberant artifacts at extreme stretch factors (α ≤ 0.5, α ≥ 2.0). Phase locking reduces but does not eliminate this.
- **PLPV transients.** The simplified locking scheme can emit occasional large samples; saved WAVs are RMS-normalized for fair listening. This does not affect the reported duration metrics, which are computed from raw processor output.
- **Transient smearing.** Both PV and WSOLA blur plosives and fast consonant onsets.
- **Large pitch shifts.** Resampling after TSM adds filtering; ±7 semitones and beyond can sound metallic even with formant correction.
- **WSOLA search.** A simple normalized cross-correlation search degrades on very short files or large α.
- **Mono only.** Stereo input is downmixed on load.
- **Not real-time.** Frame loops are plain Python; this is an analysis tool, not a live effect.

---

## References

- Laroche, J. & Dolson, M. (1999). *Improved Phase Vocoder Time-Scale Modification of Audio.* IEEE Trans. Speech and Audio Processing, 7(3), 323–332.
- Griffin, D. & Lim, J. (1984). *Signal Estimation from Modified Short-Time Fourier Transform.* IEEE Trans. ASSP, 32(2), 236–243.
- Verhelst, W. & Roelands, M. (1993). *An Overlap-Add Technique Based on Waveform Similarity (WSOLA) for High Quality Time-Scale Modification of Speech.* ICASSP.
- Panayotov, V., Chen, G., Povey, D. & Khudanpur, S. (2015). *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books.* ICASSP.

## License

[MIT](LICENSE)
