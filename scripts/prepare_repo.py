#!/usr/bin/env python3
"""One-shot repository preparation for publishing this project on GitHub.

Copies a small, curated set of demo assets out of the (git-ignored) ``results/``
tree into ``docs/`` so the README has something to show, and copies the report
and presentation PDFs from the parent folder into ``docs/``.

Run once, from the project root:

    python scripts/prepare_repo.py

Add ``--clean`` to also delete build cruft (``__pycache__``, ``.DS_Store``,
``*.zip``) from the working tree. The virtual environment is left alone; it is
git-ignored, so it will not be committed either way.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent

DOCS = ROOT / "docs"
DEMO_AUDIO = DOCS / "demo" / "audio"
DEMO_FIGURES = DOCS / "demo" / "figures"

# (source relative to ROOT, destination directory, destination filename)
DEMO_ASSETS: list[tuple[str, Path, str]] = [
    # Headline figure: 6-panel spectrogram comparison of every TSM method.
    (
        "results/spectrograms/3536-8226-0001_report_comparison.png",
        DEMO_FIGURES,
        "tsm_method_comparison.png",
    ),
    # Formant preservation: spectral envelope and spectrograms.
    ("experiments/formant_envelope.png", DEMO_FIGURES, "formant_envelope.png"),
    ("experiments/formant_spectrograms.png", DEMO_FIGURES, "formant_spectrograms.png"),
    # Before/after listening examples. The reference clip is LibriSpeech
    # dev-clean (CC BY 4.0) — see the Data & Attribution section of the README.
    (
        "data/original/3536-8226-0001.flac",
        DEMO_AUDIO,
        "00_original.flac",
    ),
    (
        "results/audio_examples/3536-8226-0001_reconstructed.wav",
        DEMO_AUDIO,
        "01_stft_roundtrip.wav",
    ),
    (
        "results/audio_examples/3536-8226-0001_pv_alpha1.50.wav",
        DEMO_AUDIO,
        "02_tsm_pv_alpha1.5.wav",
    ),
    (
        "results/audio_examples/3536-8226-0001_plpv_alpha1.50.wav",
        DEMO_AUDIO,
        "03_tsm_plpv_alpha1.5.wav",
    ),
    (
        "results/audio_examples/3536-8226-0001_wsola_alpha1.50.wav",
        DEMO_AUDIO,
        "04_tsm_wsola_alpha1.5.wav",
    ),
    (
        "results/formant_experiment/audio/3536-8226-0001_plain_+7.0st.wav",
        DEMO_AUDIO,
        "05_pitch_plain_+7st.wav",
    ),
    (
        "results/formant_experiment/audio/3536-8226-0001_formant_preserved_+7.0st.wav",
        DEMO_AUDIO,
        "06_pitch_formant_preserved_+7st.wav",
    ),
]

# Tables are tiny CSVs and worth keeping in the repo as evidence.
TABLES = [
    "results/tables/tsm_duration_results.csv",
    "results/tables/pitch_shift_results.csv",
    "results/tables/wsola_duration_results.csv",
]

# The written report and slide deck are deliberately NOT published: their cover
# pages carry identifying course/author details, and the README already covers
# the method, results and figures.

CLEAN_DIR_NAMES = {"__pycache__", ".ipynb_checkpoints"}
CLEAN_FILE_GLOBS = ["*.DS_Store", "*.zip"]
SKIP_DIRS = {"venv", ".venv", ".git", "docs"}


def _show(path: Path) -> str:
    """Path relative to the project root when possible, else absolute."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def copy(src: Path, dst_dir: Path, dst_name: str) -> bool:
    if not src.exists():
        print(f"  skip (missing): {_show(src)}")
        return False
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / dst_name)
    print(f"  {_show(src)} -> {_show(dst_dir / dst_name)}")
    return True


def prepare_docs() -> None:
    print("Copying demo assets into docs/ ...")
    copied = sum(copy(ROOT / rel, dst, name) for rel, dst, name in DEMO_ASSETS)

    print("Copying result tables ...")
    for rel in TABLES:
        copy(ROOT / rel, DOCS / "tables", Path(rel).name)

    print(f"\n{copied}/{len(DEMO_ASSETS)} demo assets copied.")
    if copied < len(DEMO_ASSETS):
        print(
            "Missing assets usually mean the corresponding experiment has not been\n"
            "run yet. See the 'Running Experiments' section of the README, then\n"
            "re-run this script."
        )


def clean_tree() -> None:
    print("\nCleaning build cruft ...")
    removed = 0
    for path in sorted(ROOT.rglob("*"), reverse=True):
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.is_dir() and path.name in CLEAN_DIR_NAMES:
            shutil.rmtree(path, ignore_errors=True)
            print(f"  removed dir  {path.relative_to(ROOT)}")
            removed += 1
        elif path.is_file() and any(path.match(g) for g in CLEAN_FILE_GLOBS):
            path.unlink(missing_ok=True)
            print(f"  removed file {path.relative_to(ROOT)}")
            removed += 1
    print(f"{removed} item(s) removed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="also delete __pycache__, .DS_Store and *.zip from the working tree",
    )
    args = parser.parse_args()

    prepare_docs()
    if args.clean:
        clean_tree()

    print("\nDone. Next: git init && git add . && git commit")


if __name__ == "__main__":
    main()
