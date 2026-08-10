"""Shared utility helpers for the phase vocoder project."""

from pathlib import Path


def get_project_root() -> Path:
    """Return the project root directory (parent of ``src/``)."""
    return Path(__file__).resolve().parent.parent


def ensure_dir(path: Path) -> Path:
    """Create directory if it does not exist and return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_audio_files(directory: Path) -> list[Path]:
    """
    List ``.flac`` and ``.wav`` files in *directory*.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist or contains no audio files.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".flac", ".wav"}
    )
    if not files:
        raise FileNotFoundError(
            f"No .flac or .wav files found in {directory}. "
            "Place LibriSpeech .flac files in data/original/ before running experiments."
        )
    return files
