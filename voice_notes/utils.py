"""Shared utility functions."""

from __future__ import annotations

import re
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS: set[str] = {
    ".ogg",
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".webm",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".oga",
}


def collect_audio_files(directory: Path) -> list[Path]:
    """Return a sorted list of supported audio files in a directory.

    Args:
        directory: Directory to scan.

    Returns:
        Sorted list of audio file paths.
    """
    files = [
        f
        for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    ]
    files.sort()
    return files


def clean_topic_title(topic: str) -> str:
    """Remove leading numbering like '3. ' from topic titles.

    Args:
        topic: Raw topic title that may include numbering.

    Returns:
        Clean topic title without leading numbering.
    """
    return re.sub(r"^\d+\.\s*", "", topic).strip()


def sanitize_filename(text: str) -> str:
    """Make a string safe to use in a filename.

    Args:
        text: Arbitrary text.

    Returns:
        Filename-safe string.
    """
    return re.sub(r"[^\w\- ]", "", text).strip().replace(" ", "_") or "topic"
