"""FFmpeg-based implementation of audio processing."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

from voice_notes.interfaces import AudioProcessor


class FFmpegAudioProcessor(AudioProcessor):
    """Concatenate and split audio files using FFmpeg.

    This implementation relies on the ``ffmpeg`` and ``ffprobe`` binaries
    being available on the system PATH.

    Attributes:
        bitrate: Target audio bitrate for produced MP3 files.
    """

    def __init__(self, bitrate: str = "64k") -> None:
        """Initialize the processor.

        Args:
            bitrate: Target MP3 bitrate, e.g. ``"64k"``.
        """
        self.bitrate = bitrate

    def _run(self, args: list[str]) -> None:
        """Execute an ffmpeg command with safe defaults."""
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
        subprocess.run(cmd, check=True)

    def merge(self, files: Iterable[Path], output_path: Path) -> Path:
        """Concatenate audio files using the ffmpeg concat demuxer.

        Args:
            files: Source audio files in playback order.
            output_path: Destination path for the merged MP3.

        Returns:
            Path to the merged audio file.
        """
        file_list = list(files)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".txt", delete=False, encoding="utf-8"
        ) as handle:
            for audio_file in file_list:
                handle.write(f"file '{audio_file.resolve()}'\n")
            list_path = handle.name

        try:
            self._run(
                [
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    list_path,
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    self.bitrate,
                    str(output_path),
                ]
            )
        finally:
            os.unlink(list_path)
        return output_path

    def duration(self, audio_path: Path) -> float:
        """Return audio duration in seconds using ffprobe.

        Args:
            audio_path: Audio file to inspect.

        Returns:
            Duration in seconds.
        """
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(result.stdout.strip())

    def split(
        self, audio_path: Path, output_dir: Path, chunk_minutes: int
    ) -> list[Path]:
        """Split audio into MP3 chunks of at most chunk_minutes.

        Args:
            audio_path: Audio file to split.
            output_dir: Directory where chunks are written.
            chunk_minutes: Maximum duration of each chunk in minutes.

        Returns:
            Paths to the generated chunks in order.
        """
        duration = self.duration(audio_path)
        chunk_seconds = chunk_minutes * 60
        chunks: list[Path] = []
        start = 0.0
        idx = 0
        while start < duration:
            chunk_path = output_dir / f"chunk_{idx:03d}.mp3"
            length = min(chunk_seconds, duration - start)
            self._run(
                [
                    "-i",
                    str(audio_path),
                    "-ss",
                    str(start),
                    "-t",
                    str(length),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    self.bitrate,
                    str(chunk_path),
                ]
            )
            chunks.append(chunk_path)
            start += chunk_seconds
            idx += 1
        return chunks
