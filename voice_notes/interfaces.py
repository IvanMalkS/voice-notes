"""Abstract interfaces used across the application."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from voice_notes.models import Summary


class AudioProcessor(ABC):
    """Abstraction for audio concatenation and splitting operations."""

    @abstractmethod
    def merge(self, files: Iterable[Path], output_path: Path) -> Path:
        """Concatenate multiple audio files into one.

        Args:
            files: Source audio files in playback order.
            output_path: Destination path for the merged audio.

        Returns:
            Path to the merged audio file.
        """
        raise NotImplementedError

    @abstractmethod
    def split(
        self, audio_path: Path, output_dir: Path, chunk_minutes: int
    ) -> list[Path]:
        """Split an audio file into chunks of at most chunk_minutes.

        Args:
            audio_path: Audio file to split.
            output_dir: Directory where chunks will be written.
            chunk_minutes: Maximum duration of each chunk in minutes.

        Returns:
            Paths to the generated chunks in order.
        """
        raise NotImplementedError

    @abstractmethod
    def duration(self, audio_path: Path) -> float:
        """Return the duration of an audio file in seconds.

        Args:
            audio_path: Audio file to inspect.

        Returns:
            Duration in seconds.
        """
        raise NotImplementedError


class Transcriber(ABC):
    """Abstraction for speech-to-text transcription."""

    @abstractmethod
    def transcribe(self, audio_path: Path) -> str:
        """Transcribe a single audio file to text.

        Args:
            audio_path: Audio file to transcribe.

        Returns:
            Transcribed text.
        """
        raise NotImplementedError


class Summarizer(ABC):
    """Abstraction for conversation summarization and topic extraction."""

    @abstractmethod
    def summarize(self, transcript: str) -> Summary:
        """Summarize a transcript and extract topics.

        Args:
            transcript: Full conversation text.

        Returns:
            Summary object containing the summary text and topics.
        """
        raise NotImplementedError


class TopicExpander(ABC):
    """Abstraction for generating a detailed report on a specific topic."""

    @abstractmethod
    def expand(self, transcript: str, topic: str) -> str:
        """Generate a detailed Markdown report for a topic.

        Args:
            transcript: Full conversation text used as context.
            topic: Topic title to expand.

        Returns:
            Markdown-formatted detailed report.
        """
        raise NotImplementedError
