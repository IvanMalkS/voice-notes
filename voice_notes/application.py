"""Application services that orchestrate the domain workflows."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterable

from voice_notes.interfaces import (
    AudioProcessor,
    Summarizer,
    TopicExpander,
    Transcriber,
)
from voice_notes.models import Summary
from voice_notes.persistence.markdown_repository import MarkdownRepository
from voice_notes.utils import clean_topic_title


class TranscriptionService:
    """Orchestrate audio merging and transcription.

    Attributes:
        audio_processor: Processor for merge/split operations.
        transcriber: STT engine.
        repository: Storage for the resulting transcript.
    """

    def __init__(
        self,
        *,
        audio_processor: AudioProcessor,
        transcriber: Transcriber,
        repository: MarkdownRepository,
    ) -> None:
        """Initialize the service.

        Args:
            audio_processor: AudioProcessor implementation.
            transcriber: Transcriber implementation.
            repository: MarkdownRepository instance.
        """
        self.audio_processor = audio_processor
        self.transcriber = transcriber
        self.repository = repository

    def run(self, audio_files: Iterable[Path]) -> str:
        """Merge audio files, transcribe them and save the transcript.

        Args:
            audio_files: Audio files in playback order.

        Returns:
            Raw transcript text.
        """
        file_list = list(audio_files)
        with tempfile.TemporaryDirectory(prefix="voice_notes_") as tmp:
            tmp_dir = Path(tmp)
            merged_path = tmp_dir / "merged.mp3"
            print("Merging audio files...")
            self.audio_processor.merge(file_list, merged_path)
            print(
                f"Merged audio: {merged_path.stat().st_size / (1024 * 1024):.1f} MB"
            )

            print("Transcribing with Groq...")
            transcript = self.transcriber.transcribe(merged_path)

        self.repository.save_transcript(transcript, file_list)
        print(f"Saved transcript: {self.repository.transcript_path}")
        return transcript


class SummarizationService:
    """Orchestrate transcript summarization and topic extraction.

    Attributes:
        summarizer: Summarizer implementation.
        repository: Storage for summary and topics.
    """

    def __init__(
        self,
        *,
        summarizer: Summarizer,
        repository: MarkdownRepository,
    ) -> None:
        """Initialize the service.

        Args:
            summarizer: Summarizer implementation.
            repository: MarkdownRepository instance.
        """
        self.summarizer = summarizer
        self.repository = repository

    def run(self, transcript: str) -> Summary:
        """Summarize a transcript and persist the results.

        Args:
            transcript: Full conversation text.

        Returns:
            Summary object with topics.
        """
        print("Summarizing with Gemini...")
        summary = self.summarizer.summarize(transcript)

        self.repository.save_summary(summary.summary)
        print(f"Saved summary: {self.repository.summary_path}")

        self.repository.save_topics(summary.topics)
        print(f"Saved topics: {self.repository.topics_path}")

        return summary


class TopicExpansionService:
    """Orchestrate generation of detailed reports on specific topics.

    Attributes:
        expander: TopicExpander implementation.
        repository: Storage for transcripts and reports.
    """

    def __init__(
        self,
        *,
        expander: TopicExpander,
        repository: MarkdownRepository,
    ) -> None:
        """Initialize the service.

        Args:
            expander: TopicExpander implementation.
            repository: MarkdownRepository instance.
        """
        self.expander = expander
        self.repository = repository

    def run(self, topic: str) -> Path:
        """Generate and save a detailed report for the given topic.

        Args:
            topic: Topic title, may include leading numbering.

        Returns:
            Path to the saved report file.
        """
        transcript = self.repository.load_raw_transcript()
        clean_title = clean_topic_title(topic)
        print(f"Generating detailed report for topic: {clean_title}")
        report = self.expander.expand(transcript, clean_title)
        output_path = self.repository.save_report(topic, report)
        print(f"Saved detailed report: {output_path}")
        return output_path
