"""Command-line interface for voice-notes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from voice_notes.application import (
    SummarizationService,
    TopicExpansionService,
    TranscriptionService,
)
from voice_notes.audio import FFmpegAudioProcessor
from voice_notes.config import AppConfig
from voice_notes.persistence.markdown_repository import MarkdownRepository
from voice_notes.summarization import GeminiSummarizer, GeminiTopicExpander
from voice_notes.transcription import GroqTranscriber
from voice_notes.utils import collect_audio_files


def error(message: str) -> None:
    """Print an error message to stderr."""
    print(f"ERROR: {message}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser."""
    parser = argparse.ArgumentParser(
        description="Convert voice recordings with a teacher into text, topics and summary."
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory containing audio files (default: current directory)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for output Markdown files (default: current directory)",
    )
    parser.add_argument(
        "--groq-model",
        default=None,
        help="Groq STT model (default: whisper-large-v3)",
    )
    parser.add_argument(
        "--gemini-model",
        default=None,
        help="Gemini model (default: gemini-2.0-flash)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language of the audio (default: ru)",
    )
    parser.add_argument(
        "--chunk-minutes",
        type=int,
        default=None,
        help="Chunk length in minutes when splitting large audio (default: 10)",
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--transcribe-only",
        action="store_true",
        help="Only transcribe audio to transcript.md",
    )
    mode_group.add_argument(
        "--summarize-only",
        action="store_true",
        help="Only summarize existing transcript.md into summary.md and topics.md",
    )
    mode_group.add_argument(
        "--list-topics",
        action="store_true",
        help="List topics from existing topics.md",
    )
    mode_group.add_argument(
        "--expand-topic",
        metavar="TOPIC",
        help="Generate a detailed report for a specific topic from transcript.md",
    )
    return parser


def main() -> int:
    """Application entry point.

    Returns:
        Shell exit code.
    """
    parser = build_parser()
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = AppConfig.from_env()
    groq_model = args.groq_model or config.groq_model
    gemini_model = args.gemini_model or config.gemini_model
    language = args.language or config.language
    chunk_minutes = args.chunk_minutes or config.chunk_minutes

    repository = MarkdownRepository(output_dir)

    if args.list_topics:
        return _list_topics(repository)

    if args.expand_topic:
        return _expand_topic(args.expand_topic, config, repository, gemini_model)

    return _run_pipeline(
        input_dir=input_dir,
        config=config,
        repository=repository,
        groq_model=groq_model,
        gemini_model=gemini_model,
        language=language,
        chunk_minutes=chunk_minutes,
        transcribe_only=args.transcribe_only,
        summarize_only=args.summarize_only,
    )


def _list_topics(repository: MarkdownRepository) -> int:
    """List available topics from topics.md."""
    if not repository.topics_path.exists():
        error(f"{repository.topics_path} not found. Run summarization first.")
        return 1
    topics = repository.load_topics()
    if not topics:
        print("No topics found.")
        return 0
    print("Available topics:")
    for i, topic in enumerate(topics, start=1):
        print(f"  {i}. {topic.title}")
    return 0


def _expand_topic(
    topic: str,
    config: AppConfig,
    repository: MarkdownRepository,
    gemini_model: str,
) -> int:
    """Generate a detailed report for a single topic."""
    if not config.google_api_key:
        error("GOOGLE_API_KEY environment variable is required for --expand-topic")
        return 1

    if not repository.transcript_path.exists():
        error(f"Transcript {repository.transcript_path} not found")
        return 1

    expander = GeminiTopicExpander(
        api_key=config.google_api_key,
        model=gemini_model,
    )
    service = TopicExpansionService(expander=expander, repository=repository)
    service.run(topic)
    return 0


def _run_pipeline(
    *,
    input_dir: Path,
    config: AppConfig,
    repository: MarkdownRepository,
    groq_model: str,
    gemini_model: str,
    language: str,
    chunk_minutes: int,
    transcribe_only: bool,
    summarize_only: bool,
) -> int:
    """Run transcription and/or summarization based on CLI flags."""
    if not summarize_only and not config.groq_api_key:
        error("GROQ_API_KEY environment variable is required for transcription")
        return 1

    if not transcribe_only and not config.google_api_key:
        error("GOOGLE_API_KEY environment variable is required for summarization")
        return 1

    if summarize_only:
        transcript = repository.load_raw_transcript()
        print(f"Reusing existing transcript: {repository.transcript_path}")
    else:
        audio_files = collect_audio_files(input_dir)
        if not audio_files:
            error(
                f"No supported audio files found in {input_dir}. "
                f"Supported extensions: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}"
            )
            return 1

        print(f"Found {len(audio_files)} audio file(s):")
        for f in audio_files:
            print(f"  - {f.name}")

        audio_processor = FFmpegAudioProcessor()
        transcriber = GroqTranscriber(
            api_key=config.groq_api_key,
            model=groq_model,
            language=language,
            audio_processor=audio_processor,
            chunk_minutes=chunk_minutes,
        )
        transcription_service = TranscriptionService(
            audio_processor=audio_processor,
            transcriber=transcriber,
            repository=repository,
        )
        transcript = transcription_service.run(audio_files)

    if transcribe_only:
        print("Transcription done. Skipping summary/topic generation.")
        return 0

    summarizer = GeminiSummarizer(
        api_key=config.google_api_key,
        model=gemini_model,
    )
    summarization_service = SummarizationService(
        summarizer=summarizer,
        repository=repository,
    )
    summarization_service.run(transcript)
    return 0
