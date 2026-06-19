"""Groq-based implementation of speech-to-text transcription."""

from __future__ import annotations

from pathlib import Path

from groq import Groq

from voice_notes.interfaces import AudioProcessor, Transcriber


class GroqTranscriber(Transcriber):
    """Transcribe audio using the Groq API.

    Attributes:
        api_key: Groq API key.
        model: Groq model name.
        language: Expected language of the audio.
        audio_processor: Processor used for splitting oversized audio.
        chunk_minutes: Maximum chunk length when splitting.
        file_size_limit_mb: Maximum file size Groq accepts in one request.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "whisper-large-v3",
        language: str = "ru",
        audio_processor: AudioProcessor,
        chunk_minutes: int = 10,
        file_size_limit_mb: int = 25,
    ) -> None:
        """Initialize the transcriber.

        Args:
            api_key: Groq API key.
            model: Groq model name.
            language: Audio language code.
            audio_processor: AudioProcessor used for splitting files.
            chunk_minutes: Maximum chunk length in minutes.
            file_size_limit_mb: Groq file size limit in megabytes.
        """
        self.api_key = api_key
        self.model = model
        self.language = language
        self.audio_processor = audio_processor
        self.chunk_minutes = chunk_minutes
        self.file_size_limit_mb = file_size_limit_mb
        self._client = Groq(api_key=api_key)

    def _transcribe_file(self, audio_path: Path) -> str:
        """Transcribe a single audio file that fits within size limits."""
        with open(audio_path, "rb") as handle:
            transcription = self._client.audio.transcriptions.create(
                file=handle,
                model=self.model,
                language=self.language,
                response_format="text",
            )
        return str(transcription)

    def transcribe(self, audio_path: Path) -> str:
        """Transcribe an audio file, splitting it if it exceeds size limits.

        Args:
            audio_path: Audio file to transcribe.

        Returns:
            Combined transcribed text from all chunks.
        """
        size_mb = audio_path.stat().st_size / (1024 * 1024)
        if size_mb <= self.file_size_limit_mb:
            return self._transcribe_file(audio_path)

        print(
            f"Audio is {size_mb:.1f} MB (limit {self.file_size_limit_mb} MB), "
            "splitting into chunks..."
        )
        import tempfile

        with tempfile.TemporaryDirectory(prefix="voice_notes_chunks_") as tmp:
            chunks_dir = Path(tmp)
            chunks = self.audio_processor.split(
                audio_path, chunks_dir, self.chunk_minutes
            )
            parts: list[str] = []
            for i, chunk in enumerate(chunks, start=1):
                print(f"Transcribing chunk {i}/{len(chunks)}...")
                parts.append(self._transcribe_file(chunk))
            return "\n".join(parts)
