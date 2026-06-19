"""Application configuration loaded from environment and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration.

    Attributes:
        groq_api_key: API key for Groq speech-to-text.
        google_api_key: API key for Google Gemini.
        groq_model: Groq model name for transcription.
        gemini_model: Gemini model name for summarization and expansion.
        language: ISO language code of the audio.
        chunk_minutes: Audio chunk length when splitting large files.
    """

    groq_api_key: str | None
    google_api_key: str | None
    groq_model: str
    gemini_model: str
    language: str
    chunk_minutes: int

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> "AppConfig":
        """Load configuration from environment variables and optional .env file.

        Args:
            dotenv_path: Path to the .env file. Defaults to ``.env`` in the
                current working directory.

        Returns:
            Populated AppConfig instance.
        """
        if dotenv_path is None:
            dotenv_path = Path.cwd() / ".env"
        load_dotenv(dotenv_path=dotenv_path)

        return cls(
            groq_api_key=os.environ.get("GROQ_API_KEY") or None,
            google_api_key=os.environ.get("GOOGLE_API_KEY") or None,
            groq_model=os.environ.get("GROQ_MODEL", "whisper-large-v3"),
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
            language=os.environ.get("VOICE_NOTES_LANGUAGE", "ru"),
            chunk_minutes=int(os.environ.get("VOICE_NOTES_CHUNK_MINUTES", "10")),
        )
