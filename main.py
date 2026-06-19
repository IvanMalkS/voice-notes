#!/usr/bin/env python3
"""Convert voice recordings with a teacher into text, topics and summary."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI

load_dotenv(dotenv_path=Path.cwd() / ".env")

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

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

GROQ_MODEL_DEFAULT = "whisper-large-v3"
GEMINI_MODEL_DEFAULT = "gemini-3-flash-preview"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

GROQ_FILE_SIZE_LIMIT_MB = 25


def error(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)


def run_ffmpeg(args: list[str]) -> None:
    """Run ffmpeg with the given arguments."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    subprocess.run(cmd, check=True)


def collect_audio_files(directory: Path) -> list[Path]:
    """Return sorted list of supported audio files in the directory."""
    files = [
        f
        for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    ]
    files.sort()
    return files


def merge_audio_files(files: Iterable[Path], output_path: Path) -> Path:
    """Concatenate several audio files into one MP3 using ffmpeg concat demuxer."""
    file_list: list[Path] = list(files)
    with tempfile.NamedTemporaryFile(
        "w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        for audio_file in file_list:
            f.write(f"file '{audio_file.resolve()}'\n")
        list_path = f.name

    try:
        run_ffmpeg(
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
                "64k",
                str(output_path),
            ]
        )
    finally:
        os.unlink(list_path)
    return output_path


def get_audio_duration(path: Path) -> float:
    """Return audio duration in seconds using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def split_audio_file(
    audio_path: Path,
    output_dir: Path,
    *,
    chunk_minutes: int = 10,
) -> list[Path]:
    """Split an audio file into chunks of roughly chunk_minutes using ffmpeg."""
    duration = get_audio_duration(audio_path)
    chunk_seconds = chunk_minutes * 60
    chunks: list[Path] = []
    start = 0.0
    idx = 0
    while start < duration:
        chunk_path = output_dir / f"chunk_{idx:03d}.mp3"
        length = min(chunk_seconds, duration - start)
        run_ffmpeg(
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
                "64k",
                str(chunk_path),
            ]
        )
        chunks.append(chunk_path)
        start += chunk_seconds
        idx += 1
    return chunks


def transcribe_file_with_groq(
    audio_path: Path,
    *,
    api_key: str,
    model: str = GROQ_MODEL_DEFAULT,
    language: str = "ru",
) -> str:
    """Send a single audio file to Groq STT and return the text."""
    client = Groq(api_key=api_key)
    with open(audio_path, "rb") as f:
        transcription = client.audio.transcriptions.create(
            file=f,
            model=model,
            language=language,
            response_format="text",
        )
    return str(transcription)


def transcribe_audio_with_groq(
    audio_path: Path,
    *,
    api_key: str,
    model: str = GROQ_MODEL_DEFAULT,
    language: str = "ru",
    chunk_minutes: int = 10,
) -> str:
    """Transcribe an audio file, splitting it if it exceeds Groq size limits."""
    size_mb = audio_path.stat().st_size / (1024 * 1024)
    if size_mb <= GROQ_FILE_SIZE_LIMIT_MB:
        return transcribe_file_with_groq(
            audio_path, api_key=api_key, model=model, language=language
        )

    print(
        f"Audio is {size_mb:.1f} MB (limit {GROQ_FILE_SIZE_LIMIT_MB} MB), "
        "splitting into chunks..."
    )
    with tempfile.TemporaryDirectory(prefix="voice_notes_chunks_") as tmp:
        chunks_dir = Path(tmp)
        chunks = split_audio_file(audio_path, chunks_dir, chunk_minutes=chunk_minutes)
        parts: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            print(f"Transcribing chunk {i}/{len(chunks)}...")
            text = transcribe_file_with_groq(
                chunk, api_key=api_key, model=model, language=language
            )
            parts.append(text)
        return "\n".join(parts)


def parse_json_from_response(text: str) -> dict:
    """Extract and parse the first JSON object found in the text."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in the response")
    return json.loads(text[start : end + 1])


def summarize_with_gemini(
    transcript: str,
    *,
    api_key: str,
    model: str = GEMINI_MODEL_DEFAULT,
) -> dict:
    """Ask Gemini to summarize and split the transcript into topics."""
    client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)

    prompt = (
        "Ты — ассистент студента. Ниже дана расшифровка разговора с преподавателем.\n\n"
        "Сделай следующее:\n"
        "1. Напиши краткую суммаризацию — самое важное, о чём шла речь.\n"
        "2. Разбей диалог на логические темы. Для каждой темы укажи:\n"
        "   - Название темы;\n"
        "   - О чём конкретно говорили (ключевые моменты, решения, договорённости, дедлайны, если есть);\n"
        "   - Цитаты или примеры по возможности.\n\n"
        "Используй Markdown-форматирование внутри значений JSON: заголовки, списки, жирное (**термин**) и курсивное (*выделение*) начертание, цитаты.\n"
        "Верни результат строго в формате JSON (многострочные строки экранируйте как \\n):\n"
        "{\n"
        '  "summary": "## Краткое резюме\\n\\n- **Пункт 1**: ...\\n- **Пункт 2**: ...",\n'
        '  "topics": [\n'
        "    {\n"
        '      "title": "Название темы",\n'
        '      "content": "**Ключевые моменты:**\\n\\n- ...\\n- ...\\n\\n> Цитата..."\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Расшифровка:\n"
        f"{transcript}"
    )

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Gemini returned empty content")
    return parse_json_from_response(content)


def write_transcript_md(
    output_path: Path, transcript: str, source_files: list[Path]
) -> None:
    """Save the raw transcript as Markdown."""
    file_list = "\n".join(f"- `{f.name}`" for f in source_files)
    output_path.write_text(
        "# Расшифровка разговора\n\n"
        f"**Источники:**\n{file_list}\n\n"
        "---\n\n"
        f"{transcript}\n",
        encoding="utf-8",
    )


def write_summary_md(output_path: Path, summary: str) -> None:
    """Save the summary as Markdown."""
    output_path.write_text(
        "# Суммаризация разговора\n\n" f"{summary}\n",
        encoding="utf-8",
    )


def write_topics_md(output_path: Path, topics: list[dict]) -> None:
    """Save topics as Markdown."""
    lines = ["# Темы разговора\n"]
    for topic in topics:
        title = topic.get("title", "Без названия")
        content = topic.get("content", "")
        lines.append(f"## {title}\n")
        lines.append(f"{content}\n")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def load_topics_from_md(path: Path) -> list[dict]:
    """Parse topics.md and return list of topics with title and content."""
    content = path.read_text(encoding="utf-8")
    parts = re.split(r"(?:^|\n)## ", content)
    topics: list[dict] = []
    for part in parts[1:]:
        lines = part.split("\n", 1)
        title = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        topics.append({"title": title, "content": body})
    return topics


def expand_topic_with_gemini(
    transcript: str,
    topic: str,
    *,
    api_key: str,
    model: str = GEMINI_MODEL_DEFAULT,
) -> str:
    """Ask Gemini to generate a detailed report on a specific topic."""
    client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
    prompt = (
        f"Ты — эксперт по предмету. Ниже дана полная расшифровка разговора с преподавателем. "
        f"Подготовь развёрнутый, детальный отчёт по теме: «{topic}».\n\n"
        "Требования к отчёту:\n"
        "- Опирайся только на содержание диалога;\n"
        "- Выдели основные тезисы, аргументы и примеры;\n"
        "- Приведи цитаты или ключевые фразы из разговора;\n"
        "- Структурируй ответ: введение, основная часть с подзаголовками, выводы;\n"
        "- Используй Markdown-форматирование (заголовки, списки, жирный шрифт, цитаты).\n\n"
        "Расшифровка:\n"
        f"{transcript}"
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Gemini returned empty content")
    return content


def list_topics(topics_path: Path) -> int:
    """Print available topics from topics.md."""
    if not topics_path.exists():
        error(f"{topics_path} not found. Run summarization first.")
        return 1
    topics = load_topics_from_md(topics_path)
    if not topics:
        print("No topics found.")
        return 0
    print("Available topics:")
    for i, topic in enumerate(topics, start=1):
        print(f"  {i}. {topic['title']}")
    return 0


def sanitize_filename(text: str) -> str:
    """Make a string safe to use in a filename."""
    return re.sub(r"[^\w\- ]", "", text).strip().replace(" ", "_") or "topic"


def clean_topic_title(topic: str) -> str:
    """Remove leading numbering like '3. ' from topic titles."""
    return re.sub(r"^\d+\.\s*", "", topic).strip()


def expand_topic(
    topic: str,
    transcript_path: Path,
    output_dir: Path,
    *,
    api_key: str,
    model: str = GEMINI_MODEL_DEFAULT,
) -> int:
    """Generate and save a detailed report for a specific topic."""
    if not transcript_path.exists():
        error(f"Transcript {transcript_path} not found")
        return 1

    transcript = transcript_path.read_text(encoding="utf-8")
    marker = "---\n\n"
    if marker in transcript:
        transcript = transcript.split(marker, 1)[1]

    topic_title = clean_topic_title(topic)
    print(f"Generating detailed report for topic: {topic_title}")
    report = expand_topic_with_gemini(
        transcript, topic_title, api_key=api_key, model=model
    )

    safe_title = sanitize_filename(topic_title)
    output_path = output_dir / f"topic_{safe_title}.md"
    output_path.write_text(
        f"# {topic_title}\n\n{report}\n",
        encoding="utf-8",
    )
    print(f"Saved detailed report: {output_path}")
    return 0


def main() -> int:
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
        default=os.environ.get("GROQ_MODEL", GROQ_MODEL_DEFAULT),
        help="Groq STT model (default: whisper-large-v3)",
    )
    parser.add_argument(
        "--gemini-model",
        default=os.environ.get("GEMINI_MODEL", GEMINI_MODEL_DEFAULT),
        help="Gemini model (default: gemini-2.0-flash)",
    )
    parser.add_argument(
        "--language",
        default="ru",
        help="Language of the audio (default: ru)",
    )
    parser.add_argument(
        "--chunk-minutes",
        type=int,
        default=10,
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
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    transcript_path = output_dir / "transcript.md"
    summary_path = output_dir / "summary.md"
    topics_path = output_dir / "topics.md"

    groq_api_key = GROQ_API_KEY
    google_api_key = GOOGLE_API_KEY

    if args.list_topics:
        return list_topics(topics_path)

    if args.expand_topic:
        if not google_api_key:
            error(
                "GOOGLE_API_KEY environment variable is required for --expand-topic"
            )
            return 1
        return expand_topic(
            args.expand_topic,
            transcript_path,
            output_dir,
            api_key=google_api_key,
            model=args.gemini_model,
        )

    if not args.summarize_only and not groq_api_key:
        error("GROQ_API_KEY environment variable is required for transcription")
        return 1

    if not args.transcribe_only and not google_api_key:
        error("GOOGLE_API_KEY environment variable is required for summarization")
        return 1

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

    if args.summarize_only:
        if not transcript_path.exists():
            error(f"--summarize-only requested but {transcript_path} not found")
            return 1
        print(f"Reusing existing transcript: {transcript_path}")
        transcript = transcript_path.read_text(encoding="utf-8")
        # Strip the Markdown header we added so the raw text is passed on.
        marker = "---\n\n"
        if marker in transcript:
            transcript = transcript.split(marker, 1)[1]
    else:
        with tempfile.TemporaryDirectory(prefix="voice_notes_") as tmp:
            tmp_dir = Path(tmp)
            merged_path = tmp_dir / "merged.mp3"
            print("Merging audio files...")
            merge_audio_files(audio_files, merged_path)
            print(
                f"Merged audio: {merged_path.stat().st_size / (1024 * 1024):.1f} MB"
            )

            print("Transcribing with Groq...")
            transcript = transcribe_audio_with_groq(
                merged_path,
                api_key=groq_api_key,
                model=args.groq_model,
                language=args.language,
                chunk_minutes=args.chunk_minutes,
            )

        write_transcript_md(transcript_path, transcript, audio_files)
        print(f"Saved transcript: {transcript_path}")

    if args.transcribe_only:
        print("Transcription done. Skipping summary/topic generation.")
        return 0

    print("Summarizing with Gemini...")
    result = summarize_with_gemini(
        transcript,
        api_key=google_api_key,
        model=args.gemini_model,
    )

    write_summary_md(summary_path, result.get("summary", ""))
    print(f"Saved summary: {summary_path}")

    write_topics_md(topics_path, result.get("topics", []))
    print(f"Saved topics: {topics_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
