"""Read and write Markdown files produced by the application."""

from __future__ import annotations

from pathlib import Path

from voice_notes.models import Summary, Topic
from voice_notes.utils import clean_topic_title, sanitize_filename


class MarkdownRepository:
    """Repository for transcript, summary, topics and topic reports.

    Attributes:
        output_dir: Directory where Markdown files are stored.
        transcript_marker: Separator used to extract raw transcript text.
    """

    def __init__(self, output_dir: Path) -> None:
        """Initialize the repository.

        Args:
            output_dir: Directory for reading and writing Markdown files.
        """
        self.output_dir = output_dir
        self.transcript_marker = "---\n\n"

    @property
    def transcript_path(self) -> Path:
        """Path to the transcript file."""
        return self.output_dir / "transcript.md"

    @property
    def summary_path(self) -> Path:
        """Path to the summary file."""
        return self.output_dir / "summary.md"

    @property
    def topics_path(self) -> Path:
        """Path to the topics file."""
        return self.output_dir / "topics.md"

    def report_path(self, topic: str) -> Path:
        """Return the path for a detailed topic report.

        Args:
            topic: Clean topic title.

        Returns:
            Path like ``topic_<safe_title>.md``.
        """
        safe_title = sanitize_filename(topic)
        return self.output_dir / f"topic_{safe_title}.md"

    def load_raw_transcript(self) -> str:
        """Load transcript text without the Markdown header.

        Returns:
            Raw transcript text.

        Raises:
            FileNotFoundError: If transcript.md does not exist.
        """
        text = self.transcript_path.read_text(encoding="utf-8")
        if self.transcript_marker in text:
            return text.split(self.transcript_marker, 1)[1]
        return text

    def save_transcript(self, transcript: str, source_files: list[Path]) -> None:
        """Save the raw transcript as Markdown.

        Args:
            transcript: Transcribed text.
            source_files: Original audio files used for transcription.
        """
        file_list = "\n".join(f"- `{f.name}`" for f in source_files)
        self.transcript_path.write_text(
            "# Расшифровка разговора\n\n"
            f"**Источники:**\n{file_list}\n\n"
            "---\n\n"
            f"{transcript}\n",
            encoding="utf-8",
        )

    def save_summary(self, summary: str) -> None:
        """Save the summary as Markdown.

        Args:
            summary: Markdown-formatted summary text.
        """
        self.summary_path.write_text(
            f"# Суммаризация разговора\n\n{summary}\n",
            encoding="utf-8",
        )

    def save_topics(self, topics: list[Topic]) -> None:
        """Save topics as Markdown.

        Args:
            topics: List of topics to serialize.
        """
        lines = ["# Темы разговора\n"]
        for topic in topics:
            lines.append(f"## {topic.title}\n")
            lines.append(f"{topic.content}\n")
        self.topics_path.write_text("\n".join(lines), encoding="utf-8")

    def load_topics(self) -> list[Topic]:
        """Parse topics.md and return topics.

        Returns:
            List of topics found in the file.

        Raises:
            FileNotFoundError: If topics.md does not exist.
        """
        content = self.topics_path.read_text(encoding="utf-8")
        parts = re.split(r"(?:^|\n)## ", content)
        topics: list[Topic] = []
        for part in parts[1:]:
            lines = part.split("\n", 1)
            title = lines[0].strip()
            body = lines[1].strip() if len(lines) > 1 else ""
            topics.append(Topic(title=title, content=body))
        return topics

    def save_report(self, topic: str, report: str) -> Path:
        """Save a detailed topic report as Markdown.

        Args:
            topic: Topic title (may include leading numbering).
            report: Markdown-formatted report content.

        Returns:
            Path to the saved report file.
        """
        clean_title = clean_topic_title(topic)
        output_path = self.report_path(clean_title)
        output_path.write_text(
            f"# {clean_title}\n\n{report}\n",
            encoding="utf-8",
        )
        return output_path
