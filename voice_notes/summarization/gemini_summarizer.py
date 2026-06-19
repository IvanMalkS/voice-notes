"""Gemini-based implementation of summarization and topic extraction."""

from __future__ import annotations

import json

from openai import OpenAI

from voice_notes.interfaces import Summarizer
from voice_notes.models import Summary, Topic

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class GeminiSummarizer(Summarizer):
    """Summarize a transcript and extract topics using Gemini.

    Uses the OpenAI-compatible endpoint provided by Google.

    Attributes:
        api_key: Google API key.
        model: Gemini model name.
        base_url: Gemini OpenAI-compatible endpoint URL.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.0-flash",
    ) -> None:
        """Initialize the summarizer.

        Args:
            api_key: Google API key.
            model: Gemini model name.
        """
        self.api_key = api_key
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Extract and parse the first JSON object from the response."""
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in the response")
        return json.loads(text[start : end + 1])

    def summarize(self, transcript: str) -> Summary:
        """Summarize a transcript and extract topics.

        Args:
            transcript: Full conversation text.

        Returns:
            Summary object containing markdown-formatted summary and topics.
        """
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

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Gemini returned empty content")
        data = self._parse_json(content)

        topics = [
            Topic(title=t.get("title", "Без названия"), content=t.get("content", ""))
            for t in data.get("topics", [])
        ]
        return Summary(summary=data.get("summary", ""), topics=topics)
