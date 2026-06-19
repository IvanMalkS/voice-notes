"""Gemini-based implementation of detailed topic expansion."""

from __future__ import annotations

from openai import OpenAI

from voice_notes.interfaces import TopicExpander

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class GeminiTopicExpander(TopicExpander):
    """Generate a detailed Markdown report on a specific topic using Gemini.

    Attributes:
        api_key: Google API key.
        model: Gemini model name.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.0-flash",
    ) -> None:
        """Initialize the topic expander.

        Args:
            api_key: Google API key.
            model: Gemini model name.
        """
        self.api_key = api_key
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)

    def expand(self, transcript: str, topic: str) -> str:
        """Generate a detailed Markdown report for the requested topic.

        Args:
            transcript: Full conversation text used as context.
            topic: Clean topic title to expand.

        Returns:
            Markdown-formatted detailed report.
        """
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
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Gemini returned empty content")
        return content
