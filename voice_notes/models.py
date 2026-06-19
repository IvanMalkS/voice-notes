"""Domain models for voice-notes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Topic:
    """A logical topic extracted from a conversation.

    Attributes:
        title: The topic heading.
        content: Markdown-formatted discussion of the topic.
    """

    title: str
    content: str


@dataclass
class Summary:
    """A summarized view of a conversation.

    Attributes:
        summary: Markdown-formatted summary text.
        topics: List of topics found in the conversation.
    """

    summary: str
    topics: list[Topic]
