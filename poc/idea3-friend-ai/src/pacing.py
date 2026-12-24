"""Chat output post-processing and realistic LINE-like pacing."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ChatStyleReport:
    had_think_tag: bool
    had_markdown: bool
    had_polite_keigo: bool
    raw_char_count: int
    clean_char_count: int


MARKDOWN_RE = re.compile(r"(?:^|\n)\s*(?:#{1,6}\s|[-*•]\s|\d+\.\s)|(\*\*|__|```)")
POLITE_KEIGO_RE = re.compile(r"(?:です(?:ね|よ|か|が)?|ます(?:ね|よ|か|が)?|でしょうか|ございます|いたします)(?:[。！？!?\s]|$)")
THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def inspect_and_clean_response(raw_text: str) -> tuple[str, ChatStyleReport]:
    """Strip think tags and AI-like markdown artifacts, while recording raw metrics."""
    had_think = bool(THINK_TAG_RE.search(raw_text))
    text = THINK_TAG_RE.sub("", raw_text).strip()

    had_markdown = bool(MARKDOWN_RE.search(text))
    had_keigo = bool(POLITE_KEIGO_RE.search(text))
    raw_len = len(text)

    # Clean up assistant artifacts lightly so chat UI feels human
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|[-*•]\s+|\d+\.\s+)", "", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()

    # Keep replies punchy if model rambles past 3 lines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) > 3:
        text = "\n".join(lines[:3])

    report = ChatStyleReport(
        had_think_tag=had_think,
        had_markdown=had_markdown,
        had_polite_keigo=had_keigo,
        raw_char_count=raw_len,
        clean_char_count=len(text),
    )
    return text, report


def split_into_bubbles(text: str, max_bubbles: int = 3) -> list[str]:
    """Split casual reply into 1-3 short LINE-like message bubbles."""
    if not text.strip():
        return ["ん？"]

    # First split by explicit newlines
    raw_parts = [p.strip() for p in text.splitlines() if p.strip()]
    bubbles: list[str] = []

    for part in raw_parts:
        # Split long single lines on sentence boundaries (。！？!?)
        chunks = re.split(r"(?<=[。！？!?])\s*", part)
        for ch in chunks:
            ch = ch.strip()
            if not ch:
                continue
            if bubbles and len(bubbles[-1]) + len(ch) <= 22:
                bubbles[-1] = f"{bubbles[-1]} {ch}"
            else:
                bubbles.append(ch)

    if len(bubbles) > max_bubbles:
        head = bubbles[: max_bubbles - 1]
        tail = " ".join(bubbles[max_bubbles - 1 :])
        return head + [tail]
    return bubbles or [text.strip()]


def estimate_typing_delay_sec(bubble: str) -> float:
    """Compute realistic friend typing delay (clamped to feel snappy in CLI)."""
    return min(1.4, max(0.25, 0.2 + len(bubble) * 0.025))
