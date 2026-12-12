"""Escape plain values interpolated into generated Markdown reports."""

from typing import Any

_MARKDOWN_ESCAPES = (
    ("&", "&amp;"),
    ("<", "&lt;"),
    (">", "&gt;"),
    ("|", "&#124;"),
    ("!", "&#33;"),
    ("[", "&#91;"),
    ("]", "&#93;"),
    ("(", "&#40;"),
    (")", "&#41;"),
    ("`", "&#96;"),
    ("\n", " "),
    ("\r", " "),
)


def markdown_text(value: Any) -> str:
    text = "unavailable" if value is None else str(value)
    for old, new in _MARKDOWN_ESCAPES:
        text = text.replace(old, new)
    return text
