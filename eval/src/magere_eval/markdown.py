"""Escape plain values interpolated into generated Markdown reports."""

import re
from typing import Any

_MARKDOWN_ESCAPES = (
    ("&", "&amp;"),
    ("<", "&lt;"),
    (">", "&gt;"),
    ("|", "&#124;"),
    ("!", "&#33;"),
    ("*", "&#42;"),
    ("~", "&#126;"),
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
    # Preserve intraword underscores in identifiers such as fp16_control.
    return re.sub(r"(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])", "&#95;", text)
