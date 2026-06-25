"""Parse CLI limit arguments including the ``full`` keyword."""

from __future__ import annotations

import config


def parse_doc_limit(value: str | int | None) -> int | None:
    """Return document cap; ``full`` → entire corpus (``None``)."""
    if value is None:
        return None
    if isinstance(value, str) and value.lower() == "full":
        return config.FULL_DOC_LIMIT
    return int(value)


def parse_query_limit(value: str | int | None) -> int | None:
    """Return query cap; ``full`` → ``config.FULL_QUERY_LIMIT``."""
    if value is None:
        return None
    if isinstance(value, str) and value.lower() == "full":
        return config.FULL_QUERY_LIMIT
    return int(value)
