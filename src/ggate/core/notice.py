"""Passing on what the Console says about a package or a downloaded file (``Decision.agent_notice``).

With a warning the agent decides what to do next, so its model has to read the notice, and the place
it reads is the tool result. A block needs nothing there: it stops the call or replaces the result,
and its error carries the notice.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


def warn_notice(decision) -> Optional[str]:
    """The notice of a warning. ``decision`` is None when the scan failed."""
    return decision.agent_notice if decision is not None and decision.warned else None


def new_notices(text: str, *notices: Optional[str]) -> str:
    """The notices that a tool result reading ``text`` does not have yet, each once."""
    needed: List[str] = []
    for notice in notices:
        if notice and notice not in needed and not _has(text, notice):
            needed.append(notice)
    return "\n\n".join(needed)


def _has(text: str, notice: str) -> bool:
    # A framework can pass a result on as JSON, where the notice's line breaks are escaped.
    return any(form in text for form in (notice, json.dumps(notice)[1:-1], json.dumps(notice, ensure_ascii=False)[1:-1]))


def append_text(content: Any, text: str, block: Optional[Dict[str, Any]] = None) -> Any:
    """A tool result's content with ``text`` after it, as ``block`` when the content is a list of blocks."""
    if isinstance(content, list):
        return [*content, block]
    return f"{content}\n\n{text}" if content else text
