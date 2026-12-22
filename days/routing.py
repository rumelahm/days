"""Decide whether a sentence is a chat question or an agent task."""
from __future__ import annotations

import re


def split_agent_request(text: str, wake: str = "agent") -> str | None:
    """Return the task text if `text` starts with the wake word, else None.

    "Agent, summarize my notes"          -> "summarize my notes"
    "Hey days agent find the report"   -> "find the report"
    "What does the agent in this game do" -> None
    """
    if not wake:
        return None
    pattern = (rf"^\W*(?:hey[\s,]+|ok[\s,]+|okay[\s,]+)?(?:days[\s,]+)?"
               rf"{re.escape(wake)}\b[\s,:;.\-]*(.*)$")
    match = re.match(pattern, text.strip(), re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return match.group(1).strip()
