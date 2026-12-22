import pytest

from days.routing import split_agent_request


@pytest.mark.parametrize("text,expected", [
    ("Agent, summarize my notes", "summarize my notes"),
    ("agent find the report", "find the report"),
    ("Hey days agent: open my todo list", "open my todo list"),
    ("Days agent do the thing.", "do the thing."),
    ("agent", ""),
    ("What does the agent in this game do?", None),
    ("my agent is late", None),
    ("agents are cool", None),
    ("how do I save this file", None),
])
def test_split_agent_request(text, expected):
    assert split_agent_request(text, "agent") == expected


def test_custom_wake_word_and_disabled():
    assert split_agent_request("buddy, do it", "buddy") == "do it"
    assert split_agent_request("agent do it", "") is None
