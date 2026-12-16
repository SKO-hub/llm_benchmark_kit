"""Evaluators + failure taxonomy + summary emitter."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

WRONG_TOOL = "wrong_tool"


def evaluate_tool_selection(called_tools: list[str], expected_tools: list[str]) -> tuple[bool, str | None]:
    """Evaluator A: called tools ⊆ expected_tools."""
    called = set(called_tools)
    expected = set(expected_tools)
    if not called:
        return False, NO_TOOL_CALL
    if called.issubset(expected):
        return True, None
    return False, WRONG_TOOL