"""Evaluators + failure taxonomy + summary emitter."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

WRONG_TOOL = "wrong_tool"
OUTPUT_MISMATCH = "output_mismatch"
NO_TOOL_CALL = "no_tool_call"

def evaluate_tool_selection(called_tools: list[str], expected_tools: list[str]) -> tuple[bool, str | None]:
    """Evaluator A: called tools ⊆ expected_tools."""
    called = set(called_tools)
    expected = set(expected_tools)
    if not called:
        return False, NO_TOOL_CALL
    if called.issubset(expected):
        return True, None
    return False, WRONG_TOOL

def evaluate_output(final_output: str, expected_contains: list[str]) -> tuple[bool, str | None]:
    """Evaluator B: final output contains all expected substrings."""
    text = final_output or ""
    for needle in expected_contains:
        if needle not in text:
            return False, OUTPUT_MISMATCH
    return True, None


def evaluate_task(
    *,
    called_tools: list[str],
    final_output: str,
    expected_tools: list[str],
    expected_output_contains: list[str],
) -> dict[str, Any]:
    tool_ok, tool_fail = evaluate_tool_selection(called_tools, expected_tools)
    out_ok, out_fail = evaluate_output(final_output, expected_output_contains)
    passed = tool_ok and out_ok
    failure = None
    if not passed:
        failure = tool_fail or out_fail
    return {
        "passed": passed,
        "tool_ok": tool_ok,
        "output_ok": out_ok,
        "failure_label": failure,
    }