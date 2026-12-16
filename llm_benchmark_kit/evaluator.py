"""Evaluators + failure taxonomy + summary emitter."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

WRONG_TOOL = "wrong_tool"
OUTPUT_MISMATCH = "output_mismatch"
NO_TOOL_CALL = "no_tool_call"
MAX_ITERATIONS_EXCEEDED = "max_iterations_exceeded"

def evaluate_tool_selection(called_tools: list[str], expected_tools: list[str]) -> tuple[bool, str | None]:
    called = set(called_tools)
    expected = set(expected_tools)
    if not called:
        return False, NO_TOOL_CALL
    if called.issubset(expected):
        return True, None
    return False, WRONG_TOOL

def evaluate_output(final_output: str, expected_contains: list[str]) -> tuple[bool, str | None]:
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

def emit_summary(
    *,
    model: str,
    run_id: str,
    results_dir: str | Path,
    task_results: list[dict[str, Any]],
) -> Path:
    """Write summary.json and return its path."""
    total = len(task_results)
    passed = sum(1 for r in task_results if r["passed"])
    failures = Counter(r["failure_label"] for r in task_results if not r["passed"])
    total_tokens = sum(r.get("tokens", {}).get("total", 0) for r in task_results)
    avg_turns = (
        sum(r.get("turns", 0) for r in task_results) / total if total else 0.0
    )

    summary = {
        "model": model,
        "run_id": run_id,
        "totals": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "failure_breakdown": dict(failures),
        "total_tokens": total_tokens,
        "avg_turns": round(avg_turns, 2),
    }

    out_dir = Path(results_dir) / model / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path