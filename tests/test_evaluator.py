from pathlib import Path
import json

from llm_benchmark_kit.evaluator import (
    evaluate_tool_selection,
    evaluate_output,
    evaluate_task,
    emit_summary,
    WRONG_TOOL,
    OUTPUT_MISMATCH,
    NO_TOOL_CALL,
)


def test_evaluate_tool_selection():
    assert evaluate_tool_selection(["calculate"], ["calculate"]) == (True, None)
    assert evaluate_tool_selection(["calculate"], ["calculate", "search_local"]) == (True, None)
    assert evaluate_tool_selection(["search_local"], ["calculate"]) == (False, "wrong_tool")
    assert evaluate_tool_selection([], ["calculate"]) == (False, "no_tool_call")


def test_evaluate_output():
    assert evaluate_output("The answer is 12", ["12"]) == (True, None)
    assert evaluate_output("The answer is 13", ["12"]) == (False, "output_mismatch")
    assert evaluate_output("only foo", ["foo", "bar"]) == (False, "output_mismatch")


def test_evaluate_task():
    pass_verdict = evaluate_task(
        called_tools=["calculate"],
        final_output="12",
        expected_tools=["calculate"],
        expected_output_contains=["12"],
    )
    assert pass_verdict == {
        "passed": True,
        "tool_ok": True,
        "output_ok": True,
        "failure_label": None,
    }

    wrong_tool = evaluate_task(
        called_tools=["search_local"],
        final_output="12",
        expected_tools=["calculate"],
        expected_output_contains=["12"],
    )
    assert wrong_tool == {
        "passed": False,
        "tool_ok": False,
        "output_ok": True,
        "failure_label": "wrong_tool",
    }

    output_mismatch = evaluate_task(
        called_tools=["calculate"],
        final_output="wrong",
        expected_tools=["calculate"],
        expected_output_contains=["12"],
    )
    assert output_mismatch == {
        "passed": False,
        "tool_ok": True,
        "output_ok": False,
        "failure_label": "output_mismatch",
    }


def test_evaluate_tool_selection_extra_tool():
    assert evaluate_tool_selection(
        ["calculate", "search_local"], ["calculate"]
    ) == (False, "wrong_tool")


def test_evaluate_output_none_and_empty():
    assert evaluate_output(None, ["12"]) == (False, "output_mismatch")
    assert evaluate_output("anything", []) == (True, None)


def test_evaluate_task_no_tool_called():
    verdict = evaluate_task(
        called_tools=[],
        final_output="12",
        expected_tools=["calculate"],
        expected_output_contains=["12"],
    )
    assert verdict == {
        "passed": False,
        "tool_ok": False,
        "output_ok": True,
        "failure_label": "no_tool_call",
    }

def test_emit_summary(tmp_path):
    import json
    from llm_benchmark_kit.evaluator import emit_summary

    task_results = [
        {"passed": True, "failure_label": None, "turns": 2, "tokens": {"total": 30}},
        {"passed": False, "failure_label": "wrong_tool", "turns": 3, "tokens": {"total": 45}},
        {"passed": False, "failure_label": "output_mismatch", "turns": 2, "tokens": {"total": 25}},
    ]
    path = emit_summary(
        model="fake-model",
        run_id="run1",
        results_dir=tmp_path,
        task_results=task_results,
    )
    assert path == tmp_path / "fake-model" / "run1" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary == {
        "model": "fake-model",
        "run_id": "run1",
        "totals": 3,
        "passed": 1,
        "pass_rate": round(1 / 3, 4),
        "failure_breakdown": {"wrong_tool": 1, "output_mismatch": 1},
        "total_tokens": 100,
        "avg_turns": round(7 / 3, 2),
    }

def test_emit_summary_empty(tmp_path):
    import json
    from llm_benchmark_kit.evaluator import emit_summary

    path = emit_summary(model="m", run_id="r", results_dir=tmp_path, task_results=[])
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["totals"] == 0
    assert summary["passed"] == 0
    assert summary["pass_rate"] == 0.0
    assert summary["failure_breakdown"] == {}
    assert summary["total_tokens"] == 0
    assert summary["avg_turns"] == 0.0